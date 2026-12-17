"""Fitting a :class:`~usde.inference.calibration.models.CalibrationModel` to observed series.

Objective: the **negative log-likelihood** (NLL) of the training observations under
their observation models (:mod:`usde.observation`), summed over the observed columns.

* Deterministic models: a Latin-hypercube screen of the search box, then L-BFGS-B
  from the best ``n_starts`` points (SciPy ``minimize``), in transformed coordinates
  (log for parameters with a positive lower bound, linear otherwise).
* Stochastic models: a scrambled Sobol random search (``scipy.stats.qmc``) of
  ``n_search`` points, then Nelder–Mead (bounded) from the two best points, on the
  common-random-numbers objective (the same seeds for every parameter value).

Uncertainty:

* **Profile likelihood** per free parameter: from the estimate, each side is walked
  outward in transformed coordinates (first step 1.96 approximate standard errors from
  the Hessian, steps tripling, the last point the search bound) with the other
  parameters re-optimised at each point (warm-started by extrapolating along the
  valley). A profile is ``flat`` when it rises by less than 1.92 NLL units (half the
  95 % chi-square quantile with one degree of freedom) over the whole search range on
  at least one side of the estimate.
* **95 % intervals**: the set where the profile is within 1.92 of its minimum. Each
  end is located by Brent's method between the bracketing points (deterministic
  models) or by linear interpolation (stochastic models, whose CRN objective is not
  smooth). An interval that reaches a search bound says so (``low_at_bound`` /
  ``high_at_bound``): the data do not bound the parameter on that side.
* **Derived growth rate** (SIR-type models): its own profile, obtained by solving for
  the transmission parameter at each fixed growth rate and re-optimising the rest.
* **Covariance**: inverse of a central-difference Hessian of the NLL at the estimate in
  transformed coordinates (used for correlations and the predictive draws); when it is
  not positive definite, independent normals with the profile-interval widths.
* **Posterior-predictive band**: parameter draws from that normal approximation,
  each simulated (stochastic models: one realisation per draw with its own seed) and
  passed through the observation noise; the 5 % and 95 % quantiles form a 90 % band.
  The empirical coverage of the held-out observations is reported.
* **Forecast validation**: blocked split by time; the fit uses the first part only and
  the remaining observations are predicted (expected values at the estimate).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field
from scipy.optimize import minimize

from ...discovery.base import RunContext
from ...observation import (
    ObservationModel,
    expected,
    fitted_names,
    log_likelihood,
    sample,
    with_values,
)
from ...schemas import Num, ParameterEstimate, Record
from ...validation.residuals import residual_diagnostics
from .models import CalibrationModel

FloatArray = NDArray[np.float64]

#: half the 95 % quantile of chi-square with one degree of freedom
CHI2_HALF = 1.920729410347062
#: penalty NLL of a failed simulation or an infeasible parameter value
PENALTY = 1e10
#: search bounds of observation parameters (stated defaults)
OBS_BOUNDS: dict[str, tuple[float, float]] = {"rho": (0.01, 1.0), "dispersion": (0.1, 1e4), "sd": (0.01, 3.0)}
OBS_BOUND_ORIGIN = "stated default for an observation parameter"
#: relative tolerance of the inner optimisations of a profile (an NLL near 1000 is then exact to ~1e-3)
PROFILE_FTOL = 1e-6
#: absolute correlation above which a pair is "strongly correlated"
STRONG_CORRELATION = 0.9

INTERVAL_METHOD = ("profile likelihood: the set where the profile negative log-likelihood is within 1.92 of its "
                   "minimum (chi-square, 1 degree of freedom, 95 %); ends by bisection between grid points "
                   "(deterministic) or linear interpolation between grid points (stochastic)")


class ParameterBound(Record):
    name: str
    low: float
    high: float
    origin: str
    transform: Literal["log", "linear"]


class ProfileLikelihood(Record):
    """The profile negative log-likelihood of one parameter (or derived quantity)."""

    name: str
    estimate: Num = None
    #: parameter values (natural scale) and profile NLL values
    grid: list[Num] = Field(default_factory=list)
    nll: list[Num] = Field(default_factory=list)
    nll_min: Num = None
    #: largest rise of the profile below / above the estimate over the explored range
    rise_below: Num = None
    rise_above: Num = None
    flat: bool = False
    low: Num = None
    high: Num = None
    low_at_bound: bool = False
    high_at_bound: bool = False
    threshold: float = CHI2_HALF
    method: str = ""


class ParameterCorrelation(Record):
    a: str
    b: str
    r: Num = None


class CalibrationResult(Record):
    """Everything a calibration produced, including the observation model used and the seeds."""

    model: str
    model_info: dict[str, Any] = Field(default_factory=dict)
    deterministic: bool
    parameters: list[ParameterEstimate] = Field(default_factory=list)
    derived: list[ParameterEstimate] = Field(default_factory=list)
    objective: str = "negative log-likelihood"
    objective_value: Num = None
    n_observations: int = 0
    interval_method: str = INTERVAL_METHOD
    profiles: list[ProfileLikelihood] = Field(default_factory=list)
    derived_profiles: list[ProfileLikelihood] = Field(default_factory=list)
    covariance_method: str = ""
    correlations: list[ParameterCorrelation] = Field(default_factory=list)
    #: observed column -> the observation model used, with fitted values filled in
    observation_models: dict[str, ObservationModel] = Field(default_factory=dict)
    bounds: list[ParameterBound] = Field(default_factory=list)
    network_approach: dict[str, Any] = Field(default_factory=dict)
    predictive: dict[str, Any] = Field(default_factory=dict)
    forecast: dict[str, Any] = Field(default_factory=dict)
    split: dict[str, Any] = Field(default_factory=dict)
    seeds: dict[str, int] = Field(default_factory=dict)
    n_realisations: int | None = None
    n_evaluations: int = 0
    runtime_s: float = 0.0
    optimiser: str = ""
    warnings: list[str] = Field(default_factory=list)

    def estimate(self, name: str) -> float | None:
        """The estimate of a parameter or derived quantity by name."""
        for p in [*self.parameters, *self.derived]:
            if p.name == name:
                return p.value
        raise KeyError(name)

    def interval(self, name: str) -> tuple[float | None, float | None]:
        for p in [*self.parameters, *self.derived]:
            if p.name == name:
                return p.low, p.high
        raise KeyError(name)

    def profile(self, name: str) -> ProfileLikelihood:
        for pr in [*self.profiles, *self.derived_profiles]:
            if pr.name == name:
                return pr
        raise KeyError(name)


@dataclass
class ObservedSeries:
    """One observed column: its observation model, times and values."""

    column: str
    model: ObservationModel
    t: FloatArray
    y: FloatArray

    def __post_init__(self) -> None:
        self.t = np.asarray(self.t, np.float64)
        self.y = np.asarray(self.y, np.float64)
        if self.t.shape != self.y.shape or self.t.ndim != 1 or self.t.size == 0:
            raise ValueError(f"{self.column}: times and values must be 1-D of the same length")
        if np.any(np.diff(self.t) <= 0):
            raise ValueError(f"{self.column}: times must be increasing")


@dataclass
class _Objective:
    model: CalibrationModel
    series: list[ObservedSeries]
    grid: FloatArray
    seed: int
    ctx: RunContext
    names: list[str] = field(default_factory=list)
    lo: FloatArray = field(default_factory=lambda: np.zeros(0))
    hi: FloatArray = field(default_factory=lambda: np.zeros(0))
    log: NDArray[np.bool_] = field(default_factory=lambda: np.zeros(0, bool))
    bounds: list[ParameterBound] = field(default_factory=list)
    obs_slots: list[list[tuple[str, str]]] = field(default_factory=list)
    n_eval: int = 0
    _cache: dict[tuple[float, ...], dict[str, FloatArray] | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        names = list(self.model.param_names)
        bounds = [ParameterBound(name=p, low=self.model.bounds[p][0], high=self.model.bounds[p][1],
                                 origin=self.model.bound_origin[p],
                                 transform="log" if self.model.bounds[p][0] > 0 else "linear")
                  for p in names]
        for s in self.series:
            slots = []
            for p in fitted_names(s.model):
                n = f"{s.column}.{p}"
                slots.append((n, p))
                names.append(n)
                lo, hi = OBS_BOUNDS[p]
                bounds.append(ParameterBound(name=n, low=lo, high=hi, origin=OBS_BOUND_ORIGIN, transform="log"))
            self.obs_slots.append(slots)
        self.names, self.bounds = names, bounds
        self.log = np.array([b.transform == "log" for b in bounds], bool)
        self.lo = np.array([np.log(b.low) if b.transform == "log" else b.low for b in bounds], np.float64)
        self.hi = np.array([np.log(b.high) if b.transform == "log" else b.high for b in bounds], np.float64)

    # ------------------------------------------------------------ transforms
    def decode(self, u: FloatArray) -> dict[str, float]:
        u = np.clip(np.asarray(u, np.float64), self.lo, self.hi)
        x = np.where(self.log, np.exp(u), u)
        return {n: float(v) for n, v in zip(self.names, x, strict=True)}

    def encode(self, theta: Mapping[str, float]) -> FloatArray:
        x = np.array([theta[n] for n in self.names], np.float64)
        return np.where(self.log, np.log(np.maximum(x, 1e-300)), x)

    def model_part(self, theta: Mapping[str, float]) -> dict[str, float]:
        return {n: theta[n] for n in self.model.param_names}

    def obs_part(self, theta: Mapping[str, float], j: int) -> dict[str, float]:
        return {p: theta[n] for n, p in self.obs_slots[j]}

    # ------------------------------------------------------------ evaluation
    def latent(self, theta: Mapping[str, float], seed: int | None = None) -> dict[str, FloatArray] | None:
        mp = self.model_part(theta)
        sd = self.seed if seed is None else seed
        key = (*(round(mp[k], 12) for k in self.model.param_names), float(sd))
        if key in self._cache:
            return self._cache[key]
        self.ctx.check()
        self.n_eval += 1
        try:
            lat: dict[str, FloatArray] | None = self.model.simulate(mp, self.grid, sd)
        except (FloatingPointError, OverflowError, ValueError, ZeroDivisionError):
            lat = None
        if lat is not None and not all(np.all(np.isfinite(v)) for v in lat.values()):
            lat = None
        if len(self._cache) > 20_000:
            self._cache.clear()
        self._cache[key] = lat
        return lat

    def nll_theta(self, theta: Mapping[str, float], series: Sequence[ObservedSeries] | None = None) -> float:
        lat = self.latent(theta)
        if lat is None:
            return PENALTY
        total = 0.0
        for j, s in enumerate(series if series is not None else self.series):
            op = self.obs_part(theta, j)
            mu = expected(lat, self.grid, s.model, t_obs=s.t, params=op)
            ll = log_likelihood(s.y, mu, s.model, op)
            if not np.isfinite(ll):
                return PENALTY
            total -= ll
        return float(min(total, PENALTY))

    def nll(self, u: FloatArray) -> float:
        return self.nll_theta(self.decode(u))


def _lhs(d: int, n: int, seed: int) -> FloatArray:
    from scipy.stats import qmc

    return np.asarray(qmc.LatinHypercube(d=d, seed=seed).random(n), np.float64)


def _sobol(d: int, n: int, seed: int) -> FloatArray:
    from scipy.stats import qmc

    m = int(np.ceil(np.log2(max(2, n))))
    return np.asarray(qmc.Sobol(d=d, scramble=True, seed=seed).random_base2(m)[:n], np.float64)


def _local(f: Callable[[FloatArray], float], u0: FloatArray, lo: FloatArray, hi: FloatArray, deterministic: bool,
           maxfev: int | None = None, ftol: float = 1e-9) -> tuple[FloatArray, float]:
    """One bounded local minimisation: L-BFGS-B (deterministic) or Nelder–Mead (stochastic)."""
    u0 = np.clip(u0, lo, hi)
    if u0.size == 0:
        return u0, f(u0)
    if deterministic:
        res = minimize(f, u0, method="L-BFGS-B", bounds=list(zip(lo, hi, strict=True)),
                       options={"maxiter": 200 if maxfev is None else max(10, maxfev // (u0.size + 1)), "eps": 1e-5,
                                "ftol": ftol})
    else:
        width = 0.05 * (hi - lo)
        simplex = [u0]
        for i in range(u0.size):
            v = u0.copy()
            v[i] = v[i] + width[i] if v[i] + width[i] <= hi[i] else v[i] - width[i]
            simplex.append(v)
        res = minimize(f, u0, method="Nelder-Mead", bounds=list(zip(lo, hi, strict=True)),
                       options={"maxfev": maxfev or 60 * u0.size, "initial_simplex": np.array(simplex),
                                "xatol": 1e-3, "fatol": 1e-3})
    x = np.clip(np.asarray(res.x, np.float64), lo, hi)
    return x, float(f(x))


def _fit(obj: _Objective, deterministic: bool, n_starts: int, n_search: int, seed: int,
         ctx: RunContext) -> tuple[FloatArray, float, str]:
    d = len(obj.names)
    span = obj.hi - obj.lo
    if deterministic:
        n_screen = max(32, 8 * d)
        pts = obj.lo + _lhs(d, n_screen, seed) * span
        how = (f"Latin-hypercube screen of {n_screen} points, then L-BFGS-B from the best {n_starts} "
               "(log coordinates for positive parameters)")
    else:
        pts = obj.lo + _sobol(d, n_search, seed) * span
        n_starts = min(n_starts, 2)
        how = (f"scrambled Sobol random search of {len(pts)} points, then bounded Nelder-Mead from the best "
               f"{n_starts}, on the common-random-numbers objective")
    vals = []
    for k, u in enumerate(pts):
        vals.append(obj.nll(u))
        if k % 8 == 0:
            ctx.report(0.05 + 0.25 * k / len(pts), f"searching ({k + 1}/{len(pts)})")
    order = np.argsort(vals)
    best_u, best = pts[order[0]], float(vals[order[0]])
    for j, k in enumerate(order[:n_starts]):
        ctx.report(0.3 + 0.15 * j / max(1, n_starts), f"local refinement {j + 1}/{n_starts}")
        u, v = _local(obj.nll, pts[k], obj.lo, obj.hi, deterministic,
                      None if deterministic else 100 * d)
        if v < best:
            best_u, best = u, v
    return best_u, best, how


def _side_end(f: Callable[[float], float], center: float, sign: int, first_step: float, bound: float,
              thr: float, deterministic: bool) -> tuple[float, bool, float | None]:
    """Walk from ``center`` towards ``bound`` until ``f`` reaches ``thr``, then locate the crossing.

    Steps start at ``first_step`` and triple; the last point tried is the bound itself.
    Returns (end, end is the bound because ``thr`` was never reached, largest rise
    ``f - f(center)`` seen on this side). The crossing is found with Brent's method
    (deterministic) or linear interpolation between the bracketing points (stochastic).
    """
    from scipy.optimize import brentq

    f0 = f(center)
    if sign * (bound - center) <= 1e-12:
        return bound, True, None
    prev, step = center, first_step
    rise = -np.inf
    while True:
        v = center + sign * step
        if sign * (v - bound) >= 0:
            v = bound
        val = f(v)
        if val >= 0.5 * PENALTY:  # infeasible: locate the edge of the feasible set and stop there
            a, b = prev, v
            for _ in range(20):
                m = 0.5 * (a + b)
                if f(m) >= 0.5 * PENALTY:
                    b = m
                else:
                    a = m
            fa = f(a)
            rise = max(rise, fa - f0)
            if fa < thr:
                return a, True, float(rise)
            v, val = a, fa
        rise = max(rise, val - f0)
        if val >= thr:
            if deterministic:
                try:
                    end = float(brentq(lambda x: f(x) - thr, min(prev, v), max(prev, v), xtol=1e-4,
                                       rtol=1e-6, maxiter=30))
                except (ValueError, RuntimeError):
                    end = v
            else:
                fa = f(prev)
                end = prev + (thr - fa) * (v - prev) / (val - fa) if val > fa else v
            return end, False, float(rise)
        if v == bound:
            return bound, True, float(rise)
        prev, step = v, step * 3.0


def _profile_param(obj: _Objective, i: int, u_hat: FloatArray, nll_hat: float, deterministic: bool,
                   first_step: float) -> tuple[ProfileLikelihood, float, FloatArray]:
    """Profile of parameter ``i``; also returns the best NLL and point seen (a check on the optimum).

    Each side of the estimate is walked outward (steps tripling from ``first_step``,
    up to the search bound) until the profile rises by 1.92; the crossing is the
    interval end. A side that reaches the bound without that rise is flat and its
    interval end is the bound. The other parameters are re-optimised at every point,
    warm-started from the nearest point already profiled.
    """
    others = [k for k in range(len(u_hat)) if k != i]
    lo_o, hi_o = obj.lo[others], obj.hi[others]
    best_val = [nll_hat]
    best_pt = [u_hat.copy()]
    maxfev = None if deterministic else 30 * max(1, len(others))
    values: dict[float, float] = {float(u_hat[i]): nll_hat}
    warm: dict[float, FloatArray] = {float(u_hat[i]): u_hat[others].copy()}

    def prof(v: float) -> float:
        v = float(v)
        if v in values:
            return values[v]
        def g(w: FloatArray) -> float:
            u = u_hat.copy()
            u[i] = v
            u[others] = w
            return obj.nll(u)
        val, w = _warm_local(g, v, warm, lo_o, hi_o, deterministic, maxfev, nll_hat + CHI2_HALF)
        values[v], warm[v] = val, w
        if val < best_val[0]:
            u = u_hat.copy()
            u[i] = v
            u[others] = w
            best_val[0], best_pt[0] = val, u
        return val

    thr = nll_hat + CHI2_HALF
    hi_u, hi_open, rise_above = _side_end(prof, float(u_hat[i]), 1, first_step, float(obj.hi[i]), thr, deterministic)
    lo_u, lo_open, rise_below = _side_end(prof, float(u_hat[i]), -1, first_step, float(obj.lo[i]), thr,
                                          deterministic)
    flat = any(r is not None and r < CHI2_HALF for r in (rise_above, rise_below))

    def nat(u: float) -> float:
        return float(np.exp(u)) if obj.log[i] else float(u)

    keys = sorted(values)
    pl = ProfileLikelihood(
        name=obj.names[i], estimate=nat(float(u_hat[i])), grid=[nat(k) for k in keys],
        nll=[values[k] for k in keys], nll_min=nll_hat, rise_below=rise_below, rise_above=rise_above, flat=flat,
        low=nat(lo_u), high=nat(hi_u), low_at_bound=lo_open, high_at_bound=hi_open,
        method=f"walk outward from the estimate ({obj.bounds[i].transform} scale, steps tripling, up to the "
               "search bound) until the profile rises by 1.92, other parameters re-optimised at each point; "
               "the crossing located by " + ("Brent's method" if deterministic else "linear interpolation"))
    return pl, float(best_val[0]), np.asarray(best_pt[0], np.float64)


def _profile_growth(obj: _Objective, u_hat: FloatArray, nll_hat: float,
                    deterministic: bool) -> ProfileLikelihood | None:
    """Profile of the early growth rate r: the transmission parameter is solved from r, the rest re-optimised."""
    model = obj.model
    theta_hat = obj.decode(u_hat)
    r_hat = model.growth_rate(obj.model_part(theta_hat))
    pname = model.growth_parameter
    if r_hat is None or pname not in model.param_names:
        return None
    bi = obj.names.index(pname)
    others = [k for k in range(len(u_hat)) if k != bi]
    lo_o, hi_o = obj.lo[others], obj.hi[others]
    b_lo, b_hi = model.bounds[pname]
    maxfev = None if deterministic else 30 * max(1, len(others))
    values: dict[float, float] = {r_hat: nll_hat}
    warm: dict[float, FloatArray] = {r_hat: u_hat[others].copy()}

    def nll_at(r: float, w: FloatArray) -> float:
        u = u_hat.copy()
        u[others] = w
        th = obj.decode(u)
        b = model.rate_for_growth(r, obj.model_part(th))
        if b is None or not np.isfinite(b) or b <= 0:
            return PENALTY
        if b_lo <= b <= b_hi:
            th[pname] = float(b)
            return obj.nll_theta(th)
        # outside its bounds: a graded penalty (clipped value plus the squared log-distance to the bound)
        # so that the inner optimisation is led back to the feasible set
        clipped = min(max(b, b_lo), b_hi)
        th[pname] = float(clipped)
        return min(PENALTY, obj.nll_theta(th) + 1e3 + 1e4 * float(np.log(b / clipped)) ** 2)

    def prof(r: float) -> float:
        r = float(r)
        if r not in values:
            val, w = _warm_local(lambda w: nll_at(r, w), r, warm, lo_o, hi_o, deterministic, maxfev,
                                 nll_hat + CHI2_HALF)
            values[r], warm[r] = val, w
        return values[r]

    thr = nll_hat + CHI2_HALF
    step = max(0.005 * abs(r_hat), 1e-4)
    big = 10.0 * max(abs(r_hat), max(model.bounds.get("gamma", (1.0, 1.0))))
    hi_r, hi_open, rise_above = _side_end(prof, r_hat, 1, step, r_hat + big, thr, deterministic)
    lo_r, lo_open, rise_below = _side_end(prof, r_hat, -1, step, r_hat - big, thr, deterministic)
    keys = sorted(values)
    return ProfileLikelihood(
        name="growth_rate", estimate=r_hat, grid=list(keys), nll=[values[k] for k in keys], nll_min=nll_hat,
        rise_below=rise_below, rise_above=rise_above,
        flat=any(r is not None and r < CHI2_HALF for r in (rise_above, rise_below)),
        low=lo_r, high=hi_r, low_at_bound=lo_open, high_at_bound=hi_open,
        method=f"{pname} solved from the growth rate at each fixed r (infeasible when it leaves its search "
               "bounds), other parameters re-optimised; r walked outward from the estimate (steps tripling) until "
               "the profile rises by 1.92, the crossing located as for the parameters")


def _warm_local(f: Callable[[FloatArray], float], v: float, warm: dict[float, FloatArray], lo: FloatArray,
                hi: FloatArray, deterministic: bool, maxfev: int | None,
                thr: float) -> tuple[float, FloatArray]:
    """Inner optimisation of a profile at ``v``, started from the solution extrapolated along the valley.

    The start is the linear extrapolation (in transformed coordinates) of the two
    nearest profiled points on the same side, else the nearest point. When the result
    is above ``thr`` the nearest point is tried as well and the better result kept.
    """
    keys = sorted(warm, key=lambda k: abs(k - v))
    near = keys[0]
    starts = []
    behind = [k for k in keys[1:] if (near - k) * (v - near) > 0]  # near lies between them and v
    if behind:
        k2 = behind[0]
        ext = warm[near] + (v - near) * (warm[near] - warm[k2]) / (near - k2)
        starts.append(np.clip(ext, lo, hi))
    starts.append(warm[near])
    best_w, best = starts[0], np.inf
    for k, st in enumerate(starts):
        w, val = _local(f, st, lo, hi, deterministic, maxfev, PROFILE_FTOL)
        if val < best:
            best_w, best = w, val
        if best < thr and k == 0:
            break
    return float(best), best_w


def _hessian(f: Callable[[FloatArray], float], u: FloatArray, h: FloatArray) -> FloatArray:
    d = u.size
    hm = np.zeros((d, d))
    f0 = f(u)
    for i in range(d):
        ei = np.zeros(d)
        ei[i] = h[i]
        hm[i, i] = (f(u + ei) - 2 * f0 + f(u - ei)) / h[i] ** 2
        for j in range(i + 1, d):
            ej = np.zeros(d)
            ej[j] = h[j]
            v = (f(u + ei + ej) - f(u + ei - ej) - f(u - ei + ej) + f(u - ei - ej)) / (4 * h[i] * h[j])
            hm[i, j] = hm[j, i] = v
    return hm


def _simulate_draw(model: CalibrationModel, theta: Mapping[str, float], grid: FloatArray,
                   seed: int) -> dict[str, FloatArray] | None:
    one = getattr(model, "simulate_one", None)
    try:
        lat: dict[str, FloatArray] = one(theta, grid, seed) if one is not None else model.simulate(theta, grid, seed)
    except (FloatingPointError, OverflowError, ValueError, ZeroDivisionError):
        return None
    if not all(np.all(np.isfinite(v)) for v in lat.values()):
        return None
    return lat


def make_grid(series: Sequence[ObservedSeries], t0: float | None = None, substeps: int = 1) -> FloatArray:
    """The uniform simulation grid: from ``t0`` (default: the first observation time minus the largest
    incidence aggregation step, or the first observation time) to the last observation time, with a
    spacing of the median observation spacing divided by ``substeps``."""
    t_all = np.unique(np.concatenate([s.t for s in series]))
    steps = [s.model.step for s in series if s.model.quantity == "incidence"]
    start = float(t_all[0] - max(steps)) if (t0 is None and steps) else float(t_all[0] if t0 is None else t0)
    if start > t_all[0] - (max(steps) if steps else 0.0) + 1e-9:
        raise ValueError(f"t0 = {start:g} is after the first observation (minus its aggregation step)")
    end = float(t_all[-1])
    dt = (float(np.median(np.diff(t_all))) if t_all.size > 1 else end - start) / max(1, substeps)
    if steps:
        dt = min(dt, min(steps) / max(1, substeps))
    n = round((end - start) / dt) + 1
    return np.linspace(start, end, max(n, 2))


def calibrate(model: CalibrationModel, series: Sequence[ObservedSeries], *, split: float = 0.75,
              t0: float | None = None, seed: int = 0, n_starts: int = 3, n_search: int = 64,
              n_draws: int | None = None, substeps: int = 1, profiles: bool = True, predictive: bool = True,
              ctx: RunContext | None = None, network_approach: dict[str, Any] | None = None) -> CalibrationResult:
    """Fit ``model`` to ``series`` and report estimates, intervals, profiles, predictive band and forecast.

    ``split`` is the fraction of the observation times (in time order) used for fitting;
    the rest is held out for the forecast and the coverage of the predictive band
    (``split = 1``: nothing held out).
    """
    started = time.monotonic()
    ctx = ctx or RunContext()
    if not series:
        raise ValueError("no observed series")
    if not 0.2 <= split <= 1.0:
        raise ValueError("split must be between 0.2 and 1")
    ctx.report(0.0, "preparing")
    deterministic = bool(model.deterministic)
    grid = make_grid(series, t0, substeps)
    t_all = np.unique(np.concatenate([s.t for s in series]))
    n_train_t = max(2, int(np.ceil(split * t_all.size)))
    t_split = float(t_all[min(n_train_t, t_all.size) - 1])
    train = [ObservedSeries(s.column, s.model, s.t[s.t <= t_split], s.y[s.t <= t_split]) for s in series]
    if any(tr.t.size == 0 for tr in train):
        raise ValueError("a column has no observations in the training part")
    test_mask = {s.column: s.t > t_split for s in series}
    obj = _Objective(model, train, grid, seed, ctx)
    warnings: list[str] = []

    u_hat, nll_hat, how = _fit(obj, deterministic, n_starts, n_search, seed, ctx)
    ctx.report(0.45, "covariance")
    cov, cov_method = _covariance(obj, u_hat, deterministic)
    prof_list: list[ProfileLikelihood] = []
    if profiles:
        prof_list, best_seen, best_u = _profile_all(obj, u_hat, nll_hat, deterministic, cov, ctx)
        if best_seen < nll_hat - 0.05:
            warnings.append(f"a profile found a better fit (NLL {best_seen:.6g} < {nll_hat:.6g}): the optimiser "
                            "had not converged; the fit was refined from that point and the profiles recomputed")
            u_hat, nll_hat = _local(obj.nll, best_u, obj.lo, obj.hi, deterministic,
                                    None if deterministic else 100 * len(obj.names))
            how += "; refined from a better point found while profiling"
            cov, cov_method = _covariance(obj, u_hat, deterministic)
            prof_list, _, _ = _profile_all(obj, u_hat, nll_hat, deterministic, cov, ctx)
    return _finish(obj, model, series, train, test_mask, t_split, u_hat, nll_hat, how, prof_list, warnings,
                   deterministic, n_draws, predictive, seed, ctx, network_approach, started, profiles, cov,
                   cov_method)


def _covariance(obj: _Objective, u_hat: FloatArray, deterministic: bool) -> tuple[FloatArray | None, str]:
    """Inverse Hessian of the NLL in transformed coordinates, or None when it is unusable."""
    d = u_hat.size
    h = np.full(d, 1e-3 if deterministic else 0.05)
    inner = (u_hat > obj.lo + h) & (u_hat < obj.hi - h)
    if d == 0 or not np.all(inner):
        return None, ""
    hm = _hessian(obj.nll, u_hat, h)
    try:
        ev = np.linalg.eigvalsh(0.5 * (hm + hm.T))
        if not np.all(ev > 1e-10):
            return None, ""
        cov = np.linalg.inv(0.5 * (hm + hm.T))
    except np.linalg.LinAlgError:
        return None, ""
    return 0.5 * (cov + cov.T), (f"inverse central-difference Hessian of the NLL at the estimate (step {h[0]:g}, "
                                 "log scale for positive parameters)")


def _profile_all(obj: _Objective, u_hat: FloatArray, nll_hat: float, deterministic: bool,
                 cov: FloatArray | None, ctx: RunContext) -> tuple[list[ProfileLikelihood], float, FloatArray]:
    out = []
    best_seen, best_u = nll_hat, u_hat
    for i in range(len(obj.names)):
        ctx.report(0.5 + 0.25 * i / len(obj.names), f"profile of {obj.names[i]}")
        width = float(obj.hi[i] - obj.lo[i])
        step = 1.96 * float(np.sqrt(cov[i, i])) if cov is not None else 0.02 * width
        step = float(np.clip(step, 1e-4 * width, 0.25 * width))
        pl, seen, su = _profile_param(obj, i, u_hat, nll_hat, deterministic, step)
        out.append(pl)
        if seen < best_seen:
            best_seen, best_u = seen, su
    return out, best_seen, best_u


def _finish(obj: _Objective, model: CalibrationModel, series: Sequence[ObservedSeries],
            train: Sequence[ObservedSeries], test_mask: Mapping[str, NDArray[np.bool_]], t_split: float,
            u_hat: FloatArray, nll_hat: float, how: str, prof_list: list[ProfileLikelihood], warnings: list[str],
            deterministic: bool, n_draws: int | None, predictive: bool, seed: int, ctx: RunContext,
            network_approach: dict[str, Any] | None, started: float, profiles: bool, cov: FloatArray | None,
            cov_method: str) -> CalibrationResult:
    theta_hat = obj.decode(u_hat)
    names = obj.names
    d = len(names)
    # ---------------------------------------------------------- derived: growth rate
    derived_profiles: list[ProfileLikelihood] = []
    derived: list[ParameterEstimate] = []
    ctx.report(0.75, "derived quantities")
    gp = _profile_growth(obj, u_hat, nll_hat, deterministic) if profiles else None
    r_hat = model.growth_rate(obj.model_part(theta_hat))
    if gp is not None:
        derived_profiles.append(gp)
        derived.append(ParameterEstimate(name="growth_rate", value=gp.estimate, low=gp.low, high=gp.high,
                                         method="profile likelihood (gamma solved from r)"))
    elif r_hat is not None:
        derived.append(ParameterEstimate(name="growth_rate", value=r_hat, method="plug-in (no profile)"))
    if cov is None:
        cov_method = ("independent normals with the profile-interval widths (the Hessian was not positive "
                      "definite, or the estimate is at a search bound)")
        warnings.append("the Hessian at the estimate is not positive definite or the estimate is at a search "
                        "bound: correlations are not available")
    correlations: list[ParameterCorrelation] = []
    if cov is not None:
        sd = np.sqrt(np.diag(cov))
        for i in range(d):
            for j in range(i + 1, d):
                correlations.append(ParameterCorrelation(a=names[i], b=names[j], r=float(cov[i, j] / (sd[i] * sd[j]))))
    # ---------------------------------------------------------- estimates
    params: list[ParameterEstimate] = []
    by_name = {p.name: p for p in prof_list}
    for i, n in enumerate(names):
        pl = by_name.get(n)
        params.append(ParameterEstimate(name=n, value=theta_hat[n], low=pl.low if pl else None,
                                        high=pl.high if pl else None,
                                        method="profile likelihood 95 %" if pl else ""))
        lo_b, hi_b = obj.bounds[i].low, obj.bounds[i].high
        if np.isclose(u_hat[i], obj.lo[i], atol=1e-6) or np.isclose(u_hat[i], obj.hi[i], atol=1e-6):
            warnings.append(f"{n} = {theta_hat[n]:.4g} is at its search bound [{lo_b:g}, {hi_b:g}]")
        if pl is not None and pl.flat:
            warnings.append(f"the profile of {n} is flat: the data do not determine it on at least one side")
    for k, v in model.fixed.items():
        params.append(ParameterEstimate(name=k, value=v, fixed=True, method="fixed"))
    # mean-field: implied per-edge beta if the mean degree is known
    net = getattr(model, "network", None)
    md = getattr(net, "mean_degree", None)
    if "beta_mf" in theta_hat and md:
        bp = by_name.get("beta_mf")
        derived.append(ParameterEstimate(name="beta_per_edge_implied", value=theta_hat["beta_mf"] / md,
                                         low=None if bp is None or bp.low is None else bp.low / md,
                                         high=None if bp is None or bp.high is None else bp.high / md,
                                         method=f"beta_mf / mean degree ({md:g}), conditional on the well-mixed "
                                                "assumption"))
    # ---------------------------------------------------------- observation models used
    obs_models: dict[str, ObservationModel] = {}
    for j, s in enumerate(train):
        obs_models[s.column] = with_values(s.model, obj.obs_part(theta_hat, j))
    # ---------------------------------------------------------- forecast at the estimate
    ctx.report(0.85, "forecast and predictive band")
    lat_hat = obj.latent(theta_hat)
    fc_cols: dict[str, Any] = {}
    for j, s in enumerate(series):
        mask = test_mask[s.column]
        op = obj.obs_part(theta_hat, j)
        mu_all = (expected(lat_hat, obj.grid, s.model, t_obs=s.t, params=op) if lat_hat is not None
                  else np.full(s.t.shape, np.nan))
        yt, mt = s.y[mask], mu_all[mask]
        ok = np.isfinite(yt) & np.isfinite(mt)
        err: dict[str, float | None] = {"rmse": None, "mae": None, "relative_rmse": None, "n": int(ok.sum())}
        if ok.any():
            rmse = float(np.sqrt(np.mean((yt[ok] - mt[ok]) ** 2)))
            denom = float(np.mean(np.abs(yt[ok])))
            err.update(rmse=rmse, mae=float(np.mean(np.abs(yt[ok] - mt[ok]))),
                       relative_rmse=rmse / denom if denom > 0 else None)
        diag = residual_diagnostics(s.y[~mask] - mu_all[~mask], mu_all[~mask], ordered=True)
        fc_cols[s.column] = {"t": s.t[mask].tolist(), "observed": _list(yt), "predicted": _list(mt), "error": err,
                             "fitted": _list(mu_all[~mask]),
                             "residuals_fit": diag.model_dump(mode="json")}
    first = series[0].column
    forecast = {**fc_cols[first], "column": first, "columns": fc_cols, "t_split": t_split,
                "policy": "blocked split: fitted on observations up to t_split, the rest predicted with the "
                          "expected values at the estimate"}
    # ---------------------------------------------------------- predictive band
    pred: dict[str, Any] = {}
    if predictive:
        nd = n_draws if n_draws is not None else (200 if deterministic else 40)
        rng = np.random.default_rng([seed, 1])
        if cov is not None:
            draws = rng.multivariate_normal(u_hat, cov, size=nd, method="eigh")
        else:
            sds = np.zeros(d)
            for i, n in enumerate(names):
                pl = by_name.get(n)
                if pl is not None and pl.low is not None and pl.high is not None:
                    ua = float(np.log(pl.low)) if obj.log[i] else float(pl.low)
                    ub = float(np.log(pl.high)) if obj.log[i] else float(pl.high)
                    sds[i] = max(0.0, (ub - ua) / (2 * 1.959964))
            draws = u_hat + rng.standard_normal((nd, d)) * sds
        draws = np.clip(draws, obj.lo, obj.hi)
        sims: dict[str, list[FloatArray]] = {s.column: [] for s in series}
        n_failed = 0
        for kd, u in enumerate(draws):
            if kd % 10 == 0:
                ctx.report(0.85 + 0.14 * kd / nd, f"predictive draws {kd + 1}/{nd}")
            th = obj.decode(u)
            lat = _simulate_draw(model, obj.model_part(th), obj.grid, int(seed) * 7919 + 1 + kd)
            if lat is None:
                n_failed += 1
                continue
            for j, s in enumerate(series):
                op = obj.obs_part(th, j)
                mu = expected(lat, obj.grid, s.model, t_obs=s.t, params=op)
                sims[s.column].append(sample(mu, with_values(s.model, op), rng, op))
        cols: dict[str, Any] = {}
        held_in = 0
        held_n = 0
        for s in series:
            arr = np.array(sims[s.column]) if sims[s.column] else np.full((1, s.t.size), np.nan)
            lo_q, med, hi_q = np.nanquantile(arr, [0.05, 0.5, 0.95], axis=0)
            mask = test_mask[s.column]
            fin = np.isfinite(s.y)
            inside = (s.y >= lo_q) & (s.y <= hi_q)
            ht = mask & fin
            tr = (~mask) & fin
            held_in += int(inside[ht].sum())
            held_n += int(ht.sum())
            cols[s.column] = {"t": s.t.tolist(), "observed": _list(s.y), "median": _list(med), "lo": _list(lo_q),
                              "hi": _list(hi_q), "held_out": mask.tolist(),
                              "coverage": float(inside[ht].mean()) if ht.any() else None,
                              "coverage_train": float(inside[tr].mean()) if tr.any() else None}
        pred = {**cols[first], "column": first, "columns": cols, "level": 0.9, "quantiles": [0.05, 0.5, 0.95],
                "coverage": held_in / held_n if held_n else None, "n_draws": nd, "n_failed": n_failed,
                "method": f"{nd} parameter draws from the normal approximation ({cov_method}), each simulated"
                          + (" (one stochastic realisation per draw, own seed)" if not deterministic else "")
                          + " and passed through the observation noise; 5-95 % quantiles (90 % band)"}
        if held_n and pred["coverage"] is not None and pred["coverage"] < 0.5:
            warnings.append(f"the 90 % predictive band covers only {pred['coverage']:.0%} of the held-out data")
    ctx.report(1.0, "done")
    n_obs = int(sum(np.isfinite(s.y).sum() for s in train))
    return CalibrationResult(
        model=model.label, model_info=model.describe(), deterministic=deterministic, parameters=params,
        derived=derived, objective_value=nll_hat, n_observations=n_obs, profiles=prof_list,
        derived_profiles=derived_profiles, covariance_method=cov_method, correlations=correlations,
        observation_models=obs_models, bounds=obj.bounds, network_approach=dict(network_approach or {}),
        predictive=pred, forecast=forecast,
        split={"kind": "blocked", "t_split": t_split, "n_train": n_obs,
               "n_test": int(sum(int(np.isfinite(s.y[test_mask[s.column]]).sum()) for s in series)),
               "grid": {"t0": float(obj.grid[0]), "t_end": float(obj.grid[-1]), "n": int(obj.grid.size)}},
        seeds={"seed": int(seed), "crn_seed": int(seed), "search_seed": int(seed), "predictive_seed": int(seed)},
        n_realisations=getattr(model, "n_realisations", None) if not deterministic else None,
        n_evaluations=obj.n_eval, runtime_s=round(time.monotonic() - started, 3), optimiser=how,
        warnings=warnings)


def _list(a: FloatArray) -> list[float | None]:
    return [float(v) if np.isfinite(v) else None for v in np.asarray(a, np.float64)]


__all__ = [
    "CHI2_HALF", "INTERVAL_METHOD", "CalibrationResult", "ObservedSeries", "ParameterBound",
    "ParameterCorrelation", "ProfileLikelihood", "calibrate", "make_grid",
]
