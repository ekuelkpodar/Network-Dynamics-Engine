"""Observation models: how a latent epidemic trajectory becomes the numbers in a data table.

A model simulates *latent* states as fractions of the population on a fine, uniform
time grid (``S``, ``I``, ``R``, optionally ``E`` or a cumulative flow ``C``). Data are
rarely those states: they are reported cases per day or week, often a fraction of the
true infections, reported late, and noisy. An :class:`ObservationModel` states each of
these steps explicitly, in this order:

1. **quantity** — which latent series is observed:
   ``prevalence`` (the level of ``I``), ``removed`` (the level of ``R``),
   ``cumulative`` (cumulative incidence ``C(t)``: the drop of ``S`` since the start,
   or a cumulative flow series if the model records one) or ``incidence`` (new
   infections per aggregation interval, ``C(t) - C(t - step)``);
2. **delay** — ``none``, a fixed lag ``L`` (the series is shifted: ``X(t - L)``) or a
   discretised gamma distribution (mean, sd) with which the series is convolved
   (for incidence this convolves the new infections, so the total is conserved);
3. **aggregation** — ``step`` in time units: incidence is summed over the interval of
   length ``step`` ending at each observation time; levels are point values;
4. **scale** — population ``N`` (fractions to counts) times reporting fraction ``rho``;
5. **noise** — ``poisson``, ``negative-binomial`` (dispersion ``k``: variance
   ``mu + mu^2 / k``), ``gaussian-log`` (``log(1 + y)`` normal around ``log(1 + mu)``
   with sd ``sd``) or ``none`` (Gaussian with the variance profiled out, i.e. least
   squares).

``rho``, ``k`` (``dispersion``) and ``sd`` may be fitted; :func:`fitted_names` lists
the ones a model marks for fitting and :func:`with_values` returns a copy with values.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator
from scipy.special import gammaln

from ..schemas import Record

FloatArray = NDArray[np.float64]

Quantity = Literal["prevalence", "incidence", "cumulative", "removed"]
Noise = Literal["poisson", "negative-binomial", "gaussian-log", "none"]
Delay = Literal["none", "fixed", "gamma"]

QUANTITIES: tuple[str, ...] = ("prevalence", "incidence", "cumulative", "removed")
NOISES: tuple[str, ...] = ("poisson", "negative-binomial", "gaussian-log", "none")
#: expected counts are floored here before a log is taken (a model that predicts exactly
#: zero cases where cases were seen gets a large but finite penalty instead of -inf)
MU_FLOOR = 1e-9
#: the discretised gamma delay is truncated where its upper tail falls below this
GAMMA_TAIL = 1e-6
#: names of the observation parameters that can be fitted
OBS_PARAMS: tuple[str, ...] = ("rho", "dispersion", "sd")


class ObservationModel(Record):
    """How latent fractions on a time grid become observed numbers (see the module doc)."""

    quantity: Quantity = "incidence"
    #: the latent series used: default ``I`` (prevalence), ``R`` (removed), and for
    #: incidence/cumulative ``C`` when the model records it, else the drop of ``S``
    state: str | None = None
    #: for incidence/cumulative with ``state`` given: ``drop`` (new infections are the
    #: decrease of that series) or ``cumulative`` (the series already is cumulative)
    state_kind: Literal["drop", "cumulative"] = "drop"
    #: population size: latent fractions times ``population`` are counts
    population: float | None = Field(default=None, gt=0)
    #: reporting fraction in (0, 1]
    rho: float = Field(default=1.0, gt=0.0, le=1.0)
    fit_rho: bool = False
    delay: Delay = "none"
    #: fixed delay, in time units
    delay_lag: float = Field(default=0.0, ge=0.0)
    #: gamma delay: mean and standard deviation, in time units
    delay_mean: float | None = Field(default=None, gt=0.0)
    delay_sd: float | None = Field(default=None, gt=0.0)
    #: aggregation interval in time units (1 = daily, 7 = weekly sums of incidence)
    step: float = Field(default=1.0, gt=0.0)
    noise: Noise = "poisson"
    #: negative-binomial dispersion k (variance mu + mu^2 / k)
    dispersion: float | None = Field(default=None, gt=0.0)
    fit_dispersion: bool = False
    #: gaussian-log: standard deviation of log(1 + y)
    sd: float | None = Field(default=None, gt=0.0)
    fit_sd: bool = False

    @model_validator(mode="after")
    def _check(self) -> ObservationModel:
        if self.noise in ("poisson", "negative-binomial") and self.population is None:
            raise ValueError(f"{self.noise} noise describes counts: give the population size")
        if self.noise == "negative-binomial" and self.dispersion is None and not self.fit_dispersion:
            raise ValueError("negative-binomial noise needs a dispersion (or fit_dispersion=true)")
        if self.noise == "gaussian-log" and self.sd is None and not self.fit_sd:
            raise ValueError("gaussian-log noise needs sd (or fit_sd=true)")
        if self.fit_dispersion and self.noise != "negative-binomial":
            raise ValueError("fit_dispersion applies to negative-binomial noise only")
        if self.fit_sd and self.noise != "gaussian-log":
            raise ValueError("fit_sd applies to gaussian-log noise only")
        if self.delay == "fixed" and self.delay_lag <= 0:
            raise ValueError("a fixed delay needs delay_lag > 0")
        if self.delay == "gamma" and (self.delay_mean is None or self.delay_sd is None):
            raise ValueError("a gamma delay needs delay_mean and delay_sd")
        return self


# ---------------------------------------------------------------- parameters


def fitted_names(model: ObservationModel) -> list[str]:
    """The observation parameters this model marks for fitting, in a fixed order."""
    out = []
    if model.fit_rho:
        out.append("rho")
    if model.fit_dispersion:
        out.append("dispersion")
    if model.fit_sd:
        out.append("sd")
    return out


def with_values(model: ObservationModel, values: Mapping[str, float]) -> ObservationModel:
    """A copy of ``model`` with the given observation parameters (``rho``, ``dispersion``, ``sd``) set."""
    upd = {k: float(v) for k, v in values.items() if k in OBS_PARAMS}
    unknown = set(values) - set(OBS_PARAMS)
    if unknown:
        raise ValueError(f"unknown observation parameters {sorted(unknown)}")
    return model.model_copy(update=upd)


# ------------------------------------------------------------------- latent


def _base_series(latent: Mapping[str, FloatArray], model: ObservationModel) -> tuple[FloatArray, bool]:
    """The latent series to observe, and whether it is cumulative (incidence/cumulative)."""
    q = model.quantity
    if q in ("prevalence", "removed"):
        name = model.state or ("I" if q == "prevalence" else "R")
        if name not in latent:
            raise ValueError(f"the model has no latent series {name!r} for {q}")
        return np.asarray(latent[name], np.float64), False
    if model.state is not None:
        if model.state not in latent:
            raise ValueError(f"the model has no latent series {model.state!r}")
        x = np.asarray(latent[model.state], np.float64)
        return (x[0] - x if model.state_kind == "drop" else x - x[0]), True
    if "C" in latent:
        x = np.asarray(latent["C"], np.float64)
        return x - x[0], True
    if "S" not in latent:
        raise ValueError(f"{q} needs a susceptible series S or a cumulative flow C")
    s = np.asarray(latent["S"], np.float64)
    return s[0] - s, True


def gamma_delay_weights(mean: float, sd: float, dt: float) -> FloatArray:
    """Discretised gamma delay on a grid of spacing ``dt``: weight k is P(delay in ((k - 1/2) dt, (k + 1/2) dt]).

    Weight 0 covers [0, dt/2]. The tail beyond the point where the survival falls
    below :data:`GAMMA_TAIL` is dropped and the weights renormalised to sum to one,
    so a delay never creates or destroys cases.
    """
    from scipy.stats import gamma as gamma_dist

    if mean <= 0 or sd <= 0 or dt <= 0:
        raise ValueError("gamma delay mean, sd and the grid step must be positive")
    shape = (mean / sd) ** 2
    scale = sd**2 / mean
    upper = float(gamma_dist.isf(GAMMA_TAIL, shape, scale=scale))
    n = int(np.ceil(upper / dt)) + 1
    edges = (np.arange(n + 1) - 0.5) * dt
    edges[0] = 0.0
    cdf = gamma_dist.cdf(edges, shape, scale=scale)
    w = np.diff(cdf)
    return np.asarray(w / w.sum(), np.float64)


def _uniform(t: FloatArray) -> bool:
    d = np.diff(t)
    return bool(d.size > 0 and np.all(d > 0) and np.ptp(d) <= 1e-6 * float(np.mean(d)))


def apply_delay(x: FloatArray, t: FloatArray, model: ObservationModel) -> FloatArray:
    """Delay a latent series on the grid ``t``; values before the start are the first value."""
    if model.delay == "none":
        return x
    if model.delay == "fixed":
        return np.asarray(np.interp(t - model.delay_lag, t, x, left=x[0]), np.float64)
    if not _uniform(t):
        raise ValueError("a gamma delay needs a uniform time grid")
    assert model.delay_mean is not None and model.delay_sd is not None
    w = gamma_delay_weights(model.delay_mean, model.delay_sd, float(t[1] - t[0]))
    padded = np.concatenate([np.full(w.size - 1, x[0]), x])
    return np.asarray(np.convolve(padded, w, mode="valid"), np.float64)


def default_times(t: FloatArray, model: ObservationModel) -> FloatArray:
    """Observation times when none are given: every grid time, from ``t[0] + step`` for incidence."""
    if model.quantity == "incidence":
        return np.asarray(t[t >= t[0] + model.step - 1e-9 * max(1.0, abs(model.step))], np.float64)
    return t


def expected(latent: Mapping[str, FloatArray], t: FloatArray, model: ObservationModel, *,
             t_obs: FloatArray | None = None, params: Mapping[str, float] | None = None) -> FloatArray:
    """The expected observation at the times ``t_obs`` (default :func:`default_times`).

    ``latent`` holds fractions of the population on the increasing grid ``t``;
    ``params`` may override ``rho``. Times outside the grid raise.
    """
    t = np.asarray(t, np.float64)
    obs_t = default_times(t, model) if t_obs is None else np.asarray(t_obs, np.float64)
    if obs_t.size and (obs_t.min() < t[0] - 1e-9 or obs_t.max() > t[-1] + 1e-9):
        raise ValueError("observation times must lie within the simulated time grid")
    x, cumulative = _base_series(latent, model)
    if x.shape != t.shape:
        raise ValueError("each latent series needs one value per grid time")
    x = apply_delay(x, t, model)
    if model.quantity == "incidence":
        assert cumulative
        hi = np.interp(obs_t, t, x)
        lo = np.interp(obs_t - model.step, t, x, left=x[0])
        val = hi - lo
    else:
        val = np.interp(obs_t, t, x)
    rho = float((params or {}).get("rho", model.rho))
    scale = (model.population or 1.0) * rho
    return np.asarray(val * scale, np.float64)


def sample(mu: FloatArray, model: ObservationModel, rng: np.random.Generator,
           params: Mapping[str, float] | None = None) -> FloatArray:
    """Draw observations around the expected values ``mu`` with the model's noise (seeded by ``rng``).

    ``gaussian-log`` draws are not clipped: ``exp(log(1 + mu) + sd z) - 1`` can be
    slightly below zero when ``mu`` is near zero, as its likelihood allows.
    """
    p = dict(params or {})
    m = np.clip(np.asarray(mu, np.float64), 0.0, None)
    if model.noise == "poisson":
        return rng.poisson(m).astype(np.float64)
    if model.noise == "negative-binomial":
        k = float(p.get("dispersion", model.dispersion or 0.0))
        if k <= 0:
            raise ValueError("negative-binomial sampling needs a positive dispersion")
        return rng.negative_binomial(k, k / (k + np.maximum(m, MU_FLOOR))).astype(np.float64)
    if model.noise == "gaussian-log":
        sd = float(p.get("sd", model.sd or 0.0))
        if sd <= 0:
            raise ValueError("gaussian-log sampling needs a positive sd")
        return np.asarray(np.expm1(np.log1p(m) + sd * rng.standard_normal(m.shape)), np.float64)
    return m.copy()


def observe(latent: Mapping[str, FloatArray], t: FloatArray, model: ObservationModel,
            rng: np.random.Generator | None = None, *, t_obs: FloatArray | None = None,
            params: Mapping[str, float] | None = None) -> FloatArray:
    """Observations of a latent trajectory: the expected values, or a seeded noisy draw if ``rng`` is given."""
    mu = expected(latent, t, model, t_obs=t_obs, params=params)
    return mu if rng is None else sample(mu, model, rng, params)


def log_likelihood(observed: FloatArray, expected_values: FloatArray, model: ObservationModel,
                   extra_params: Mapping[str, float] | None = None) -> float:
    """Log-likelihood of ``observed`` given ``expected_values`` under the model's noise.

    Missing observations (NaN) are skipped. ``extra_params`` may override
    ``dispersion`` and ``sd`` (used while fitting them). Formulas (``y`` observed,
    ``mu`` expected, floored at :data:`MU_FLOOR` before logs):

    * poisson: ``y log mu - mu - log Gamma(y + 1)``;
    * negative-binomial: ``log Gamma(y + k) - log Gamma(k) - log Gamma(y + 1) + k log(k / (k + mu)) + y log(mu / (k + mu))``;
    * gaussian-log: normal log-density of ``log(1 + y)`` with mean ``log(1 + mu)`` and sd ``sd``
      (the likelihood of the transformed data);
    * none: Gaussian with the variance profiled out, ``-n/2 (log(2 pi SSR / n) + 1)``,
      so maximising it is least squares.
    """
    y = np.asarray(observed, np.float64)
    mu = np.asarray(expected_values, np.float64)
    if y.shape != mu.shape:
        raise ValueError("observed and expected values need the same shape")
    ok = np.isfinite(y)
    y, mu = y[ok], mu[ok]
    if y.size == 0:
        return 0.0
    if not np.all(np.isfinite(mu)):
        return float("-inf")
    p = dict(extra_params or {})
    if model.noise == "poisson":
        m = np.maximum(mu, MU_FLOOR)
        return float(np.sum(y * np.log(m) - m - gammaln(y + 1.0)))
    if model.noise == "negative-binomial":
        k = float(p.get("dispersion", model.dispersion or 0.0))
        if k <= 0:
            raise ValueError("negative-binomial likelihood needs a positive dispersion")
        m = np.maximum(mu, MU_FLOOR)
        return float(np.sum(gammaln(y + k) - gammaln(k) - gammaln(y + 1.0) + k * np.log(k / (k + m))
                            + y * np.log(m / (k + m))))
    if model.noise == "gaussian-log":
        sd = float(p.get("sd", model.sd or 0.0))
        if sd <= 0:
            raise ValueError("gaussian-log likelihood needs a positive sd")
        if np.any(y <= -1.0) or np.any(mu <= -1.0):
            return float("-inf")
        z = (np.log1p(y) - np.log1p(mu)) / sd
        return float(np.sum(-0.5 * z**2 - np.log(sd) - 0.5 * np.log(2 * np.pi)))
    n = y.size
    ssr = max(float(np.sum((y - mu) ** 2)), 1e-300)
    return float(-0.5 * n * (np.log(2 * np.pi * ssr / n) + 1.0))


def describe(model: ObservationModel) -> dict[str, Any]:
    """A plain description of the observation model (for reports)."""
    d = model.model_dump(mode="json")
    parts = [f"{model.quantity}"]
    if model.quantity == "incidence":
        parts.append(f"summed over intervals of {model.step:g} time units")
    if model.delay == "fixed":
        parts.append(f"reported {model.delay_lag:g} time units late")
    elif model.delay == "gamma":
        parts.append(f"delayed by a gamma distribution (mean {model.delay_mean:g}, sd {model.delay_sd:g})")
    if model.population is not None:
        parts.append(f"population {model.population:g}")
    parts.append(f"reporting fraction {model.rho:g}{' (fitted)' if model.fit_rho else ''}")
    noise: str = model.noise
    if model.noise == "negative-binomial":
        noise += f" (k = {model.dispersion:g}{', fitted' if model.fit_dispersion else ''})" if model.dispersion \
            else " (k fitted)"
    elif model.noise == "gaussian-log":
        noise += f" (sd = {model.sd:g}{', fitted' if model.fit_sd else ''})" if model.sd else " (sd fitted)"
    parts.append(f"noise {noise}")
    d["text"] = "; ".join(parts)
    return d


__all__ = [
    "MU_FLOOR", "NOISES", "OBS_PARAMS", "QUANTITIES", "ObservationModel", "apply_delay", "default_times",
    "describe", "expected", "fitted_names", "gamma_delay_weights", "log_likelihood", "observe", "sample",
    "with_values",
]
