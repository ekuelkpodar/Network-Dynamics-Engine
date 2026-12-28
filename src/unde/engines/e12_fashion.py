"""Engine E12, fashion cycles from copying preferences (A. Acerbi, S. Ghirlanda
and M. Enquist, 'The logic of fashion cycles', PLoS ONE 7 (2012) e32541,
Model 1).

Executes :class:`~unde.spec.FashionPreferenceRule`.  Individuals are of four
types: 0 (neither trait nor preference), P (preference only), T (trait
only) and PT (both).  In a pairwise interaction an observer may copy a
model; the trait and the preference are copied independently, each with the
same probability, which is u except that it is w (> u) when the observer has
the preference and the model the trait (P observers with T or PT models, PT
observers with T models) and v (> u) for T observers with 0 models.  Copying
a feature the model lacks means abandoning it.

With every individual observing one random model per unit of time, the
frequencies follow the paper's Eqs. 1-4, which :func:`rhs` implements; the
preference frequency g = x_P + x_PT can only fall (Eq. 5) and the trait
frequency f = x_T + x_PT rises while (w - u) x_P f > (v - u) x_0 x_T
(Eqs. 6-7), so a trait introduced among preferrers can rise and then vanish:
a fashion cycle.  The initial condition puts the trait on preferrers
(x_PT = f(0), the source's Fig. 2B start g(0) = 0.75, f(0) = 0.05, whose
split is not stated); f(0) must not exceed g(0).

``solver`` "agents" simulates ``population`` individuals with random
sequential updates (one engine step is one unit of time, ``population``
observations); "ode" integrates Eqs. 1-4 over each unit of time.
"""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from ..run.config import InitSpec, StopSpec
from ..spec import FashionPreferenceRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("base", "preferred", "abandon", "preference", "trait", "population")
TYPES = ("0", "P", "T", "PT")


def rhs(_t: float, x: NDArray[np.float64], u: float, v: float, w: float) -> NDArray[np.float64]:
    """Eqs. 1-4 for (x_0, x_P, x_T, x_PT)."""
    x0, xp, xt, xpt = x
    a = w * (1 - w) + u * (1 - u)
    return np.array([
        (v - u) * x0 * xt - 2 * u * (1 - u) * x0 * xpt + a * xp * xt,
        -(w - u) * xp * xpt - (1 - u ** 2 - (1 - w) ** 2) * xt * xp + 2 * u * (1 - u) * x0 * xpt,
        (w - u) * xt * xpt - (v - u) * xt * x0 + 2 * u * (1 - u) * x0 * xpt
        - (1 - w ** 2 - (1 - u) ** 2) * xt * xp,
        (w - u) * xpt * (xp - xt) - 2 * u * (1 - u) * x0 * xpt + a * xp * xt,
    ])


def initial(g0: float, f0: float) -> NDArray[np.float64]:
    """(x_0, x_P, x_T, x_PT) with the trait held by preferrers."""
    return np.array([1.0 - g0, g0 - f0, 0.0, f0])


@numba.njit(cache=True)
def _seed(seed: int) -> None:
    np.random.seed(seed)  # noqa: NPY002  (numba's generator)


@numba.njit(cache=True)
def sweep(pop: NDArray[np.int64], u: float, v: float, w: float) -> None:
    """One unit of time: ``pop.size`` random observer-model encounters.  Type code is
    2 * trait + preference (0: 0, 1: P, 2: T, 3: PT)."""
    n = pop.size
    for _ in range(n):
        i = np.random.randint(0, n)  # noqa: NPY002  (numba's generator)
        j = np.random.randint(0, n)  # noqa: NPY002  (numba's generator)
        o = pop[i]
        m = pop[j]
        if o == m:
            continue
        if (o == 1 and m >= 2) or (o == 3 and m == 2):
            c = w
        elif o == 2 and m == 0:
            c = v
        else:
            c = u
        p, t = o & 1, o >> 1
        if p != (m & 1) and np.random.random() < c:  # noqa: NPY002  (numba's generator)
            p = m & 1
        if t != (m >> 1) and np.random.random() < c:  # noqa: NPY002  (numba's generator)
            t = m >> 1
        pop[i] = 2 * t + p


class FashionPreferenceEngine(SteppedEngine):
    """Engine E12 for Model 1 of the fashion-cycle paper (see the module docstring)."""

    code = "E12"
    default_max_steps = 100_000
    time_label = "Time"
    substrate_kinds = ("none",)
    needs_max_time = True

    def _values(self, params: dict[str, Any], rule: FashionPreferenceRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, FashionPreferenceRule)
        v = self._values(params, rule)
        for name in ("base", "preferred", "abandon", "preference", "trait"):
            if not 0.0 <= v[name] <= 1.0:
                raise ValueError(f"{spec.id}: {name} must lie in [0, 1]")
        if v["trait"] > v["preference"]:
            raise ValueError(f"{spec.id}: the trait starts on preferrers, so f(0) <= g(0)")
        if v["population"] < 2 or v["population"] != int(v["population"]):
            raise ValueError(f"{spec.id}: the population must be a whole number of at least 2")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return {**self._values(params, rule), "solver": rule.solver}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ()

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("trait frequency f", "preference frequency g", "share 0", "share P", "share T",
                "share PT")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        x = initial(c["preference"], c["trait"])
        d: dict[str, Any] = {"x": x, "peak": float(x[2] + x[3]), "peak_time": 0.0}
        if c["solver"] == "agents":
            n = int(c["population"])
            counts = np.floor(x * n).astype(np.int64)
            counts[0] += n - counts.sum()
            d["pop"] = np.repeat(np.arange(4, dtype=np.int64), counts)
            rng = generator(state.seed)
            d["pop"] = rng.permutation(d["pop"])
            _seed(int(rng.integers(2 ** 31)))
            d["x"] = np.bincount(d["pop"], minlength=4) / n
        state.data.update(d)

    def _row(self, state: SteppedState) -> list[float]:
        x = state.data["x"]
        return [float(x[2] + x[3]), float(x[1] + x[3]), *map(float, x)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        u, v, w = c["base"], c["abandon"], c["preferred"]
        if c["solver"] == "agents":
            sweep(d["pop"], u, v, w)
            d["x"] = np.bincount(d["pop"], minlength=4) / d["pop"].size
        else:
            sol = solve_ivp(rhs, (0.0, 1.0), d["x"], args=(u, v, w), rtol=1e-9, atol=1e-12)
            d["x"] = sol.y[:, -1]
        state.time = float(state.step + 1)
        f = float(d["x"][2] + d["x"][3])
        if f > d["peak"]:
            d["peak"], d["peak_time"] = f, state.time
        if c["solver"] == "agents" and f == 0.0:
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        x = d["x"]
        out: dict[str, Any] = {"trait": float(x[2] + x[3]), "preference": float(x[1] + x[3]),
                               "peak_trait": d["peak"], "peak_time": d["peak_time"],
                               "omega": ((c["preferred"] - c["base"]) / (c["abandon"] - c["base"])
                                         if c["abandon"] != c["base"] else float("inf"))}
        for name, val in zip(TYPES, x, strict=True):
            out[f"share_{name}"] = float(val)
        return out
