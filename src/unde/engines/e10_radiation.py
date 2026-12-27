"""Engine E10, the radiation model of mobility of Simini, Gonzalez,
Maritan and Barabasi (Nature 484 (2012) 96-100).

Executes :class:`~unde.spec.RadiationRule` with no input network.  The
engine builds a country of locations, then runs the source's two-step
job search literally for every job seeker, one origin per step:

1. every location offers one job per ``n_jobs`` residents, each with a
   benefit z drawn from p(z); the seeker notes the best offer at home;
2. the seeker goes through the other locations from the nearest
   outwards and takes the first one whose best offer beats the one at
   home.  If none does, the seeker stays.

The best of k draws from p(z) is drawn exactly as F^-1(U^(1/k)), so the
benefits really come from p(z): uniform, or exponential in the
``exponential_benefits`` variant.  The fluxes that result are compared
with the source's Eq. 2, which says they depend on the populations only.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, RadiationRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("locations", "population", "spread", "commuting", "job_density")


@njit(cache=True)
def _search(order, jobs, seekers, exponential, uniforms):  # type: ignore[no-untyped-def]
    """Destinations of ``seekers`` job seekers from the origin ``order[0]``;
    ``order`` lists every location from the origin outwards.  Returns the
    count arriving at each location (the origin's entry counts those who
    stay) and the number of uniforms used."""
    counts = np.zeros(jobs.size, np.int64)
    origin = order[0]
    u = 0
    for _ in range(seekers):
        home = uniforms[u] ** (1.0 / jobs[origin])
        u += 1
        if exponential:
            home = -math.log(1.0 - home) if home < 1.0 else math.inf
        dest = origin
        for k in range(1, order.size):
            j = order[k]
            best = uniforms[u] ** (1.0 / jobs[j])
            u += 1
            if exponential:
                best = -math.log(1.0 - best) if best < 1.0 else math.inf
            if best > home:
                dest = j
                break
        counts[dest] += 1
    return counts, u


class RadiationEngine(SteppedEngine):
    """Engine E10 for the radiation model (see the module docstring)."""

    code = "E10"
    default_max_steps = 100_000
    time_label = "Origins done"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: RadiationRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, RadiationRule)
        v = self._values(params, rule)
        if v["locations"] != int(v["locations"]) or v["locations"] < 2:
            raise ValueError(f"{spec.id}: the number of locations must be a whole number of "
                             "at least two")
        if rule.uniform_density and round(math.sqrt(v["locations"])) ** 2 != v["locations"]:
            raise ValueError(f"{spec.id}: a uniform density lays the locations on a square "
                             "lattice, so their number must be a perfect square")
        if v["population"] < v["job_density"]:
            raise ValueError(f"{spec.id}: the median population must offer at least one job")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        return {**v, "n": int(v["locations"]), "exponential": rule.exponential_benefits,
                "uniform": rule.uniform_density}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("commuters placed", "stayed home", "mean trip distance")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        n = c["n"]
        if c["uniform"]:
            side = round(math.sqrt(n))
            grid = (np.arange(side) + 0.5) / side
            x, y = (a.ravel() for a in np.meshgrid(grid, grid))
            pop = np.full(n, round(c["population"]), np.int64)
        else:
            x, y = rng.random(n), rng.random(n)
            pop = np.maximum(np.round(c["population"] * np.exp(c["spread"] * rng.standard_normal(n))),
                             c["job_density"]).astype(np.int64)
        jobs = np.maximum(np.round(pop / c["job_density"]), 1.0)
        dist = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
        np.fill_diagonal(dist, -1.0)           # the origin itself comes first
        seekers = np.round(c["commuting"] * pop).astype(np.int64)
        state.data.update(rng=rng, x=x, y=y, pop=pop, jobs=jobs, dist=dist, seekers=seekers,
                          flux=np.zeros((n, n), np.int64), placed=0, stayed=0, distance=0.0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        moved = d["placed"] - d["stayed"]
        return [float(d["placed"]), float(d["stayed"]), d["distance"] / moved if moved else 0.0]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        i = state.step
        order = np.argsort(d["dist"][i], kind="stable")
        need = int(d["seekers"][i]) * c["n"]
        counts, _ = _search(order, d["jobs"], int(d["seekers"][i]), c["exponential"],
                            d["rng"].random(max(need, 1)))
        d["flux"][i] = counts
        d["placed"] += int(counts.sum())
        d["stayed"] += int(counts[i])
        moved = counts.copy()
        moved[i] = 0
        d["distance"] += float(moved @ np.maximum(d["dist"][i], 0.0))
        state.time = float(i + 1)
        return "absorbed" if i + 1 == c["n"] else None

    def _predicted(self, state: SteppedState) -> NDArray[np.float64]:
        """Eq. 2 for every pair, in job counts, with every origin's seekers as T_i
        (stayers included, so the row sums to T_i (1 - m_i / M))."""
        d = state.data
        jobs, n = d["jobs"], d["jobs"].size
        out = np.zeros((n, n))
        for i in range(n):
            order = np.argsort(d["dist"][i], kind="stable")
            ranked = jobs[order]
            before = np.concatenate(([0.0], np.cumsum(ranked[1:])[:-1]))   # s_ij
            m = jobs[i]
            p = m * ranked[1:] / ((m + before) * (m + ranked[1:] + before))
            out[i, order[1:]] = d["seekers"][i] * p
            out[i, i] = d["seekers"][i] * m / jobs.sum()
        return out

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        done = state.step
        flux = d["flux"][:done].astype(np.float64)
        pred = self._predicted(state)[:done]
        off = ~np.eye(c["n"], dtype=bool)[:done]
        big = off & (pred >= 5.0)
        chi2 = float(((flux - pred) ** 2 / np.where(big, pred, 1.0))[big].mean()) if big.any() else 0.0
        dist = np.maximum(d["dist"][:done], 0.0)
        moved_pred = float(pred[off].sum())
        moved = float(flux[off].sum())
        out: dict[str, Any] = {
            "n_locations": c["n"], "origins_done": done, "population": int(d["pop"].sum()),
            "commuters": int(d["placed"]), "stayed_home": int(d["stayed"]),
            "predicted_stayed_home": float(np.trace(pred[:, :done])) if done else 0.0,
            "chi2_per_pair": chi2, "pairs_compared": int(big.sum()),
            "mean_trip_distance": float((flux * dist)[off].sum() / moved) if moved else 0.0,
            "predicted_mean_trip_distance": float((pred * dist)[off].sum() / moved_pred)
            if moved_pred else 0.0,
            "largest_flux": int(flux[off].max()) if done else 0,
            "flux_never_exceeds_origin": bool(np.all(flux.sum(axis=1) <= d["seekers"][:done])),
        }
        if done and c["uniform"]:
            out["distance_exponent"] = self._exponent(state, self._predicted(state))
        return out

    def _exponent(self, state: SteppedState, pred: NDArray[np.float64]) -> float:
        """Slope of log(average Eq. 2 flux) against log(distance), taken from the
        origins within a tenth of the side of the centre, between a tenth and
        four tenths of the side, where the boundary is still out of reach.  It
        tends to -4 as the lattice grows."""
        d = state.data
        central = np.hypot(d["x"] - 0.5, d["y"] - 0.5) <= 0.1
        r = np.maximum(d["dist"][central], 0.0).ravel()
        t = pred[central].ravel()
        edges = np.geomspace(0.1, 0.4, 7)
        mids, means = [], []
        for a, b in pairwise(edges):
            sel = (r >= a) & (r < b)
            if sel.any():
                mids.append(math.sqrt(a * b))
                means.append(float(t[sel].mean()))
        return float(np.polyfit(np.log(mids), np.log(means), 1)[0])

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        flux = d["flux"]
        inflow = flux.sum(axis=0) - np.diag(flux)
        return {"x": d["x"], "y": d["y"], "population": d["pop"].astype(np.float64),
                "jobs": d["jobs"], "outflow": (flux.sum(axis=1) - np.diag(flux)).astype(np.float64),
                "inflow": inflow.astype(np.float64)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        pred = self._predicted(state)
        i, j = np.nonzero(d["flux"])
        keep = i != j
        i, j = i[keep], j[keep]
        return {"origin": i.astype(np.int64), "destination": j.astype(np.int64),
                "commuters": d["flux"][i, j].astype(np.float64), "predicted": pred[i, j]}

