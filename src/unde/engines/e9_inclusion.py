"""Engine E9, the inclusion process (S. Grosskinsky, F. Redig and K. Vafayi,
'Condensation in the inclusion process and related models', J. Stat. Phys.
142 (2011) 952-974; built from the arXiv text 1009.2799v2, Sections 2-4).

Executes :class:`~unde.spec.InclusionRule`.  Continuous time.  K particles
sit on N sites; a particle moves from site i to site j at rate
p(i, j) eta_i (m/2 + eta_j) (generator (1)): the term m/2 is independent
diffusion, the term eta_j the attraction of particles already at j
("inclusion").  The underlying walk p(i, j) is one of

- ``ring``: symmetric nearest-neighbour hopping on a ring of N sites,
  p(i, i +- 1) = 1/2 (the SIP; for N = 2 the two-site system of Section 4.2);
- ``chain``: the asymmetric inclusion process (15) on {1, ..., N} with
  closed ends, rate ``p`` to the right and ``q`` to the left;
- ``complete``: p(i, j) = 1 / (N - 1) between all pairs.

The number of particles is K = round(``density`` x N).  The engine draws
exact jumps (Gillespie) and records, after a warm-up, the time-averaged
occupation histogram of every site, from which the stationary marginals,
the mean profile and the share of the largest pile follow.
"""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from ..analytic_inclusion import canonical_marginal  # noqa: F401
from ..run.config import InitSpec, StopSpec
from ..spec import InclusionRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("sites", "density", "m", "p", "q", "horizon", "warmup", "report")
MAX_CELLS = 20_000_000  # N x (K + 1) histogram cells


def walk(kind: str, n: int, p: float, q: float) -> tuple[NDArray[np.int64], NDArray[np.int64],
                                                       NDArray[np.float64]]:
    """Directed edges (i, j) with rate p(i, j) > 0."""
    src, dst, rate = [], [], []
    if kind == "ring":
        for i in range(n):
            for j in {(i + 1) % n, (i - 1) % n} - {i}:
                src.append(i)
                dst.append(j)
                rate.append(0.5 if n > 2 else 1.0)
    elif kind == "chain":
        for i in range(n - 1):
            src += [i, i + 1]
            dst += [i + 1, i]
            rate += [p, q]
    else:
        for i in range(n):
            for j in range(n):
                if i != j:
                    src.append(i)
                    dst.append(j)
                    rate.append(1.0 / (n - 1))
    return (np.array(src, np.int64), np.array(dst, np.int64), np.array(rate))


@numba.njit(cache=True)
def run_inclusion(t: float, t_end: float, eta: NDArray[np.int64], src: NDArray[np.int64],
                  dst: NDArray[np.int64], rate: NDArray[np.float64], half_m: float,
                  warmup: float, hist: NDArray[np.float64], seed: int) -> tuple[float, int]:
    """Gillespie run from t to t_end; adds time spent with eta_i = n to hist[i, n] after the
    warm-up.  Returns the new time and the number of jumps."""
    np.random.seed(seed)  # noqa: NPY002 - numba kernels use the legacy global state
    ne = src.size
    n = eta.size
    w = np.empty(ne)
    jumps = 0
    while True:
        tot = 0.0
        for e in range(ne):
            w[e] = rate[e] * eta[src[e]] * (half_m + eta[dst[e]])
            tot += w[e]
        dt = np.random.exponential(1.0 / tot) if tot > 0 else np.inf  # noqa: NPY002
        t_next = min(t + dt, t_end)
        a, b = max(t, warmup), t_next
        if b > a:
            for i in range(n):
                hist[i, eta[i]] += b - a
        if t + dt >= t_end:
            return t_end, jumps
        t += dt
        u = np.random.random() * tot  # noqa: NPY002
        acc = 0.0
        e = ne - 1
        for k in range(ne):
            acc += w[k]
            if u < acc:
                e = k
                break
        eta[src[e]] -= 1
        eta[dst[e]] += 1
        jumps += 1


class InclusionEngine(SteppedEngine):
    """Engine E9 for the inclusion process (see the module docstring)."""

    code = "E9"
    default_max_steps = 1_000_000
    time_label = "Time"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: InclusionRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, InclusionRule)
        c = self._values(params, rule)
        if c["sites"] != int(c["sites"]) or not 2 <= c["sites"] <= 500:
            raise ValueError(f"{spec.id}: the number of sites must be a whole number in 2..500")
        k = round(c["density"] * c["sites"])
        if not 1 <= k <= 100_000:
            raise ValueError(f"{spec.id}: density x sites must give 1..100,000 particles")
        if c["sites"] * (k + 1) > MAX_CELLS:
            raise ValueError(f"{spec.id}: too many sites and particles for the histograms")
        if c["m"] <= 0 or c["p"] <= 0 or c["q"] <= 0:
            raise ValueError(f"{spec.id}: m, p and q must be positive")
        if c["horizon"] <= 0 or c["report"] <= 0 or not 0 <= c["warmup"] < c["horizon"]:
            raise ValueError(f"{spec.id}: need 0 <= warm-up < run length and a positive "
                             "report interval")
        if c["horizon"] / c["report"] > 100_000:
            raise ValueError(f"{spec.id}: at most 100,000 report steps")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        c: dict[str, Any] = self._values(params, rule)
        n = int(c["sites"])
        c["n"] = n
        c["k"] = round(c["density"] * n)
        c["src"], c["dst"], c["rate"] = walk(rule.walk, n, c["p"], c["q"])
        return c

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("largest pile share", "occupied sites", "particles on last site")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        eta = np.bincount(rng.integers(0, c["n"], c["k"]), minlength=c["n"]).astype(np.int64)
        state.data.update(t=0.0, eta=eta, hist=np.zeros((c["n"], c["k"] + 1)), jumps=0, rng=rng)

    def _row(self, state: SteppedState) -> list[float]:
        c, eta = state.compiled.data, state.data["eta"]
        return [float(eta.max() / c["k"]), float((eta > 0).sum()), float(eta[-1])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        t_end = min(d["t"] + c["report"], c["horizon"])
        d["t"], j = run_inclusion(d["t"], t_end, d["eta"], c["src"], c["dst"], c["rate"],
                                  c["m"] / 2, c["warmup"], d["hist"],
                                  int(d["rng"].integers(0, 2**31 - 1)))
        d["jumps"] += j
        state.time = float(d["t"])
        return "absorbed" if d["t"] >= c["horizon"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        h = d["hist"]
        span = h[0].sum()
        if span <= 0:
            return {"particles": c["k"], "jumps": int(d["jumps"])}
        prob = h / span  # (N, K+1) time-averaged marginals
        n = np.arange(c["k"] + 1)
        mean = prob @ n
        pooled = prob.mean(axis=0)
        return {
            "particles": c["k"], "jumps": int(d["jumps"]), "averaged_time": float(span),
            "marginals": prob.tolist(),
            "pooled_marginal": pooled.tolist(),
            "mean_profile": mean.tolist(),
            "empty_share": float(prob[:, 0].mean()),
            "last_site_share": float(mean[-1] / c["k"]),
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
