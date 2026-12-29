"""Engine E9, activated random walks (L. T. Rolla and V. Sidoravicius,
'Absorbing-state phase transition for driven-dissipative stochastic
dynamics on Z', Invent. Math. 188 (2012) 127-150).

Executes :class:`~unde.spec.ActivatedRandomWalkRule`.  Particles are active
(A) or sleeping (S).  Each active particle jumps at rate D_A = 1 to the right
neighbour with probability ``bias`` and to the left one otherwise, and turns
to S at the halting rate lambda.  The A -> S transition only takes effect if
the particle is alone on its site (rho . 1 = rho, rho . n = n for n > 1); a
sleeping particle stands still until another particle arrives on its site,
which wakes it at once (A + S -> 2A).  The initial configuration has i.i.d.
Poisson(mu) active particles per site (Theorem 2's nu).

The run is the Gillespie simulation of these rates: each active particle
carries total rate 1 + lambda, so the next event picks an active particle
evenly and a jump with probability 1/(1 + lambda) - which is the
Diaconis-Fulton instruction law of Section 3.  One engine step is one unit
of time.  On a ring of L sites the dynamics conserves mass; it fixates
(every particle asleep) or runs to ``max_time``.  On an open segment the
particles that step off either end are lost, as in the finite-volume
driven-dissipative systems of the introduction.

:func:`stabilize` is the Diaconis-Fulton representation itself: fixed
stacks of instructions at each site, used by legal topplings in any order.
Its final configuration and odometer do not depend on the order (the
abelian property, Lemma 2 of Section 3).
"""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ActivatedRandomWalkRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("sleep", "density", "bias")


@numba.njit(cache=True)
def _seed(seed: int) -> None:
    np.random.seed(seed)  # noqa: NPY002  (numba's generator)


@numba.njit(cache=True)
def advance(pos: NDArray[np.int64], n_active: int, act: NDArray[np.int64],
            sleeper: NDArray[np.int64], lam: float, bias: float, ring: bool,
            t: float, t_end: float, counts: NDArray[np.int64]) -> tuple[int, float, int, int]:
    """Run the dynamics from time ``t`` to ``t_end`` (or fixation).  ``pos[k]`` is the site
    of active particle k (k < n_active), ``act[x]`` the active particles at x, ``sleeper[x]``
    1 if a particle sleeps at x.  ``counts`` accumulates [jumps, sleeps, lost].  Returns
    (n_active, time, jumps this call, particles lost this call)."""
    L = act.size
    p_jump = 1.0 / (1.0 + lam)
    jumps = 0
    lost = 0
    while n_active > 0:
        t += np.random.exponential(1.0 / ((1.0 + lam) * n_active))  # noqa: NPY002  (numba's generator)
        if t > t_end:
            t = t_end
            break
        k = np.random.randint(0, n_active)  # noqa: NPY002  (numba's generator)
        x = pos[k]
        if np.random.random() < p_jump:  # noqa: NPY002  (numba's generator)
            y = x + 1 if np.random.random() < bias else x - 1  # noqa: NPY002  (numba's generator)
            jumps += 1
            act[x] -= 1
            if y < 0 or y >= L:
                if ring:
                    y %= L
                else:          # lost through the boundary
                    n_active -= 1
                    pos[k] = pos[n_active]
                    lost += 1
                    continue
            pos[k] = y
            act[y] += 1
            if sleeper[y] == 1:       # A + S -> 2A
                sleeper[y] = 0
                act[y] += 1
                pos[n_active] = y
                n_active += 1
        elif act[x] == 1 and sleeper[x] == 0:   # alone: A -> S takes effect
            act[x] = 0
            sleeper[x] = 1
            n_active -= 1
            pos[k] = pos[n_active]
            counts[1] += 1
    counts[0] += jumps
    counts[2] += lost
    return n_active, t, jumps, lost


def stabilize(config: NDArray[np.int64], instructions: NDArray[np.int8], order: str,
              rng: np.random.Generator | None = None,
              ring: bool = False) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Stabilize ``config`` (active particles per site) with the Diaconis-Fulton stacks
    ``instructions[x, j]`` (0 sleep, 1 jump left, 2 jump right), toppling an unstable site
    picked by ``order`` ("left": the leftmost, "right": the rightmost, "random").  Returns the
    final configuration (-1 marks a sleeping particle) and the odometer (instructions used per
    site).  Particles leaving the segment are lost unless ``ring``."""
    L = config.size
    act = config.astype(np.int64).copy()
    sleep = np.zeros(L, np.int64)
    used = np.zeros(L, np.int64)
    while True:
        unstable = np.flatnonzero(act > 0)
        if unstable.size == 0:
            break
        if order == "left":
            x = int(unstable[0])
        elif order == "right":
            x = int(unstable[-1])
        else:
            assert rng is not None
            x = int(rng.choice(unstable))
        if used[x] >= instructions.shape[1]:
            raise RuntimeError("instruction stack exhausted")
        ins = int(instructions[x, used[x]])
        used[x] += 1
        if ins == 0:
            if act[x] == 1:
                act[x], sleep[x] = 0, 1
            continue
        y = x + (1 if ins == 2 else -1)
        act[x] -= 1
        if not 0 <= y < L:
            if not ring:
                continue
            y %= L
        act[y] += 1 + sleep[y]
        sleep[y] = 0
    return np.where(sleep == 1, -1, act), used


class ActivatedRandomWalkEngine(SteppedEngine):
    """Engine E9 for activated random walks (see the module docstring)."""

    code = "E9"
    default_max_steps = 100_000
    time_label = "Time"
    substrate_kinds = ("static",)
    needs_max_time = True

    def _values(self, params: dict[str, Any], rule: ActivatedRandomWalkRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ActivatedRandomWalkRule)
        v = self._values(params, rule)
        if v["sleep"] <= 0:
            raise ValueError(f"{spec.id}: the halting rate lambda must be positive")
        if v["density"] < 0:
            raise ValueError(f"{spec.id}: the particle density must be non-negative")
        if not 0.0 <= v["bias"] <= 1.0:
            raise ValueError(f"{spec.id}: the probability of a right jump must lie in [0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        n = graph.n_nodes
        deg = np.diff(graph.indptr)
        if n < 2 or deg.max() > 2:
            raise ValueError(f"{spec.id}: activated random walks run on a ring or a path of "
                             "sites (a one-dimensional lattice)")
        return {**self._values(params, rule), "L": n, "ring": rule.boundary == "ring"}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("active particles per site", "sleeping particles per site", "particles per site")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        L = int(c["L"])
        rng = generator(state.seed)
        act = rng.poisson(c["density"], size=L).astype(np.int64)
        total = int(act.sum())
        pos = np.empty(max(total, 1) + 1, np.int64)
        pos[:total] = np.repeat(np.arange(L), act)
        _seed(int(rng.integers(2 ** 31)))
        state.data.update(act=act, sleeper=np.zeros(L, np.int64), pos=pos, n_active=total,
                          start=total, counts=np.zeros(3, np.int64), fixated_at=None)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        L = d["act"].size
        a, s = int(d["n_active"]), int(d["sleeper"].sum())
        return [a / L, s / L, (a + s) / L]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d, c = state.data, state.compiled.data
        if d["n_active"] == 0:
            return "absorbed"
        n_active, t, _, _ = advance(d["pos"], int(d["n_active"]), d["act"], d["sleeper"],
                                    float(c["sleep"]), float(c["bias"]), bool(c["ring"]),
                                    float(state.time), float(state.time) + 1.0, d["counts"])
        d["n_active"] = int(n_active)
        state.time = float(t)
        if n_active == 0:
            d["fixated_at"] = float(t)
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d, c = state.data, state.compiled.data
        L = d["act"].size
        lam = float(c["sleep"])
        a, s = int(d["n_active"]), int(d["sleeper"].sum())
        return {"sites": L, "particles_start": d["start"], "particles": a + s,
                "active": a, "sleeping": s, "density_start": d["start"] / L,
                "density": (a + s) / L, "fixated": a == 0,
                "fixation_time": d["fixated_at"] if d["fixated_at"] is not None else float("nan"),
                "jumps": int(d["counts"][0]), "sleep_events": int(d["counts"][1]),
                "lost": int(d["counts"][2]),
                "critical_density_lower_bound": lam / (1.0 + lam)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"active": d["act"].astype(np.float64), "sleeping": d["sleeper"].astype(np.float64)}
