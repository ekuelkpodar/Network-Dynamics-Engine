"""Engine E9, bucket-brigade (TSS) production lines (J. J. Bartholdi III and
D. D. Eisenstein, 'A production line that balances itself', Oper. Res. 44
(1996) 21-34).

Executes :class:`~unde.spec.BucketBrigadeRule`.  The work content of an item
is the unit interval, split into stations at cumulative contents
0 = P_0 < P_1 < ... < P_m = 1 (Fig. 2).  Worker i, numbered in the direction
of flow, has velocity v_i(x) at position x: a constant v_i times a station
factor c_k shared by all workers, so that every ratio v_i/v_j is constant and
the order condition (1) holds whenever the constants are ordered.

TSS rule: each worker carries her item forward; she is blocked while the
station she is working in, or about to enter, is occupied by her successor
(stations hold one worker; the higher index has priority).  A worker's
station is the k with P_{k-1} <= x < P_k, so a worker waiting at P_k for
station k + 1 occupies k + 1.  When the last worker completes her item the
line resets (Section 1): every worker walks back instantly and takes over
her predecessor's item, and the first worker starts a new one at 0.  The
engine iterates the reset map f exactly (event by event, velocities being
constant within stations) and records the positions x^(t) just after each
reset and the clock time a_n^(t) between completions.

Checked: Theorem 3 (constant velocities ordered slowest first, negligible
blocking: the fixed point x_i* = sum_{j<i} v_j / sum v and production rate
sum v), Theorem 2 (unique fixed point with station-dependent velocities),
Theorem 4 (speeding up or adding a worker never lowers the rate), Fig. 6
(limit cycle for v = (3, 1, 2)) and the examples of Sections 4 and 5.
"""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import BucketBrigadeRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("workers", "slowest", "fastest", "stations", "variation", "items")
MAX_WORKERS = 20
FACTOR_SEED = 1996


@numba.njit(cache=True)
def reset_map(x: NDArray[np.float64], P: NDArray[np.float64],
              V: NDArray[np.float64]) -> tuple[NDArray[np.float64], float, NDArray[np.float64]]:
    """One iteration of the TSS line from positions ``x`` (just after a reset): returns the
    positions after the next reset, the clock time to complete the item and each worker's
    time spent blocked.  ``P`` holds the station boundaries, ``V[i, k]`` worker i's velocity
    in station k + 1."""
    n = len(x)
    m = len(P) - 1
    pos = x.copy()
    t = 0.0
    k = np.empty(n, np.int64)
    sp = np.empty(n)
    idle = np.zeros(n)
    while True:
        for i in range(n):
            k[i] = np.searchsorted(P, pos[i], side="right")
        dt = np.inf
        for i in range(n):
            if k[i] > m or (i < n - 1 and k[i + 1] == k[i]):
                sp[i] = 0.0
            else:
                sp[i] = V[i, k[i] - 1]
                d = (P[k[i]] - pos[i]) / sp[i]
                dt = min(dt, d)
        for i in range(n):
            if sp[i] > 0.0:
                nxt = pos[i] + sp[i] * dt
                if nxt >= P[k[i]] - 1e-12:
                    nxt = P[k[i]]
                pos[i] = nxt
            elif k[i] <= m:
                idle[i] += dt
        t += dt
        if pos[n - 1] >= 1.0:
            break
    out = np.empty(n)
    out[0] = 0.0
    for i in range(1, n):
        out[i] = pos[i - 1]
    return out, t, idle


def boundaries(contents: NDArray[np.float64]) -> NDArray[np.float64]:
    """Station boundaries P_0..P_m from station contents (normalized to sum 1)."""
    c = np.asarray(contents, dtype=float)
    P = np.concatenate([[0.0], np.cumsum(c / c.sum())])
    P[-1] = 1.0
    return P


def velocity_table(v: NDArray[np.float64], m: int, variation: float) -> NDArray[np.float64]:
    """V[i, k] = v_i c_k with station factors c_k drawn once (fixed seed) within 1 +/- variation."""
    factors = 1.0 + variation * (2.0 * np.random.default_rng(FACTOR_SEED).random(m) - 1.0)
    return np.outer(np.asarray(v, dtype=float), factors)


def fixed_point_constant(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Theorem 3: x_i* = sum_{j<i} v_j / sum_j v_j (worker i repeats [x_i*, x_{i+1}*])."""
    v = np.asarray(v, dtype=float)
    return np.concatenate([[0.0], np.cumsum(v)[:-1]]) / v.sum()


class BucketBrigadeEngine(SteppedEngine):
    """Engine E9 for bucket-brigade lines (see the module docstring)."""

    code = "E9"
    default_max_steps = 1_000_000
    time_label = "Items"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: BucketBrigadeRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def _team(self, rule: BucketBrigadeRule, c: dict[str, float]) -> NDArray[np.float64]:
        if rule.velocities:
            return np.asarray(rule.velocities, dtype=float)
        n = int(c["workers"])
        v = np.linspace(c["slowest"], c["fastest"], n) if n > 1 else np.array([c["fastest"]])
        return v[::-1].copy() if rule.order == "fastest_first" else v

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, BucketBrigadeRule)
        c = self._values(params, rule)
        for name in ("workers", "stations", "items"):
            if c[name] != int(c[name]) or c[name] < 1:
                raise ValueError(f"{spec.id}: {name} must be a positive whole number")
        if not rule.velocities and not 0 < c["slowest"] <= c["fastest"]:
            raise ValueError(f"{spec.id}: velocities must satisfy 0 < slowest <= fastest")
        if not 0 <= c["variation"] < 1:
            raise ValueError(f"{spec.id}: station variation must lie in [0, 1)")
        n = len(rule.velocities) or int(c["workers"])
        if n > MAX_WORKERS or c["stations"] > 10_000:
            raise ValueError(f"{spec.id}: at most {MAX_WORKERS} workers and 10,000 stations")
        if any(x <= 0 for x in (*rule.velocities, *rule.work)):
            raise ValueError(f"{spec.id}: velocities and station contents must be positive")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        c: dict[str, Any] = self._values(params, rule)
        v = self._team(rule, c)
        contents = np.asarray(rule.work, dtype=float) if rule.work else np.ones(int(c["stations"]))
        c.update(v=v, P=boundaries(contents), V=velocity_table(v, len(contents), c["variation"]))
        return c

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        n = len(compiled.data["v"])
        return ("cycle time", "production rate",
                *(f"start of worker {i}" for i in range(2, n + 1)))

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = len(state.compiled.data["v"])
        rng = generator(state.seed)
        x = np.concatenate([[0.0], np.sort(rng.random(n - 1))])
        state.data.update(x=x, cycle=np.nan, cycles=[], idle=np.zeros(n))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        a = d["cycle"]
        return [a, 1.0 / a if a == a else np.nan, *d["x"][1:].tolist()]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        x, a, idle = reset_map(d["x"], c["P"], c["V"])
        d.update(x=x, cycle=a, idle=d["idle"] + idle)
        d["cycles"].append(a)
        state.time = float(len(d["cycles"]))
        return "absorbed" if len(d["cycles"]) >= int(c["items"]) else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        v = c["v"]
        cycles = np.asarray(d["cycles"], dtype=float)
        late = cycles[len(cycles) // 2:]
        ordered = bool(np.all(np.diff(v) > 0))
        out: dict[str, Any] = {
            "items": len(cycles), "velocities": v.tolist(), "slowest_to_fastest": ordered,
            "starts": d["x"].tolist(),
            "production_rate": float(1.0 / cycles[-1]) if cycles.size else float("nan"),
            "average_rate_late": float(late.size / late.sum()) if late.size else float("nan"),
            "capacity": float(v.sum()),
            "blocked_time": d["idle"].tolist(),
        }
        if c["variation"] == 0:
            star = fixed_point_constant(v)
            out["theorem_3_fixed_point"] = star.tolist()
            out["distance_to_theorem_3"] = float(np.max(np.abs(d["x"] - star)))
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
