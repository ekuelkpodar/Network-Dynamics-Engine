"""Colliding cascades in a ternary hierarchy as run by engine E7 (A.
Gabrielov, V. Keilis-Borok, I. Zaliapin and W. I. Newman, 'Critical
transitions in colliding cascades', Phys. Rev. E 62 (2000) 237-249).

Executes :class:`~unde.spec.CollidingCascadesRule`, in the dimensionless
form of Sec. II F.  Elements sit on a ternary tree of ``depth`` levels,
level m (1 at the bottom) holding 3^(depth - m) of them.  Each carries a
load sigma and a state f (0 whole, 1 broken).  Load enters at the top
(U = 1) and flows down: an element passes load at rate W = gamma sigma /
(1 - sigma) when whole and alpha sigma when broken, and receives
U = C W_parent + (1 - C)/2 (W_sibling1 + W_sibling2) (Eq. 2.10).  A whole
element fails when sigma >= q^-(broken children) s^-(broken siblings)
(Eq. 2.7); since a whole element's load stays below 1, failures start
with the bottom level's 'juvenile cracking': a bottom element whose load
has risen to within epsilon of the whole steady state 1 / (1 + gamma)
fails after an exponential delay of mean lambda.  A broken element heals
once it has had, for an exponential delay of mean L, at least n whole
children and a load below its threshold (Eq. 2.8; below 1 at the bottom,
Eq. 2.9).

Healing: the source's 'heals when the following two conditions hold during
the ensuing exponentially distributed time interval' is read by default as:
the delay is drawn when the element fails, and the element heals at the
first moment after it that the conditions hold.  Read literally instead
(``healing="held_throughout"``: the conditions must hold for a whole delay,
which restarts whenever they lapse), the upper levels never heal once
the bottom is active, because two of three children are seldom whole for
that long, and the system stays broken after its first major event.

Integration: steps of dt; the whole elements' stiff outflow is integrated
implicitly (a quadratic per element), the broken ones' exactly, with the
inflows of the step frozen.  Failures that a failure makes possible happen
in the same instant, so an inverse cascade can climb several levels at
once; the elements failing in one step form one event, whose magnitude is
the highest level among them (Sec. II G).  The source does not say what
happens to a pending crack delay when the load falls back; it is
cancelled here and drawn afresh the next time the load is high enough.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import CollidingCascadesRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("depth", "gamma", "alpha", "transfer", "q", "s", "epsilon", "crack_delay",
         "heal_delay", "heal_children", "dt", "duration")


@njit(cache=True)
def _seed(value):  # type: ignore[no-untyped-def]
    """Seed the generator the compiled kernels draw from."""
    np.random.seed(value)  # noqa: NPY002  (seeds numba's own generator)


def build_tree(depth: int) -> tuple[NDArray[np.int64], ...]:
    """Level (1 at the bottom), position, parent, children (n x 3) and siblings (n x 2) of
    every element; -1 where there is none.  Elements are numbered bottom level first."""
    counts = [3 ** (depth - m) for m in range(1, depth + 1)]
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    n = int(offsets[-1])
    level = np.zeros(n, np.int64)
    position = np.zeros(n, np.int64)
    parent = np.full(n, -1, np.int64)
    children = np.full((n, 3), -1, np.int64)
    siblings = np.full((n, 2), -1, np.int64)
    for m in range(1, depth + 1):
        for g in range(counts[m - 1]):
            i = offsets[m - 1] + g
            level[i], position[i] = m, g
            if m < depth:
                parent[i] = offsets[m] + g // 3
                first = 3 * (g // 3)
                siblings[i] = [offsets[m - 1] + first + k for k in range(3) if first + k != g]
            if m > 1:
                children[i] = [offsets[m - 2] + 3 * g + k for k in range(3)]
    return level, position, parent, children, siblings


@njit(cache=True)
def _threshold(i, broken, children, siblings, q, s):  # type: ignore[no-untyped-def]
    nc = 0
    for k in range(3):
        c = children[i, k]
        if c >= 0 and broken[c]:
            nc += 1
    ns = 0
    for k in range(2):
        b = siblings[i, k]
        if b >= 0 and broken[b]:
            ns += 1
    return q ** (-nc) * s ** (-ns)


@njit(cache=True)
def advance(load, broken, crack_at, heal_at, level, parent, children, siblings,  # type: ignore[no-untyped-def]
            t, steps, dt, gamma, alpha, transfer, q, s, epsilon, crack_delay, heal_delay,
            heal_children, ev_t, ev_m, ev_g, ev_n, position, n_events, heal_mode):
    """Run ``steps`` steps from time t; failures are appended to the event buffers
    (time, magnitude, position of the highest element, elements failing).  Returns the new
    time and event count; stops early (returning a negative count) if a buffer fills."""
    n = load.shape[0]
    top = n - 1
    w = np.empty(n)
    u = np.empty(n)
    ready = 1.0 / (1.0 + gamma) - epsilon
    decay = np.exp(-alpha * dt)
    failed = np.zeros(n, np.bool_)
    for _ in range(steps):
        for i in range(n):
            w[i] = alpha * load[i] if broken[i] else gamma * load[i] / (1.0 - load[i])
        for i in range(n):
            if i == top:
                u[i] = 1.0
            else:
                u[i] = transfer * w[parent[i]] + 0.5 * (1.0 - transfer) * (
                    w[siblings[i, 0]] + w[siblings[i, 1]])
        for i in range(n):
            if broken[i]:
                eq = u[i] / alpha
                load[i] = eq + (load[i] - eq) * decay
            else:
                a = load[i] + dt * u[i]
                b = 1.0 + a + dt * gamma
                load[i] = 0.5 * (b - np.sqrt(b * b - 4.0 * a))
        t += dt
        # juvenile cracking at the bottom level
        count = 0
        highest = 0
        where = 0
        for i in range(n):
            failed[i] = False
        for i in range(n):
            if level[i] != 1 or broken[i]:
                continue
            if load[i] >= ready:
                if crack_at[i] < 0:
                    crack_at[i] = t + np.random.exponential(crack_delay)  # noqa: NPY002
                elif t >= crack_at[i]:
                    broken[i] = True
                    failed[i] = True
                    crack_at[i] = -1.0
                    if heal_mode == 1:
                        heal_at[i] = t + np.random.exponential(heal_delay)  # noqa: NPY002
                    count += 1
            else:
                crack_at[i] = -1.0
        # failures through weakened thresholds, repeated until none in this instant
        changed = True
        while changed:
            changed = False
            for i in range(n):
                if broken[i]:
                    continue
                if load[i] >= _threshold(i, broken, children, siblings, q, s):
                    broken[i] = True
                    failed[i] = True
                    crack_at[i] = -1.0
                    if heal_mode == 1:
                        heal_at[i] = t + np.random.exponential(heal_delay)  # noqa: NPY002
                    count += 1
                    changed = True
        if count > 0:
            for i in range(n):
                if failed[i] and level[i] > highest:
                    highest = level[i]
                    where = position[i]
            if n_events >= ev_t.shape[0]:
                return t, -n_events
            ev_t[n_events] = t
            ev_m[n_events] = highest
            ev_g[n_events] = where
            ev_n[n_events] = count
            n_events += 1
        # healing
        for i in range(n):
            if not broken[i] or failed[i]:
                continue
            ok = True
            if level[i] == 1:
                ok = load[i] < 1.0
            else:
                whole = 0
                for k in range(3):
                    if not broken[children[i, k]]:
                        whole += 1
                ok = whole >= heal_children and load[i] < _threshold(
                    i, broken, children, siblings, q, s)
            if heal_mode == 0:
                if ok:
                    if heal_at[i] < 0:
                        heal_at[i] = t + np.random.exponential(heal_delay)  # noqa: NPY002
                    elif t >= heal_at[i]:
                        broken[i] = False
                        heal_at[i] = -1.0
                else:
                    heal_at[i] = -1.0
            elif ok and t >= heal_at[i]:
                broken[i] = False
                heal_at[i] = -1.0
    return t, n_events


def aftershock_mask(depth: int, times: NDArray[np.float64], mags: NDArray[np.int64],
                    pos: NDArray[np.int64]) -> NDArray[np.bool_]:
    """Appendix: an event is an aftershock if it is a child or a sibling of an earlier
    main shock of magnitude m >= its own, within T(m) = m time units of it."""
    after = np.zeros(len(times), bool)
    mains: list[int] = []
    for k in range(len(times)):
        for j in reversed(mains):
            if times[k] - times[j] > depth:
                break
            m, g = int(mags[j]), int(pos[j])
            if times[k] - times[j] > m or mags[k] > m:
                continue
            child = mags[k] == m - 1 and pos[k] // 3 == g
            sibling = mags[k] == m and pos[k] // 3 == g // 3 and pos[k] != g
            if child or sibling:
                after[k] = True
                break
        if not after[k]:
            mains.append(k)
    return after


class CollidingCascadesEngine(SteppedEngine):
    """Engine E7 for colliding cascades (see the module docstring).  A step of the run is
    one time unit."""

    code = "E7"
    default_max_steps = 10_000_000
    time_label = "Time"
    substrate_kinds = ("none",)
    threaded = True

    def _values(self, params: dict[str, Any], rule: CollidingCascadesRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, CollidingCascadesRule)
        v = self._values(params, rule)
        if v["depth"] != int(v["depth"]) or not 2 <= v["depth"] <= 12:
            raise ValueError(f"{spec.id}: depth must be a whole number from 2 to 12")
        if v["heal_children"] != int(v["heal_children"]) or not 0 <= v["heal_children"] <= 3:
            raise ValueError(f"{spec.id}: heal_children must be 0, 1, 2 or 3")
        if not 0 <= v["transfer"] <= 1:
            raise ValueError(f"{spec.id}: transfer must lie between 0 and 1")
        if v["q"] < 1 or v["s"] < 1:
            raise ValueError(f"{spec.id}: q and s must be at least 1")
        for name in ("gamma", "alpha", "crack_delay", "heal_delay", "dt", "duration"):
            if v[name] <= 0:
                raise ValueError(f"{spec.id}: {name} must be positive")
        if not 0 <= v["epsilon"] < 1 / (1 + v["gamma"]):
            raise ValueError(f"{spec.id}: epsilon must be at least 0 and below 1/(1+gamma)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return {**self._values(params, rule),
                "heal_mode": 1 if rule.healing == "after_delay" else 0}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("events", "largest magnitude", "broken elements", "load of the top element",
                "mean load at the bottom")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        depth = int(c["depth"])
        level, position, parent, children, siblings = build_tree(depth)
        n = len(level)
        rng = generator(state.seed)
        _seed(int(rng.integers(2**31)))
        cap = 1 << 16
        state.data.update(
            depth=depth, n=n, level=level, position=position, parent=parent,
            children=children, siblings=siblings, load=np.zeros(n),
            broken=np.zeros(n, np.bool_), crack_at=np.full(n, -1.0), heal_at=np.full(n, -1.0),
            t=0.0, ev_t=np.zeros(cap), ev_m=np.zeros(cap, np.int64),
            ev_g=np.zeros(cap, np.int64), ev_n=np.zeros(cap, np.int64), n_events=0,
            row=[0.0, 0.0, 0.0, 0.0, 0.0], full=False)

    def _row(self, state: SteppedState) -> list[float]:
        return list(state.data["row"])

    def _grow(self, d: dict[str, Any]) -> None:
        for key in ("ev_t", "ev_m", "ev_g", "ev_n"):
            d[key] = np.concatenate([d[key], np.zeros_like(d[key])])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        steps = max(1, round(1.0 / c["dt"]))
        dt = 1.0 / steps
        before = d["n_events"]
        while True:
            t, count = advance(
                d["load"], d["broken"], d["crack_at"], d["heal_at"], d["level"], d["parent"],
                d["children"], d["siblings"], d["t"], steps, dt, c["gamma"], c["alpha"],
                c["transfer"], c["q"], c["s"], c["epsilon"], c["crack_delay"],
                c["heal_delay"], int(c["heal_children"]), d["ev_t"], d["ev_m"], d["ev_g"],
                d["ev_n"], d["position"], d["n_events"], c["heal_mode"])
            if count >= 0:
                break
            raise RuntimeError("event buffer overflow")  # pragma: no cover
        d["t"], d["n_events"] = t, count
        if count > len(d["ev_t"]) // 2:
            self._grow(d)
        mags = d["ev_m"][before:count]
        bottom = d["level"] == 1
        d["row"] = [float(count - before), float(mags.max()) if mags.size else 0.0,
                    float(d["broken"].sum()), float(d["load"][-1]),
                    float(d["load"][bottom].mean())]
        state.time = float(state.step + 1)
        return "time-limit" if state.time >= c["duration"] - 1e-9 else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        k = d["n_events"]
        times, mags, pos = d["ev_t"][:k], d["ev_m"][:k], d["ev_g"][:k]
        depth = d["depth"]
        counts = [int(np.sum(mags == m)) for m in range(1, depth + 1)]
        after = aftershock_mask(depth, times, mags, pos) if k else np.zeros(0, bool)
        return {
            "elements": d["n"],
            "whole_steady_load": 1.0 / (1.0 + c["gamma"]),
            "broken_steady_load": 1.0 / c["alpha"],
            "events": k,
            "events_by_magnitude": counts,
            "major_event_times": times[mags == depth].tolist(),
            "aftershock_share": float(after.mean()) if k else 0.0,
            "event_times": times.tolist(),
            "event_magnitudes": mags.tolist(),
            "event_positions": pos.tolist(),
            "event_sizes": d["ev_n"][:k].tolist(),
            "aftershock": after.tolist(),
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"load": d["load"].copy(), "broken": d["broken"].astype(float),
                "level": d["level"].astype(float), "position": d["position"].astype(float)}
