"""Engine E13, Hughes' continuum model of pedestrian flow (R. L. Hughes, 'A
continuum theory for the flow of pedestrians', Transp. Res. B 36 (2002)
507-535).

Executes :class:`~unde.spec.HughesCrowdRule`.  The floor is a grid of square
cells of side h.  Each cell holds a density rho (pedestrians per square
metre).  Pedestrians walk at the speed f(rho) of the local density
(Hypothesis 1, Eq. 2.2) in the direction that lowers the potential phi
fastest (Hypothesis 2, Eq. 2.3), and the potential is the remaining travel
time to the exit, weighted by the discomfort g(rho) (Hypothesis 3, Eq. 2.4):

    |grad phi| = g(rho) / f(rho),   phi = 0 at the exits,

with no flow through walls.  Conservation of pedestrians (Eq. 2.1) is
advanced with a finite-volume scheme:

* the potential is solved afresh before every time step by fast marching
  (first-order upwind, four neighbours), so the route always reflects the
  crowd as it is now;
* the walking direction is minus the upwind gradient of phi, normalised;
* the flux rho f(rho) d is carried across each face with the local
  Lax-Friedrichs (Rusanov) rule, which keeps densities non-negative under
  the step-size bound dt <= cfl h / (2 max |d(rho f)/d rho|).

Three floor plans are built in: a straight corridor (exit at the right
end), flow around a circular pillar in a wide passage (exit at the right
end, Section 8) and flow towards a circular barrier that is itself the goal
(the Jamarat pillar, Section 5, Fig. 4b).  Pedestrians enter through the
left edge at a fixed density.  The discomfort enters the potential as the
product g/f, the travel time times a function of density that Hypothesis 3
states; the printed Eqs. (2.4)-(2.5b) put g in the denominator instead,
which the ``discomfort_as_printed`` flag follows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import HughesCrowdRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("speed", "slope", "rho_trans", "rho_crit", "rho_max", "inflow", "pulse", "length",
         "width", "radius", "cell", "duration", "steps", "cfl")

#: law codes for the kernels
LINEAR, PIECEWISE = 0, 1
#: cell kinds
FLOOR, WALL, EXIT = 0, 1, 2
#: the smallest walking speed used in the potential, as a share of the free speed
SPEED_FLOOR = 1e-3


@njit(cache=True)
def speed_of(rho: float, law: int, a: float, b: float, rt: float, rc: float, rm: float) -> float:
    """Walking speed f(rho): Eq. (3.3) A - B rho, or the three-part law of Eq. (6.2)."""
    if rho <= 0.0:
        return a
    if law == LINEAR:
        return max(a - b * rho, 0.0)
    if rho <= rt:
        return a
    if rho <= rc:
        return float(a * np.sqrt(rt / rho))
    if rho >= rm:
        return 0.0
    return float(a * np.sqrt(rt * rc / (rm - rc)) * np.sqrt(rm - rho) / rho)


@njit(cache=True)
def wave_speed(rho: float, law: int, a: float, b: float, rt: float, rc: float, rm: float) -> float:
    """|d(rho f)/d rho|, the speed of small disturbances (Eqs. 3.12-3.13)."""
    if law == LINEAR:
        return abs(a - 2.0 * b * rho)
    if rho <= rt:
        return a
    if rho <= rc:
        return float(0.5 * a * np.sqrt(rt / rho))
    gap = max(rm - rho, 1e-6 * rm)
    return float(0.5 * a * np.sqrt(rt * rc / (rm - rc)) / np.sqrt(gap))


@njit(cache=True)
def discomfort(rho: float, rc: float, rm: float) -> float:
    """g(rho) of Eq. (6.3): 1 up to rho_crit, then rho (rho_max - rho_crit) / (rho_crit (rho_max - rho))."""
    if rho <= rc:
        return 1.0
    gap = max(rm - rho, 1e-6 * rm)
    return rho * (rm - rc) / (rc * gap)


@njit(cache=True)
def _solve_local(t: NDArray[np.float64], kind: NDArray[np.int8], i: int, j: int, c: float,
                 h: float) -> float:
    ny, nx = t.shape
    inf = np.inf
    tx = inf
    if j > 0 and kind[i, j - 1] != WALL:
        tx = min(tx, t[i, j - 1])
    if j < nx - 1 and kind[i, j + 1] != WALL:
        tx = min(tx, t[i, j + 1])
    ty = inf
    if i > 0 and kind[i - 1, j] != WALL:
        ty = min(ty, t[i - 1, j])
    if i < ny - 1 and kind[i + 1, j] != WALL:
        ty = min(ty, t[i + 1, j])
    a, b = min(tx, ty), max(tx, ty)
    if a == inf:
        return inf
    ch = c * h
    if b == inf or b - a >= ch:
        return a + ch
    return float(0.5 * (a + b + np.sqrt(2.0 * ch * ch - (b - a) ** 2)))


@njit(cache=True)
def _heap_push(hv: NDArray[np.float64], hi: NDArray[np.int64], n: int, v: float, idx: int) -> int:
    k = n
    hv[k], hi[k] = v, idx
    while k > 0:
        par = (k - 1) // 2
        if hv[par] <= hv[k]:
            break
        hv[par], hv[k] = hv[k], hv[par]
        hi[par], hi[k] = hi[k], hi[par]
        k = par
    return n + 1


@njit(cache=True)
def _heap_pop(hv: NDArray[np.float64], hi: NDArray[np.int64], n: int) -> tuple[float, int, int]:
    v, idx = hv[0], hi[0]
    n -= 1
    hv[0], hi[0] = hv[n], hi[n]
    k = 0
    while True:
        lft, rgt, m = 2 * k + 1, 2 * k + 2, k
        if lft < n and hv[lft] < hv[m]:
            m = lft
        if rgt < n and hv[rgt] < hv[m]:
            m = rgt
        if m == k:
            break
        hv[m], hv[k] = hv[k], hv[m]
        hi[m], hi[k] = hi[k], hi[m]
        k = m
    return v, idx, n


@njit(cache=True)
def fast_march(cost: NDArray[np.float64], kind: NDArray[np.int8], h: float) -> NDArray[np.float64]:
    """Travel-time potential: |grad T| = cost, T = 0 on exit cells, walls excluded."""
    ny, nx = cost.shape
    t = np.full((ny, nx), np.inf)
    done = np.zeros((ny, nx), np.bool_)
    cap = 4 * ny * nx + 16
    hv = np.empty(cap)
    hi = np.empty(cap, np.int64)
    n = 0
    for i in range(ny):
        for j in range(nx):
            if kind[i, j] == EXIT:
                t[i, j] = 0.0
                n = _heap_push(hv, hi, n, 0.0, i * nx + j)
    while n > 0:
        v, idx, n = _heap_pop(hv, hi, n)
        i, j = idx // nx, idx % nx
        if done[i, j] or v > t[i, j]:
            continue
        done[i, j] = True
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            a, b = i + di, j + dj
            if a < 0 or a >= ny or b < 0 or b >= nx or done[a, b] or kind[a, b] != FLOOR:
                continue
            tn = _solve_local(t, kind, a, b, cost[a, b], h)
            if tn < t[a, b]:
                t[a, b] = tn
                n = _heap_push(hv, hi, n, tn, a * nx + b)
    return t


@njit(cache=True)
def directions(t: NDArray[np.float64], kind: NDArray[np.int8], h: float
               ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Unit walking direction -grad T / |grad T| from the upwind differences of fast marching."""
    ny, nx = t.shape
    dx = np.zeros((ny, nx))
    dy = np.zeros((ny, nx))
    for i in range(ny):
        for j in range(nx):
            if kind[i, j] != FLOOR or not np.isfinite(t[i, j]):
                continue
            here = t[i, j]
            lw = t[i, j - 1] if j > 0 and kind[i, j - 1] != WALL else np.inf
            rw = t[i, j + 1] if j < nx - 1 and kind[i, j + 1] != WALL else np.inf
            dn = t[i - 1, j] if i > 0 and kind[i - 1, j] != WALL else np.inf
            up = t[i + 1, j] if i < ny - 1 and kind[i + 1, j] != WALL else np.inf
            gx = 0.0
            if min(lw, rw) < here:
                gx = (here - lw) / h if lw < rw else (rw - here) / h
            gy = 0.0
            if min(dn, up) < here:
                gy = (here - dn) / h if dn < up else (up - here) / h
            norm = np.sqrt(gx * gx + gy * gy)
            if norm > 0.0:
                dx[i, j] = -gx / norm
                dy[i, j] = -gy / norm
    return dx, dy


@njit(cache=True)
def advance_fields(rho: NDArray[np.float64], kind: NDArray[np.int8], law: int, a: float, b: float,
                   rt: float, rc: float, rm: float, inflow: float, h: float, cfl: float,
                   until: float, use_g: int, printed: int
                   ) -> tuple[float, float, int]:
    """Advance ``rho`` in place for ``until`` seconds.

    Returns (pedestrians that left through exits, pedestrians that entered, time steps)."""
    ny, nx = rho.shape
    elapsed, out, came, nsteps = 0.0, 0.0, 0.0, 0
    cost = np.empty((ny, nx))
    fx = np.zeros((ny, nx + 1))
    fy = np.zeros((ny + 1, nx))
    q_in = inflow * speed_of(inflow, law, a, b, rt, rc, rm)
    a_in = wave_speed(inflow, law, a, b, rt, rc, rm)
    while elapsed < until - 1e-12:
        amax = a_in
        for i in range(ny):
            for j in range(nx):
                if kind[i, j] == WALL:
                    cost[i, j] = np.inf
                    continue
                r = rho[i, j]
                f = max(speed_of(r, law, a, b, rt, rc, rm), SPEED_FLOOR * a)
                g = discomfort(r, rc, rm) if use_g else 1.0
                cost[i, j] = 1.0 / (g * f) if printed else g / f
                amax = max(amax, wave_speed(r, law, a, b, rt, rc, rm))
        t = fast_march(cost, kind, h)
        dxv, dyv = directions(t, kind, h)
        dt = min(cfl * h / (2.0 * amax), until - elapsed)
        # x faces: face j sits between columns j-1 and j
        for i in range(ny):
            for j in range(nx + 1):
                left_wall = j == 0 or kind[i, j - 1] == WALL
                right_wall = j == nx or kind[i, j] == WALL
                if j == 0:
                    if right_wall:
                        fx[i, j] = 0.0
                        continue
                    rl, ql, al = inflow, q_in, a_in
                    rr = rho[i, 0]
                    qr = rr * speed_of(rr, law, a, b, rt, rc, rm) * dxv[i, 0]
                    ar = wave_speed(rr, law, a, b, rt, rc, rm)
                    fx[i, j] = 0.5 * (ql + qr) - 0.5 * max(al, ar) * (rr - rl)
                    continue
                if left_wall or right_wall:
                    fx[i, j] = 0.0
                    continue
                if j == nx:
                    fx[i, j] = 0.0
                    continue
                rl, rr = rho[i, j - 1], rho[i, j]
                ql = rl * speed_of(rl, law, a, b, rt, rc, rm) * dxv[i, j - 1]
                qr = rr * speed_of(rr, law, a, b, rt, rc, rm) * dxv[i, j]
                al = wave_speed(rl, law, a, b, rt, rc, rm)
                ar = wave_speed(rr, law, a, b, rt, rc, rm)
                fx[i, j] = 0.5 * (ql + qr) - 0.5 * max(al, ar) * (rr - rl)
        for i in range(ny + 1):
            for j in range(nx):
                if i == 0 or i == ny or kind[i - 1, j] == WALL or kind[i, j] == WALL:
                    fy[i, j] = 0.0
                    continue
                rl, rr = rho[i - 1, j], rho[i, j]
                ql = rl * speed_of(rl, law, a, b, rt, rc, rm) * dyv[i - 1, j]
                qr = rr * speed_of(rr, law, a, b, rt, rc, rm) * dyv[i, j]
                al = wave_speed(rl, law, a, b, rt, rc, rm)
                ar = wave_speed(rr, law, a, b, rt, rc, rm)
                fy[i, j] = 0.5 * (ql + qr) - 0.5 * max(al, ar) * (rr - rl)
        for i in range(ny):
            came += fx[i, 0] * h * dt
        for i in range(ny):
            for j in range(nx):
                if kind[i, j] == WALL:
                    continue
                rho[i, j] -= dt / h * (fx[i, j + 1] - fx[i, j] + fy[i + 1, j] - fy[i, j])
                if rho[i, j] < 0.0:
                    rho[i, j] = 0.0
                if rho[i, j] > rm * (1.0 - 1e-9):
                    rho[i, j] = rm * (1.0 - 1e-9)
        # exits absorb: whoever reaches an exit cell walks out
        for i in range(ny):
            for j in range(nx):
                if kind[i, j] == EXIT:
                    out += rho[i, j] * h * h
                    rho[i, j] = 0.0
        elapsed += dt
        nsteps += 1
    return out, came, nsteps


def floor_plan(scenario: str, length: float, width: float, radius: float, h: float
               ) -> tuple[NDArray[np.int8], NDArray[np.float64], NDArray[np.float64]]:
    """Cell kinds and cell-centre coordinates (origin at the pillar centre for the pillar plans)."""
    nx = max(round(length / h), 3)
    ny = max(round(width / h), 1)
    x = (np.arange(nx) + 0.5) * h
    y = (np.arange(ny) + 0.5) * h - ny * h / 2
    if scenario != "corridor":
        x = x - nx * h / 2
    xx, yy = np.meshgrid(x, y)
    kind = np.zeros((ny, nx), np.int8)
    if scenario == "corridor":
        kind[:, -1] = EXIT
    elif scenario == "around_pillar":
        kind[:, -1] = EXIT
        kind[xx ** 2 + yy ** 2 < radius ** 2] = WALL
    else:  # to_pillar: the barrier is the goal; the far end is closed
        r = np.sqrt(xx ** 2 + yy ** 2)
        kind[r < radius] = WALL
        inside = kind == WALL
        ring = np.zeros_like(inside)
        ring[1:, :] |= inside[:-1, :]
        ring[:-1, :] |= inside[1:, :]
        ring[:, 1:] |= inside[:, :-1]
        ring[:, :-1] |= inside[:, 1:]
        kind[ring & ~inside] = EXIT
    return kind, xx, yy


class HughesCrowdEngine(SteppedEngine):
    """Engine E13 for Hughes' continuum crowd (see the module docstring)."""

    code = "E13"
    default_max_steps = 100_000
    time_label = "Seconds"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: HughesCrowdRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, HughesCrowdRule)
        v = self._values(params, rule)
        if not 0 < v["rho_trans"] < v["rho_crit"] < v["rho_max"]:
            raise ValueError(f"{spec.id}: need 0 < rho_trans < rho_crit < rho_max")
        if v["speed"] <= 0 or v["slope"] <= 0 or v["cell"] <= 0:
            raise ValueError(f"{spec.id}: the free speed, slope and cell size must be positive")
        jam = v["speed"] / v["slope"] if rule.law == "linear" else v["rho_max"]
        if not 0 <= v["inflow"] < jam:
            raise ValueError(f"{spec.id}: the entry density must lie below the jam density {jam:g}")
        if rule.scenario != "corridor" and 2 * v["radius"] >= min(v["width"], v["length"]):
            raise ValueError(f"{spec.id}: the pillar does not fit in the floor")
        if v["steps"] != int(v["steps"]) or v["steps"] < 1:
            raise ValueError(f"{spec.id}: steps must be a whole number of at least 1")
        if not 0 < v["cfl"] <= 1:
            raise ValueError(f"{spec.id}: cfl must lie in (0, 1]")
        cells = (v["length"] / v["cell"]) * (v["width"] / v["cell"])
        if cells > 400_000:
            raise ValueError(f"{spec.id}: {cells:.0f} cells is too many; use a coarser cell")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        kind, xx, yy = floor_plan(rule.scenario, v["length"], v["width"], v["radius"], v["cell"])
        return {**v, "kind": kind, "x": xx, "y": yy, "law": LINEAR if rule.law == "linear" else PIECEWISE,
                "use_g": int(rule.discomfort), "printed": int(rule.discomfort_as_printed),
                "scenario": rule.scenario}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("pedestrians on the floor", "leaving per second", "entering per second",
                "largest density")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        kind = c["kind"]
        rho = np.where(kind == FLOOR, c["inflow"], 0.0)
        if c["pulse"] > 0:
            x = c["x"]
            lo, hi = np.quantile(x[0], [0.3, 0.4])
            rho = np.where((kind == FLOOR) & (x >= lo) & (x <= hi), rho + c["pulse"], rho)
        state.data.update(rho=rho, out=0.0, came=0.0, rate_out=0.0, rate_in=0.0, substeps=0)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        rho = d["rho"]
        return [float(rho.sum() * c["cell"] ** 2), d["rate_out"], d["rate_in"], float(rho.max())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        span = c["duration"] / c["steps"]
        out, came, n = advance_fields(d["rho"], c["kind"], int(c["law"]), c["speed"], c["slope"],
                                      c["rho_trans"], c["rho_crit"], c["rho_max"], c["inflow"],
                                      c["cell"], c["cfl"], span, int(c["use_g"]), int(c["printed"]))
        d["out"] += out
        d["came"] += came
        d["rate_out"], d["rate_in"] = out / span, came / span
        d["substeps"] += n
        state.time += span
        return "time-limit" if state.step + 1 >= int(c["steps"]) else None

    def potential(self, state: SteppedState) -> NDArray[np.float64]:
        """The travel-time potential of the current crowd."""
        c, d = state.compiled.data, state.data
        rho = d["rho"]
        law = int(c["law"])
        f = np.vectorize(lambda r: max(speed_of(r, law, c["speed"], c["slope"], c["rho_trans"],
                                                c["rho_crit"], c["rho_max"]),
                                       SPEED_FLOOR * c["speed"]))(rho)
        g = np.vectorize(lambda r: discomfort(r, c["rho_crit"], c["rho_max"]))(rho) \
            if c["use_g"] else np.ones_like(rho)
        cost = 1.0 / (g * f) if c["printed"] else g / f
        cost = np.where(c["kind"] == WALL, np.inf, cost)
        return fast_march(cost, c["kind"], c["cell"])

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        return {"left_total": d["out"], "entered_total": d["came"],
                "pedestrians": float(d["rho"].sum() * c["cell"] ** 2),
                "largest_density": float(d["rho"].max()), "time_steps": d["substeps"],
                "cells": int((c["kind"] != WALL).sum())}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c = state.compiled.data
        return {"density": state.data["rho"].copy(), "potential": self.potential(state),
                "kind": c["kind"].copy(), "x": c["x"].copy(), "y": c["y"].copy()}
