"""Engine E10, random sequential adsorption (J. W. Evans, 'Random and
cooperative sequential adsorption', Rev. Mod. Phys. 65 (1993) 1281).

Executes :class:`~unde.spec.RandomAdsorptionRule`.  The lattice is a ring
of N sites or a periodic square lattice of side floor(sqrt(N)).  Every
site (every nearest-neighbour pair, for dimers) is attempted at rate 1.
Once an attempt fails because the site is blocked or occupied it can
never succeed later, since sites are never vacated, so only each site's
first attempt matters: the engine draws one exponential time per site
(per pair) and processes them in order.  A monomer lands if its site is
empty and no occupied site lies within the exclusion radius (Euclidean,
in lattice spacings); a dimer lands if both sites are empty.

Each step advances time to the next of ``steps`` evenly spaced times up
to ``max_time`` and records the coverage (occupied sites over N) and the
sticking probability (the chance that a random attempt would now succeed).
The jammed coverage is found by processing every remaining attempt.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..analytic_adsorption import flory_dimer_coverage, monomer_exclusion_coverage
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, RandomAdsorptionRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("sites", "exclusion", "max_time", "steps")


def offsets(lattice: str, radius: float) -> NDArray[np.int64]:
    """The (dx, dy) of every site a monomer blocks, itself excluded."""
    r = math.floor(radius + 1e-9)
    out = [(dx, dy) for dx in range(-r, r + 1) for dy in (range(-r, r + 1) if lattice == "square"
                                                         else (0,))
           if (dx, dy) != (0, 0) and dx * dx + dy * dy <= radius * radius + 1e-9]
    return np.array(out, np.int64).reshape(-1, 2)


@njit(cache=True)
def _monomers(order, start, stop, width, height, off, occ, blocked):  # type: ignore[no-untyped-def]
    """Process monomer attempts order[start:stop]; returns the number that landed."""
    landed = 0
    for e in range(start, stop):
        s = order[e]
        if occ[s] or blocked[s]:
            continue
        occ[s] = True
        landed += 1
        x, y = s % width, s // width
        for k in range(off.shape[0]):
            nx = (x + off[k, 0]) % width
            ny = (y + off[k, 1]) % height
            blocked[ny * width + nx] += 1
    return landed


@njit(cache=True)
def _dimers(order, start, stop, width, height, occ):  # type: ignore[no-untyped-def]
    """Process dimer attempts order[start:stop]: pair e is site e // 2 with its right
    (even e) or upper (odd e) neighbour.  Returns the number that landed."""
    landed = 0
    for e in range(start, stop):
        b = order[e]
        s = b // 2
        x, y = s % width, s // width
        if b % 2 == 0:
            t = y * width + (x + 1) % width
        else:
            t = ((y + 1) % height) * width + x
        if occ[s] or occ[t]:
            continue
        occ[s] = True
        occ[t] = True
        landed += 1
    return landed


class RandomAdsorptionEngine(SteppedEngine):
    """Engine E10 for random sequential adsorption (see the module docstring)."""

    code = "E10"
    default_max_steps = 100_000
    time_label = "Time"
    substrate_kinds = ("none",)
    threaded = True

    def _values(self, params: dict[str, Any], rule: RandomAdsorptionRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, RandomAdsorptionRule)
        v = self._values(params, rule)
        for name in ("sites", "steps"):
            if v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number")
        side = math.isqrt(int(v["sites"])) if rule.lattice == "square" else int(v["sites"])
        if side <= 2 * v["exclusion"] + 1:
            raise ValueError(f"{spec.id}: the lattice must be wider than the excluded zone")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        n = int(v["sites"])
        width, height = (math.isqrt(n), math.isqrt(n)) if rule.lattice == "square" else (n, 1)
        return {**v, "lattice": rule.lattice, "particle": rule.particle, "width": width,
                "height": height}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        c = compiled.data
        exact = c["lattice"] == "chain" and (c["particle"] == "dimer"
                                             or c["exclusion"] == int(c["exclusion"]))
        return ("coverage", "sticking probability",
                *(("predicted coverage",) if exact else ()))

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        n = c["width"] * c["height"]
        pairs = c["particle"] == "dimer"
        events = 2 * n if pairs else n
        keep = np.ones(events, bool)
        if pairs and c["height"] == 1:
            keep[1::2] = False  # a ring has no upper neighbours
        idx = np.flatnonzero(keep)
        times = rng.exponential(1.0, idx.size)
        order = np.argsort(times)
        state.data.update(order=idx[order].astype(np.int64), times=times[order], pos=0,
                          n=n, occ=np.zeros(n, np.bool_), blocked=np.zeros(n, np.int32),
                          off=offsets(c["lattice"], c["exclusion"]), attempts=idx.size,
                          row=[0.0, 1.0, 0.0][:len(self.series_names(state.compiled))],
                          now=0.0, jammed=None)

    def _advance(self, state: SteppedState, until: float) -> None:
        c, d = state.compiled.data, state.data
        stop = int(np.searchsorted(d["times"], until, side="right"))
        if c["particle"] == "dimer":
            _dimers(d["order"], d["pos"], stop, c["width"], c["height"], d["occ"])
        else:
            _monomers(d["order"], d["pos"], stop, c["width"], c["height"], d["off"], d["occ"],
                      d["blocked"])
        d["pos"] = stop

    def _sticking(self, state: SteppedState) -> float:
        c, d = state.compiled.data, state.data
        occ = d["occ"]
        if c["particle"] == "monomer":
            return float(np.mean(~occ & (d["blocked"] == 0)))
        grid = occ.reshape(c["height"], c["width"])
        free = ~grid & ~np.roll(grid, -1, axis=1)
        if c["height"] > 1:
            free = np.concatenate([free.ravel(), (~grid & ~np.roll(grid, -1, axis=0)).ravel()])
        return float(np.mean(free))

    def _row(self, state: SteppedState) -> list[float]:
        return list(state.data["row"])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        steps = int(c["steps"])
        t = c["max_time"] * (state.step + 1) / steps
        self._advance(state, t)
        row = [float(d["occ"].mean()), self._sticking(state)]
        if len(self.series_names(state.compiled)) == 3:
            row.append(flory_dimer_coverage(t) if c["particle"] == "dimer"
                       else monomer_exclusion_coverage(t, int(c["exclusion"])))
        d.update(row=row, now=t)
        state.time = t
        if state.step + 1 >= steps:
            snapshot = d["occ"].copy(), d["blocked"].copy(), d["pos"]
            self._advance(state, np.inf)
            d["jammed"] = float(d["occ"].mean())
            d["jammed_occ"] = d["occ"]
            d["occ"], d["blocked"], d["pos"] = snapshot
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        return {"sites": d["n"], "width": c["width"], "height": c["height"],
                "blocked_neighbours": len(d["off"]) if c["particle"] == "monomer" else 0,
                "time": d["now"], "coverage": d["row"][0], "sticking": d["row"][1],
                "jammed_coverage": d["jammed"]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        out = {"occupied": d["occ"].astype(np.float64)}
        if "jammed_occ" in d:
            out["occupied_when_jammed"] = d["jammed_occ"].astype(np.float64)
        return out
