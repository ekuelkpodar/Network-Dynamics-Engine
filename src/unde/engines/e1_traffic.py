"""Engine E1, vehicles on cells: cellular automata for road traffic.

Executes :class:`~unde.spec.VehicleCellRule` specs; :func:`unde.engines.engine_for`
finds this engine from the kind of rule.  There is no network: the vehicles
sit on the cells of a ring (one row) or of a square block of cells whose
opposite edges are joined, at most one vehicle per cell.

One time step, for every vehicle whose stream has its turn, all at once:
speed up by one (up to the maximum speed), slow down to the number of empty
cells in front (counted at the start of the step), slow down by one more with
the slowdown probability, move forward by the speed.  Because the empty cells
are counted before anything moves, a vehicle never enters a cell that was
occupied at the start of the step, and vehicles of one stream never collide.
Vehicles of two streams that move in the same step can aim at the same empty
cell; one of them, chosen with equal probabilities, gets it.

A run starts with the vehicles on cells drawn uniformly at random, at speed
0, from the realisation's NumPy generator; the random slowdowns and the
choices between two vehicles come from one explicit-state stream per run
(:mod:`unde.engines.rng`), so a run does not depend on how it is cut into
recorded rows.  One step of the engine is ``record_every`` time steps.  A run
ends early (``absorbed``) when no vehicle has an empty cell in front of it:
nothing can move again.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, VehicleCellRule
from .base import Compiled
from .rng import seed_state, uniform
from .stepped import SteppedEngine, SteppedState, generator

#: largest number of cells of a grid
MAX_CELLS = 50_000_000

# positions in the integer work array
_STREAK, _JAMMED = 0, 1


@njit(cache=True, nogil=True)
def _advance(n_steps, t0, rows, cols, occ, pos, stream, vel, new_vel, claim,  # type: ignore[no-untyped-def]
             vmax, p, alternate, n_streams, rs, dist, turns, iw):
    """Do up to ``n_steps`` time steps starting with time step ``t0``; returns
    how many were done (fewer when the vehicles are jammed for good).

    ``occ`` holds 0 for an empty cell and stream + 1 for an occupied one,
    ``pos``, ``stream`` and ``vel`` the cell, stream and speed of every
    vehicle.  ``dist[s]`` accumulates the cells travelled by stream s and
    ``turns[s]`` the time steps in which it had its turn.
    """
    n = pos.size
    contested = n_streams == 2 and not alternate
    need = n_streams if alternate else 1
    for k in range(n_steps):
        mover = (t0 + k) % n_streams if alternate else -1
        free = 0
        for i in range(n):
            s = stream[i]
            if mover >= 0 and s != mover:
                continue
            want = min(vel[i] + 1, vmax)
            cell = pos[i]
            r, c = cell // cols, cell % cols
            gap = 0
            while gap < want:
                if s == 0:
                    c = c + 1 if c + 1 < cols else 0
                else:
                    r = r + 1 if r + 1 < rows else 0
                if occ[r * cols + c] != 0:
                    break
                gap += 1
            if gap > 0 or want == 0:
                free += 1
            v = gap
            if v > 0 and p > 0.0 and uniform(rs) < p:
                v -= 1
            new_vel[i] = v
            if contested and v > 0:
                # at most two vehicles aim at a cell: one from the left, one from below
                target = r * cols + c
                other = claim[target]
                if other < 0:
                    claim[target] = i
                elif uniform(rs) < 0.5:
                    new_vel[other] = 0
                    claim[target] = i
                else:
                    new_vel[i] = 0
        for i in range(n):
            s = stream[i]
            if mover >= 0 and s != mover:
                continue
            v = new_vel[i]
            vel[i] = v
            if v > 0:
                cell = pos[i]
                r, c = cell // cols, cell % cols
                if s == 0:
                    c = (c + v) % cols
                else:
                    r = (r + v) % rows
                target = r * cols + c
                occ[cell] = 0
                occ[target] = s + 1
                pos[i] = target
                dist[s] += v
                if contested:
                    claim[target] = -1
        if mover >= 0:
            turns[mover] += 1
        else:
            for s in range(n_streams):
                turns[s] += 1
        if free == 0:
            iw[_STREAK] += 1
            if iw[_STREAK] >= need:
                iw[_JAMMED] = 1
                return k + 1
        else:
            iw[_STREAK] = 0
    return n_steps


def _whole(spec: ModelSpec, params: dict[str, Any], name: str, least: int) -> int:
    v = float(params[name])
    if v != int(v) or v < least:
        raise ValueError(f"{spec.id}: {name} must be a whole number, at least {least}")
    return int(v)


def vehicle_counts(rule: VehicleCellRule, params: dict[str, Any]) -> tuple[int, int, tuple[int, ...]]:
    """(rows, columns, vehicles per stream) for the parameters given."""
    cols = int(float(params[rule.length]))
    rows = cols if rule.square else 1
    cells = rows * cols
    density = float(params[rule.density])
    if rule.stream_share is None:
        return rows, cols, (round(density * cells),)
    share = float(params[rule.stream_share])
    return rows, cols, (round(density * share * cells), round(density * (1.0 - share) * cells))


class VehicleCellEngine(SteppedEngine):
    """Engine E1 for :class:`~unde.spec.VehicleCellRule`.  The start is drawn
    by the model (vehicles on random cells, at rest); there is no free initial
    condition."""

    code = "E1"
    default_max_steps = 100_000
    time_label = "Time step"
    substrate_kinds = ("none",)
    threaded = True  # the kernel releases the GIL

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, VehicleCellRule)
        length = _whole(spec, params, rule.length, 2)
        _whole(spec, params, rule.record_every, 1)
        if rule.max_speed is not None:
            _whole(spec, params, rule.max_speed, 1)
        rows, cols, counts = vehicle_counts(rule, params)
        cells = rows * cols
        if cells > MAX_CELLS:
            raise ValueError(f"{spec.id}: {rule.length} = {length} gives {cells} cells; "
                             f"at most {MAX_CELLS}")
        if sum(counts) < 1:
            raise ValueError(f"{spec.id}: {rule.density} × number of cells rounds to no vehicle at all")
        if sum(counts) > cells:
            raise ValueError(f"{spec.id}: more vehicles than cells")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, VehicleCellRule)
        rows, cols, counts = vehicle_counts(rule, params)
        return {
            "rows": rows, "cols": cols, "counts": counts, "n_streams": len(rule.streams),
            "alternate": rule.schedule == "alternate" and len(rule.streams) > 1,
            "vmax": 1 if rule.max_speed is None else int(float(params[rule.max_speed])),
            "p": 0.0 if rule.slowdown is None else float(params[rule.slowdown]),
            "every": int(float(params[rule.record_every])),
            "warmup": None if rule.warmup is None else float(params[rule.warmup]) * cols,
        }

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        if compiled.data["n_streams"] == 1:
            return ("mean speed", "flow", "share of vehicles standing")
        return ("mean speed", "mean speed of right-movers", "mean speed of up-movers",
                "share of vehicles standing")

    # ---- run -------------------------------------------------------------
    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, d = state.compiled.data, state.data
        if init.mode != "random":
            raise ValueError(f"init mode {init.mode!r} is not available for this model")
        cells = c["rows"] * c["cols"]
        n = sum(c["counts"])
        pos = generator(state.seed).choice(cells, size=n, replace=False).astype(np.int64)
        stream = np.repeat(np.arange(c["n_streams"], dtype=np.int64), c["counts"])
        occ = np.zeros(cells, np.int8)
        occ[pos] = stream + 1
        d.update(pos=pos, stream=stream, occ=occ, vel=np.zeros(n, np.int64),
                 new_vel=np.zeros(n, np.int64), claim=np.full(cells if c["n_streams"] == 2 else 0, -1, np.int64),
                 rs=seed_state(np.uint64(state.seed)), dist=np.zeros(c["n_streams"], np.int64),
                 turns=np.zeros(c["n_streams"], np.int64), iw=np.zeros(2, np.int64), t=0,
                 speeds=[0.0] * c["n_streams"], flow=0.0)
        d["snaps"] = [self._snap(d)]

    @staticmethod
    def _snap(d: dict[str, Any]) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
        return int(d["t"]), tuple(int(x) for x in d["dist"]), tuple(int(x) for x in d["turns"])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        done = int(_advance(c["every"], d["t"], c["rows"], c["cols"], d["occ"], d["pos"], d["stream"],
                            d["vel"], d["new_vel"], d["claim"], c["vmax"], c["p"], c["alternate"],
                            c["n_streams"], d["rs"], d["dist"], d["turns"], d["iw"]))
        d["t"] += done
        state.time = float(d["t"])
        _t0, dist0, turns0 = d["snaps"][-1]
        d["snaps"].append(self._snap(d))
        for s in range(c["n_streams"]):
            took = int(d["turns"][s]) - turns0[s]
            if took > 0:  # a stream that had no turn keeps the speed it last showed
                d["speeds"][s] = (int(d["dist"][s]) - dist0[s]) / (c["counts"][s] * took) if c["counts"][s] else 0.0
        d["flow"] = (int(d["dist"][0]) - dist0[0]) / (c["cols"] * done)
        return "absorbed" if d["iw"][_JAMMED] else None

    # ---- output ----------------------------------------------------------
    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        counts = c["counts"]
        mean = sum(n * v for n, v in zip(counts, d["speeds"], strict=True)) / sum(counts)
        standing = float(np.count_nonzero(d["vel"] == 0)) / d["vel"].size
        if c["n_streams"] == 1:
            return [mean, d["flow"], standing]
        return [mean, d["speeds"][0], d["speeds"][1], standing]

    def _late(self, state: SteppedState) -> tuple[list[float], int]:
        """Mean speed of every stream (cells per turn) over the averaging part
        of the run, and the number of time steps in that part.  Not a number
        when that part is empty."""
        c, snaps = state.compiled.data, state.data["snaps"]
        if c["warmup"] is None:
            first = snaps[(len(snaps) - 1) // 2]
        else:
            first = next((s for s in snaps if s[0] >= c["warmup"]), snaps[-1])
        last = snaps[-1]
        out = []
        for s in range(c["n_streams"]):
            took = last[2][s] - first[2][s]
            n = c["counts"][s]
            out.append((last[1][s] - first[1][s]) / (n * took) if took > 0 and n else float("nan"))
        return out, last[0] - first[0]

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        counts = c["counts"]
        n, cells = sum(counts), c["rows"] * c["cols"]
        jammed = bool(d["iw"][_JAMMED])
        speeds, span = self._late(state)
        if jammed:  # nothing moves from here on
            speeds = [0.0] * len(speeds)
        present = [(k, v) for k, v in zip(counts, speeds, strict=True) if k]
        mean = sum(k * v for k, v in present) / n
        out: dict[str, Any] = {"n_cells": cells, "n_vehicles": n, "density": n / cells,
                               "mean_speed": mean, "jammed": int(jammed), "time_steps": int(d["t"]),
                               "averaged_time_steps": int(span),
                               "final_share_standing": float(np.count_nonzero(d["vel"] == 0)) / n}
        if c["n_streams"] == 1:
            out["flow"] = mean * n / cells
        else:
            out.update(mean_speed_right=speeds[0], mean_speed_up=speeds[1])
        return out

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        order = np.argsort(d["pos"], kind="stable")
        pos = d["pos"][order]
        return {"vehicle_row": pos // c["cols"], "vehicle_column": pos % c["cols"],
                "vehicle_stream": d["stream"][order], "vehicle_speed": d["vel"][order]}


__all__ = ["VehicleCellEngine", "vehicle_counts"]
