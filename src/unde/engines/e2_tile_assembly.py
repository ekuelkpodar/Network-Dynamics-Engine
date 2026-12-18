"""Engine E2, the Tile Assembly Model (P. W. K. Rothemund and E. Winfree,
'The program-size complexity of self-assembled squares', Proc. 32nd ACM
STOC, 459-468 (2000)).

Executes :class:`~unde.spec.TileAssemblyRule` with no network; the square
lattice Z x Z is the model's own.  The seed tile sits at (0, 0).  One step
adds one tile: among all (site, tile) pairs where the site is empty, next to
the assembly and inside the window, and the tile's summed bond strength with
its neighbours is at least the temperature tau, one is drawn uniformly at
random.  The run stops when no tile can be added: the assembly is terminal.

Windows: the counter grows in x from -N to 0 and y from 0 to 2^N - 1 (all
values of an N-bit counter); the squares in a frame N wide around the
target square, so that overgrowth (e.g. at the wrong temperature) shows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_tiles import (
    DIRS,
    TileSystem,
    ta_binary_counter,
    ta_comb_square,
    ta_counter_value,
    ta_free_energy,
    ta_is_square,
    ta_square_2n,
    ta_square_n2,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, TileAssemblyRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

_LIMITS = {"counter": 10, "square-n2": 30, "comb": 200, "square-2n": 200}


class TileAssemblyEngine(SteppedEngine):
    """Engine E2 for the Tile Assembly Model (see the module docstring)."""

    code = "E2"
    default_max_steps = 1_000_000
    substrate_kinds = ("none",)
    time_label = "Tile"
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TileAssemblyRule)
        n = float(params[rule.size_param])
        top = _LIMITS[rule.tiles]
        low = 1 if rule.tiles == "counter" else 2
        if n != int(n) or not low <= n <= top:
            raise ValueError(f"{spec.id}: {rule.size_param} must be a whole number from {low} to {top} "
                             f"for the {rule.tiles} tiles")
        if rule.temperature is not None and rule.temperature < 1:
            raise ValueError(f"{spec.id}: the temperature must be at least 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, TileAssemblyRule)
        n = int(float(params[rule.size_param]))
        if rule.tiles == "counter":
            ts = ta_binary_counter()
        elif rule.tiles == "square-n2":
            ts = ta_square_n2(n)
        elif rule.tiles == "comb":
            ts = ta_comb_square(n)
        else:
            ts = ta_square_2n(n)
        if rule.temperature is not None:
            ts.tau = rule.temperature
        window = (-n, 0, 0, 2**n - 1) if rule.tiles == "counter" else (-n, -n, 2 * n - 1, 2 * n - 1)
        index: dict[tuple[int, str], list[int]] = {}
        for t, sides in enumerate(ts.tiles):
            for d, a in enumerate(sides):
                if ts.g(a, a) > 0:
                    index.setdefault((d, a), []).append(t)
        return {"ts": ts, "n": n, "window": window, "index": index, "kind": rule.tiles}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("tiles placed", "possible additions", "free energy G")

    def _inside(self, c: dict[str, Any], s: tuple[int, int]) -> bool:
        x0, y0, x1, y1 = c["window"]
        return bool(x0 <= s[0] <= x1 and y0 <= s[1] <= y1)

    def _allowed(self, c: dict[str, Any], grid: dict[tuple[int, int], int], s: tuple[int, int]) -> list[int]:
        ts: TileSystem = c["ts"]
        cand: set[int] = set()
        for d, (dx, dy) in enumerate(DIRS):
            nb = grid.get((s[0] + dx, s[1] + dy))
            if nb is not None:
                cand.update(c["index"].get((d, ts.tiles[nb][(d + 2) % 4]), ()))
        out = []
        for t in sorted(cand):
            total = 0
            for d, (dx, dy) in enumerate(DIRS):
                nb = grid.get((s[0] + dx, s[1] + dy))
                if nb is not None:
                    total += ts.g(ts.tiles[t][d], ts.tiles[nb][(d + 2) % 4])
            if total >= ts.tau:
                out.append(t)
        return out

    def _refresh(self, state: SteppedState, site: tuple[int, int]) -> None:
        c, d = state.compiled.data, state.data
        grid, moves = d["grid"], d["moves"]
        moves.pop(site, None)
        for dx, dy in DIRS:
            s = (site[0] + dx, site[1] + dy)
            if s in grid or not self._inside(c, s):
                continue
            allowed = self._allowed(c, grid, s)
            if allowed:
                moves[s] = allowed
            else:
                moves.pop(s, None)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, d = state.compiled.data, state.data
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 523])))
        d.update(rng=rng, grid={(0, 0): c["ts"].seed}, moves={}, order=[((0, 0), c["ts"].seed)], G=0)
        self._refresh(state, (0, 0))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(len(d["grid"])), float(sum(len(v) for v in d["moves"].values())),
                float(d["G"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        state.time = float(state.step + 1)
        moves = d["moves"]
        if not moves:
            return "absorbed"
        pairs = [(s, t) for s, ts in sorted(moves.items()) for t in ts]
        site, tile = pairs[int(d["rng"].integers(len(pairs)))]
        ts: TileSystem = state.compiled.data["ts"]
        for k, (dx, dy) in enumerate(DIRS):
            nb = d["grid"].get((site[0] + dx, site[1] + dy))
            if nb is not None:
                d["G"] += ts.g(ts.tiles[tile][k], ts.tiles[nb][(k + 2) % 4])
        d["grid"][site] = tile
        d["order"].append((site, tile))
        self._refresh(state, site)
        return None if d["moves"] else "absorbed"

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        ts: TileSystem = c["ts"]
        grid = d["grid"]
        n = c["n"]
        out: dict[str, Any] = {"tiles_placed": len(grid), "tile_types": len(ts.tiles),
                               "tile_types_used": len(set(grid.values())), "temperature": ts.tau,
                               "free_energy": ta_free_energy(ts, grid), "terminal": not d["moves"]}
        if c["kind"] == "counter":
            rows = 2**n - 1
            values = [ta_counter_value(ts, grid, y, n) for y in range(1, rows + 1)]
            out["counter_rows_correct"] = sum(v == y for y, v in enumerate(values, start=1))
            out["counter_rows"] = rows
        else:
            out["is_square"] = ta_is_square(ts, grid, n)
            out["is_full_square"] = ta_is_square(ts, grid, n, full=True)
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """Each tile added, in order: its site and tile number (the seed first)."""
        order = state.data["order"]
        return {"x": np.array([s[0] for s, _ in order], np.int64), "y": np.array([s[1] for s, _ in order], np.int64),
                "tile": np.array([t for _, t in order], np.int64)}
