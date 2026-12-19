"""Engine E4, the auxin-driven polarized transport model of Jonsson,
Heisler, Shapiro, Meyerowitz and Mjolsness (Proc. Natl. Acad. Sci. USA
103 (2006) 1633-1638).

Executes :class:`~unde.spec.AuxinTransportRule` with no network: the
cells are laid out by the engine, as a ring of ``cells`` (the
one-dimensional system with periodic boundaries of Fig. 3) or, with
``grid`` set, as a ``cells`` by ``cells`` square sheet, also periodic.

Each cell holds an auxin concentration and moves auxin to its
neighbours by Eq. 1: passively at strength ``passive``, and actively at
strength ``active`` through the efflux carrier PIN1, of which each cell
holds a fixed total ``total_pin``.  PIN1 is taken to be at its
equilibrium polarization for the linear feedback, so the share of a
cell's PIN1 facing a neighbour is that neighbour's share of the auxin
around the cell, which is the feedback by which a cell rich in auxin
draws more from its neighbours.  Only the ratio of the passive strength
to the product of the other two matters, and the run reports it.

With ``no_active`` set the carrier is removed, leaving plain diffusion,
which settles to a flat distribution.  The detailed chemiosmotic
transport model of Eq. 3 and the Hill polarization feedback of Eq. 4,
whose parameters the source fits to a confocal template, are not built:
neither equation is printed in the paper itself.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_auxin import polarisation
from ..run.config import InitSpec, StopSpec
from ..spec import AuxinTransportRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("cells", "passive", "active", "total_pin", "level", "spread", "step")


class AuxinTransportEngine(SteppedEngine):
    """Engine E4 for polar auxin transport (see the module docstring)."""

    code = "E4"
    default_max_steps = 4000
    substrate_kinds = ("none",)
    time_label = "Time"

    def _values(self, params: dict[str, Any], rule: AuxinTransportRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, AuxinTransportRule)
        v = self._values(params, rule)
        if v["cells"] < 3 or v["cells"] != int(v["cells"]):
            raise ValueError(f"{spec.id}: a periodic row needs at least three whole cells")
        for name in ("active", "total_pin", "level", "step"):
            if v[name] <= 0:
                raise ValueError(f"{spec.id}: {name} must be positive")
        if v["passive"] < 0:
            raise ValueError(f"{spec.id}: the passive transport strength cannot be negative")
        if v["spread"] < 0:
            raise ValueError(f"{spec.id}: the starting spread cannot be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, AuxinTransportRule)
        v = self._values(params, rule)
        side = int(v["cells"])
        count = side * side if rule.grid else side
        neighbours = self._neighbours(side, rule.grid)
        active = 0.0 if rule.no_active else v["active"]
        strength = active * v["total_pin"]
        back = np.empty_like(neighbours)
        for slot in range(neighbours.shape[1]):
            other = neighbours[:, slot]
            back[:, slot] = np.argmax(neighbours[other] == np.arange(count)[:, None], axis=1)
        # the largest rate any cell can empty at, which bounds the step
        fastest = neighbours.shape[1] * (v["passive"] + strength)
        return {**v, "fastest": fastest, "side": side, "count": count, "neighbours": neighbours, "back": back,
                "active": active, "grid": rule.grid, "no_active": rule.no_active,
                "ratio": (v["passive"] / strength if strength > 0 else float("inf"))}

    @staticmethod
    def _neighbours(side: int, grid: bool) -> NDArray[np.int_]:
        """The neighbours of every cell, as a table of indices."""
        if not grid:
            index = np.arange(side)
            return np.stack([(index - 1) % side, (index + 1) % side], axis=1)
        rows, cols = np.divmod(np.arange(side * side), side)
        out = []
        for drow, dcol in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            out.append(((rows + drow) % side) * side + (cols + dcol) % side)
        return np.stack(out, axis=1)

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("highest auxin", "lowest auxin", "spread of auxin", "peaks")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        auxin = c["level"] + c["spread"] * (rng.random(c["count"]) - 0.5) * 2.0
        state.data.update(rng=rng, auxin=np.maximum(auxin, 0.0), clock=0.0)

    def _peaks(self, state: SteppedState) -> int:
        """Cells holding more auxin than every neighbour, and clearly
        above the mean, which is how Fig. 3 reads off a pattern."""
        c, auxin = state.compiled.data, state.data["auxin"]
        neighbours = c["neighbours"]
        higher = np.all(auxin[:, None] > auxin[neighbours], axis=1)
        return int(np.count_nonzero(higher & (auxin > 1.05 * float(np.mean(auxin)))))

    def _row(self, state: SteppedState) -> list[float]:
        auxin = state.data["auxin"]
        return [float(auxin.max()), float(auxin.min()), float(np.std(auxin)),
                float(self._peaks(state))]

    def _flow(self, c: dict[str, Any], auxin: NDArray[np.float64]) -> NDArray[np.float64]:
        """The right-hand side of Eq. 1."""
        neighbours = c["neighbours"]
        passive = c["passive"] * (auxin[neighbours].sum(axis=1)
                                  - neighbours.shape[1] * auxin)
        if c["no_active"]:
            return np.asarray(passive, dtype=np.float64)
        share = polarisation(auxin, neighbours, c["total_pin"])      # P_ik, cell i towards k
        # the PIN1 a neighbour k points back at i, read from k's own row
        back = share[neighbours, c["back"]]
        active = c["active"] * np.sum(auxin[neighbours] * back - auxin[:, None] * share, axis=1)
        return np.asarray(passive + active, dtype=np.float64)

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        auxin = d["auxin"]
        taken = 0.0
        while taken < c["step"] - 1e-12:
            flow = self._flow(c, auxin)
            biggest = float(np.max(np.abs(flow)))
            piece = min(c["step"] - taken,
                        0.05 * c["level"] / max(biggest, 1e-12),
                        0.2 / c["fastest"])
            auxin = np.maximum(auxin + piece * flow, 0.0)
            taken += piece
        d["auxin"] = auxin
        d["clock"] += c["step"]
        state.time = d["clock"]
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, auxin = state.compiled.data, state.data["auxin"]
        peaks = self._peaks(state)
        spacing = float(c["count"] / peaks) if peaks else float("nan")
        return {"ratio_of_strengths": float(c["ratio"]),
                "peaks": peaks,
                "spacing_of_peaks": spacing,
                "highest_auxin": float(auxin.max()),
                "lowest_auxin": float(auxin.min()),
                "spread_of_auxin": float(np.std(auxin)),
                "total_auxin": float(auxin.sum()),
                "patterned": bool(float(np.std(auxin)) > 0.01 * c["level"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, auxin = state.compiled.data, state.data["auxin"]
        share = polarisation(auxin, c["neighbours"], c["total_pin"])
        return {"auxin": np.asarray(auxin, dtype=np.float64),
                "pin_towards_the_first_neighbour": np.asarray(share[:, 0], dtype=np.float64)}
