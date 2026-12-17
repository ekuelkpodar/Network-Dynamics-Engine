"""Engine E1, operator spreading in random unitary circuits (Nahum, Vijay,
Haah 2018): the classical Markov process for the Haar-averaged operator.

Executes :class:`~unde.spec.OperatorSpreadingRule`; there is no given
network.  Sites of an open chain (1D) or square (2D) of side L hold
n = 1 (non-identity) or 0.  At each time step (layer) two-site gates act on
a set of disjoint bonds: in 1D alternately the bonds (o + 2k - 1, o + 2k)
and (o + 2k, o + 2k + 1), o being the origin; in 2D four columnar dimer
coverings in turn, so that the origin meets its neighbours at (0, 1),
(-1, 0), (0, -1) and (1, 0).  A gate on a pair that is empty leaves it
empty; otherwise the pair becomes (1, 0) or (0, 1) with probability
p = 1 / (q^2 + 1) each, and (1, 1) with probability 1 - 2p.  The run starts
with only the origin occupied and stops ('size-limit') when an occupied
site reaches the edge.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, OperatorSpreadingRule
from .base import Compiled
from .rng import seed_state, uniform
from .stepped import SteppedEngine, SteppedState


@njit(cache=True)
def _gate(n, a, b, p, rng):  # type: ignore[no-untyped-def]
    if n[a] == 0 and n[b] == 0:
        return
    u = uniform(rng)
    if u < p:
        n[a] = 1
        n[b] = 0
    elif u < 2.0 * p:
        n[a] = 0
        n[b] = 1
    else:
        n[a] = 1
        n[b] = 1


@njit(cache=True)
def layer_1d(n, o, layer, lo, hi, p, rng):  # type: ignore[no-untyped-def]
    """Apply layer number ``layer`` (from 0) to the occupied range [lo, hi];
    returns the new range."""
    size = n.shape[0]
    shift = 1 if layer % 2 == 0 else 0  # first layer pairs the origin with o - 1
    start = lo - 1
    # first bond (a, a + 1) with a - o + shift even, a >= start
    a = start + ((o - shift - start) % 2)
    while a <= hi:
        if a >= 0 and a + 1 < size:
            _gate(n, a, a + 1, p, rng)
        a += 2
    new_lo = size
    new_hi = -1
    for i in range(max(lo - 1, 0), min(hi + 2, size)):
        if n[i]:
            if i < new_lo:
                new_lo = i
            new_hi = i
    return new_lo, new_hi


@njit(cache=True)
def layer_2d(n, o, layer, box, p, rng):  # type: ignore[no-untyped-def]
    """One columnar dimer layer on the L x L array n (index x * L + y) over the
    occupied box [x0, x1] x [y0, y1]; updates box in place."""
    side = int(np.sqrt(n.shape[0]))
    kind = layer % 4
    x0 = max(box[0] - 1, 0)
    x1 = min(box[1] + 1, side - 1)
    y0 = max(box[2] - 1, 0)
    y1 = min(box[3] + 1, side - 1)
    if kind == 0 or kind == 2:  # vertical dimers (y, y + 1)
        par = 0 if kind == 0 else 1
        for x in range(x0, x1 + 1):
            y = y0 - 1 + ((o + par - (y0 - 1)) % 2)
            while y <= y1:
                if y >= 0 and y + 1 < side:
                    _gate(n, x * side + y, x * side + y + 1, p, rng)
                y += 2
    else:  # horizontal dimers (x, x + 1)
        par = 1 if kind == 1 else 0
        for y in range(y0, y1 + 1):
            x = x0 - 1 + ((o + par - (x0 - 1)) % 2)
            while x <= x1:
                if x >= 0 and x + 1 < side:
                    _gate(n, x * side + y, (x + 1) * side + y, p, rng)
                x += 2
    nx0, nx1, ny0, ny1 = side, -1, side, -1
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            if n[x * side + y]:
                nx0 = min(nx0, x)
                nx1 = max(nx1, x)
                ny0 = min(ny0, y)
                ny1 = max(ny1, y)
    box[0], box[1], box[2], box[3] = nx0, nx1, ny0, ny1


class OperatorSpreadingEngine(SteppedEngine):
    """Engine E1 for operator spreading (see the module docstring)."""

    code = "E1"
    default_max_steps = 10_000
    time_label = "Layer"
    substrate_kinds = ("none",)
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, OperatorSpreadingRule)
        q, side = float(params[rule.dimension_param]), float(params[rule.size_param])
        if q != int(q) or q < 2:
            raise ValueError(f"{spec.id}: {rule.dimension_param} must be a whole number, at least 2")
        if side != int(side) or side < 3:
            raise ValueError(f"{spec.id}: {rule.size_param} must be a whole number, at least 3")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, OperatorSpreadingRule)
        q = int(float(params[rule.dimension_param]))
        side = int(float(params[rule.size_param]))
        return {"p": 1.0 / (q * q + 1), "side": side, "dims": rule.dims, "o": side // 2}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("occupied sites", "right front", "left front")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        side, o = c["side"], c["o"]
        n = np.zeros(side ** c["dims"], np.int8)
        n[o * side + o if c["dims"] == 2 else o] = 1
        state.data.update(rng=seed_state(np.uint64(state.seed)), n=n,
                          box=np.array([o, o, o, o], np.int64), layer=0)

    def _fronts(self, state: SteppedState) -> tuple[int, int]:
        """Right and left fronts relative to the origin: along x on the row
        y = 0 in 2D."""
        c, d = state.compiled.data, state.data
        if c["dims"] == 1:
            return int(d["box"][1] - c["o"]), int(c["o"] - d["box"][0])
        side, o = c["side"], c["o"]
        row = np.flatnonzero(d["n"].reshape(side, side)[:, o])
        if row.size == 0:
            return 0, 0
        return int(row.max() - o), int(o - row.min())

    def _diagonal(self, state: SteppedState) -> int:
        """Farthest occupied site from the origin along the diagonal x = y (2D)."""
        c, d = state.compiled.data, state.data
        side, o = c["side"], c["o"]
        k = np.arange(side - o)
        hit = np.flatnonzero(d["n"][(o + k) * side + o + k])
        return int(hit.max()) if hit.size else -1

    def _row(self, state: SteppedState) -> list[float]:
        r, left = self._fronts(state)
        return [float(state.data["n"].sum()), float(r), float(left)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        box = d["box"]
        if c["dims"] == 1:
            box[0], box[1] = layer_1d(d["n"], c["o"], d["layer"], box[0], box[1], c["p"], d["rng"])
        else:
            layer_2d(d["n"], c["o"], d["layer"], box, c["p"], d["rng"])
        d["layer"] += 1
        state.time = float(d["layer"])
        last = c["side"] - 1
        if box[0] <= 0 or box[1] >= last or (c["dims"] == 2 and (box[2] <= 0 or box[3] >= last)):
            return "size-limit"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        r, left = self._fronts(state)
        out = {"layers": int(state.data["layer"]), "occupied": int(state.data["n"].sum()),
               "right_front": r, "left_front": left}
        if state.compiled.data["dims"] == 2:
            out["diagonal_front"] = self._diagonal(state)
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"occupied": state.data["n"].astype(np.int64)}
