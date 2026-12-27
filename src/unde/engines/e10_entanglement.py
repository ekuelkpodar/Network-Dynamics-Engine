"""Engine E10, entanglement percolation (Acin, Cirac and Lewenstein,
Nature Physics 3 (2007) 256, preprint quant-ph/0612167).

Executes :class:`~unde.spec.EntanglementPercolationRule`.  The honeycomb
lattice is laid out as a brick wall on an L x L grid: node (i, j) links to
(i, j + 1), and to (i + 1, j) when i + j is even.  Nodes with i + j even
form sublattice A, the others sublattice B.  Every bond carries two
copies of a two-qubit pure state of largest Schmidt coefficient lambda_1.

Classical entanglement percolation (CEP) converts each bond to a singlet
on its own, with chance 2 (1 - lambda_1^2), and asks for a path of
singlets.  The swapping strategy of the source's Fig. 3 lets every A node
use one copy from each pair of its bonds in the optimal one-repeater
measurement, which joins its B neighbours pairwise by a singlet with
chance 2 (1 - lambda_1); the B nodes then form a triangular lattice on
which CEP is played.  For both strategies the engine records whether a
singlet path crosses the lattice from the left column to the right one,
and whether two nodes in the middle row near the two sides are joined.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..analytic_entanglement import singlet_conversion_probability
from ..run.config import InitSpec, StopSpec
from ..spec import EntanglementPercolationRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("side", "min_schmidt", "max_schmidt", "steps", "trials")


@njit(cache=True)
def _find(parent, v):  # type: ignore[no-untyped-def]
    while parent[v] != v:
        parent[v] = parent[parent[v]]
        v = parent[v]
    return v


@njit(cache=True)
def _union(parent, a, b):  # type: ignore[no-untyped-def]
    ra, rb = _find(parent, a), _find(parent, b)
    if ra != rb:
        parent[ra] = rb


def honeycomb_bonds(side: int) -> NDArray[np.int64]:
    """The honeycomb's bonds as node pairs (node = i L + j)."""
    i, j = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    v = i * side + j
    horiz = np.stack([v[:, :-1].ravel(), v[:, 1:].ravel()], axis=1)
    down = ((i + j) % 2 == 0)[:-1]
    vert = np.stack([v[:-1][down], v[1:][down]], axis=1)
    return np.concatenate([horiz, vert]).astype(np.int64)


def swapped_bonds(side: int) -> NDArray[np.int64]:
    """The triangular lattice the swapping strategy leaves on sublattice B: every A
    node joins each pair of its B neighbours (left, right, below)."""
    out = []
    for i in range(side):
        for j in range(side):
            if (i + j) % 2:
                continue
            nb = [i * side + j + d for d, ok in ((-1, j > 0), (1, j < side - 1)) if ok]
            if i + 1 < side:
                nb.append((i + 1) * side + j)
            out += [(nb[a], nb[b]) for a in range(len(nb)) for b in range(a + 1, len(nb))]
    return np.array(out, np.int64).reshape(-1, 2)


@njit(cache=True)
def _play(n, bonds, keep, left, right, a, b):  # type: ignore[no-untyped-def]
    """Union the kept bonds; return (crossing from left to right, a joined to b)."""
    parent = np.arange(n)
    for e in range(bonds.shape[0]):
        if keep[e]:
            _union(parent, bonds[e, 0], bonds[e, 1])
    roots = np.zeros(n, np.bool_)
    for v in left:
        roots[_find(parent, v)] = True
    cross = False
    for v in right:
        if roots[_find(parent, v)]:
            cross = True
            break
    return cross, _find(parent, a) == _find(parent, b)


class EntanglementPercolationEngine(SteppedEngine):
    """Engine E10 for entanglement percolation (see the module docstring)."""

    code = "E10"
    default_max_steps = 100_000
    time_label = "Largest Schmidt coefficient"
    substrate_kinds = ("none",)
    threaded = True

    def _values(self, params: dict[str, Any], rule: EntanglementPercolationRule
                ) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, EntanglementPercolationRule)
        v = self._values(params, rule)
        for name in ("side", "steps", "trials"):
            if v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number")
        if int(v["side"]) % 2:
            raise ValueError(f"{spec.id}: the side must be even")
        if v["max_schmidt"] < v["min_schmidt"]:
            raise ValueError(f"{spec.id}: the largest lambda_1 is below the smallest")
        if v["min_schmidt"] < 0.5 or v["max_schmidt"] > 1.0:
            raise ValueError(f"{spec.id}: lambda_1 of a qubit pair lies in [1/2, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return self._values(params, rule)

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("crossing (classical)", "crossing (swapping)", "pair joined (classical)",
                "pair joined (swapping)", "singlet chance (classical)",
                "singlet chance (swapping)")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        side = int(c["side"])
        mid = side // 2 - (side // 2) % 2
        cols = np.arange(side) * side
        b_nodes = (np.add.outer(np.arange(side), np.arange(side)) % 2 == 1).ravel()
        state.data.update(
            rng=generator(state.seed), side=side, hc=honeycomb_bonds(side),
            tri=swapped_bonds(side), left=cols, right=cols + side - 1,
            left_b=cols[b_nodes[cols]], right_b=(cols + side - 1)[b_nodes[cols + side - 1]],
            a=mid * side + 1, b=mid * side + side - 1, row=[0.0] * 6, lam=c["min_schmidt"])

    def _row(self, state: SteppedState) -> list[float]:
        return list(state.data["row"])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        steps = int(c["steps"])
        lam = c["min_schmidt"] + (c["max_schmidt"] - c["min_schmidt"]) * (
            state.step / max(steps - 1, 1))
        p_c = singlet_conversion_probability(lam, copies=2)
        p_s = singlet_conversion_probability(lam)
        n, rng = d["side"] ** 2, d["rng"]
        tally = np.zeros(4)
        for _ in range(int(c["trials"])):
            cross, pair = _play(n, d["hc"], rng.random(len(d["hc"])) < p_c, d["left"],
                                d["right"], d["a"], d["b"])
            tally[0] += cross
            tally[2] += pair
            cross, pair = _play(n, d["tri"], rng.random(len(d["tri"])) < p_s, d["left_b"],
                                d["right_b"], d["a"], d["b"])
            tally[1] += cross
            tally[3] += pair
        tally /= max(int(c["trials"]), 1)
        d.update(lam=lam, row=[*tally.tolist(), p_c, p_s])
        state.time = lam
        return "absorbed" if state.step + 1 >= steps else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        from ..analytic_entanglement import (
            honeycomb_bond_threshold,
            swapping_window,
            triangular_bond_threshold,
        )

        d = state.data
        lo, hi = swapping_window()
        return {"side": d["side"], "honeycomb_bonds": len(d["hc"]),
                "triangular_bonds": len(d["tri"]), "lambda_1": d["lam"],
                "honeycomb_threshold": honeycomb_bond_threshold(),
                "triangular_threshold": triangular_bond_threshold(),
                "classical_fails_above": lo, "swapping_works_below": hi,
                "crossing_classical": d["row"][0], "crossing_swapping": d["row"][1]}
