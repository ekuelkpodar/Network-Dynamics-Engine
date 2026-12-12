"""Engine E10: structural processes.

Executes :class:`~unde.spec.StructuralRule` specs: random removal of nodes or
edges followed by a connectivity computation (percolation), iterated pruning
(k-core), greedy leaf removal (core percolation), the alternating cluster
refinement of two interdependent layers, or a comparison of path lengths
before and after the removal (limited path percolation).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, StructuralRule
from . import structural as sk
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

_STATES = {
    "site-percolation": ("vacant", "occupied", "giant component"),
    "bond-percolation": ("vacant", "outside giant", "giant component"),
    "k-core": ("removed", "pruned", "remaining"),
    "mutual-percolation": ("removed", "small cluster", "largest cluster"),
    "leaf-removal": ("leaf or isolated", "neighbour of a leaf", "core"),
    "limited-path": ("outside largest cluster", "path too long", "within the length limit"),
}


def _mark_giant(codes: NDArray[np.int8], label: NDArray[np.int64], sizes: NDArray[np.int64]) -> int:
    """Set code 2 on the largest component (the lowest-numbered one on ties), code 1
    on other labelled nodes.  Returns the size of the largest component."""
    codes[label >= 0] = 1
    if not sizes.size:
        return 0
    big = int(np.argmax(sizes))
    codes[label == big] = 2
    return int(sizes[big])


class StructuralEngine(SteppedEngine):
    """Engine E10."""

    code = "E10"
    default_max_steps = 1_000_000
    time_label = "Stage"
    threaded = True
    substrate_kinds = ("static", "multilayer")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, StructuralRule)
        if rule.process == "k-core":
            assert rule.k is not None
            if float(params[rule.k]) != int(params[rule.k]):
                raise ValueError(f"{spec.id}: k must be a whole number")
        if rule.process == "limited-path":
            assert rule.origins is not None
            if float(params[rule.origins]) != int(params[rule.origins]):
                raise ValueError(f"{spec.id}: the number of origins must be a whole number")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        q = 1.0 if rule.occupation is None else float(params[rule.occupation])
        data: dict[str, Any] = {"q": q, "process": rule.process}
        if rule.process == "mutual-percolation":
            if graph.kind != "multilayer" or len(graph.layers) != 2:
                raise ValueError(f"{spec.id} needs a multilayer graph with exactly two layers")
            data["layers"] = [(g.indptr, g.indices) for g in graph.layers]
        else:
            if graph.kind != "static":
                raise ValueError(f"{spec.id} is verified on static graphs only")
            data["csr"] = (graph.indptr, graph.indices)
        if rule.process in ("bond-percolation", "limited-path"):
            indptr, indices = data["csr"]
            data["rev"] = sk.reverse_edge_index(indptr, indices)
            rows = np.repeat(np.arange(graph.n_nodes), np.diff(indptr))
            data["upper"] = np.flatnonzero(rows < indices)
        if rule.process == "k-core":
            assert rule.k is not None
            data["k"] = int(params[rule.k])
        if rule.process == "limited-path":
            data.update(stretch=float(params[rule.stretch]), origins=int(params[rule.origins]))
        return data

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return _STATES[rule.process]

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return self.states(compiled)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.graph.n_nodes
        process = state.compiled.data["process"]
        state.codes = np.full(n, 2 if process in ("k-core", "leaf-removal") else 1, np.int8)
        state.data.update(rng=generator(state.seed), alive=np.ones(n, np.bool_), giant=0,
                          n_kept=n, stages=0)
        if process == "leaf-removal":
            state.data["degree"] = np.diff(state.compiled.data["csr"][0]).astype(np.int64)
        if process in ("site-percolation", "bond-percolation", "mutual-percolation", "limited-path"):
            # the intact network, for display: mark its largest component
            if process == "mutual-percolation":
                indptr, indices = state.compiled.data["layers"][0]
            else:
                indptr, indices = state.compiled.data["csr"]
            label, sizes = sk.components(indptr, indices, state.data["alive"], np.zeros(n, np.int64))
            _mark_giant(state.codes, label, sizes)
            if process == "limited-path":
                # nothing is removed yet, so every path in the largest cluster has its original length
                state.codes[state.codes == 1] = 0

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        return [float(c) for c in np.bincount(state.codes, minlength=3)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled, state.data
        process, q = c.data["process"], c.data["q"]
        n = c.graph.n_nodes
        codes = state.codes
        assert codes is not None
        state.time = float(state.step + 1)
        zeros = np.zeros(n, np.int64)
        if process == "site-percolation":
            alive = d["rng"].random(n) < q
            label, sizes = sk.components(c.data["csr"][0], c.data["csr"][1], alive, zeros)
            codes[:] = 0
            d.update(alive=alive, n_kept=int(alive.sum()), giant=_mark_giant(codes, label, sizes),
                     n_components=int(sizes.size))
            return "absorbed"
        if process in ("bond-percolation", "limited-path"):
            indptr, indices = c.data["csr"]
            upper, rev = c.data["upper"], c.data["rev"]
            keep = np.zeros(indices.size, np.bool_)
            kept = d["rng"].random(upper.size) < q
            keep[upper] = kept
            keep[rev[upper]] = kept
            label, sizes = sk.bond_components(indptr, indices, keep)
            d.update(n_kept=int(kept.sum()), giant=_mark_giant(codes, label, sizes),
                     n_components=int(sizes.size), keep=keep)
            if process == "limited-path":
                # origins: nodes of the largest cluster, drawn without repetition
                members = np.flatnonzero(codes == 2)
                m = min(c.data["origins"], int(members.size))
                origins = d["rng"].choice(members, size=m, replace=False).astype(np.int64)
                within = np.zeros(n, np.bool_)
                counts = sk.limited_path_counts(indptr, indices.astype(np.int64), keep, origins,
                                                c.data["stretch"], within)
                codes[:] = 0
                codes[members] = 1
                codes[within] = 2
                d.update(limited=float(counts.mean()), n_origins=m, first_origin=int(origins[0]))
            return "absorbed"
        if process == "k-core":
            alive = d["alive"]
            if state.step == 0:
                alive &= d["rng"].random(n) < q
                codes[~alive] = 0
                d["n_kept"] = int(alive.sum())
                return None
            before = alive.copy()
            removed = sk.k_core_round(c.data["csr"][0], c.data["csr"][1], alive, c.data["k"])
            codes[before & ~alive] = 1
            if removed == 0:
                d["giant"] = int(alive.sum())
                return "absorbed"
            d["stages"] += 1
            return None
        if process == "leaf-removal":
            indptr, indices = c.data["csr"]
            if sk.leaf_removal_round(indptr, indices, d["alive"], d["degree"], codes):
                d["stages"] += 1
                return None
            # no leaves are left: drop the nodes without neighbours, count what remains
            alive = d["alive"]
            lonely = alive & (d["degree"] == 0)
            alive[lonely] = False
            codes[lonely] = 0
            d.update(giant=int(alive.sum()), core_edges=int(d["degree"][alive].sum()) // 2)
            return "absorbed"
        # mutual percolation
        alive = d["alive"]
        if state.step == 0:
            alive &= d["rng"].random(n) < q
            codes[:] = 0
            codes[alive] = 1
            d.update(n_kept=int(alive.sum()), group=zeros, n_groups=1 if alive.any() else 0)
            if not alive.any():
                return "absorbed"
        # the first stage removes nodes and looks at layer A, the second looks at layer B, ...
        layer = state.step % 2
        lp, li = c.data["layers"][layer]
        label, sizes = sk.components(lp, li, alive, d["group"])
        codes[alive] = 1
        d["giant"] = _mark_giant(codes, label, sizes)
        # the new clusters refine the old ones, so an equal count means nothing split;
        # the first stage has nothing to compare with and the second must still look at layer B
        settled = state.step >= 1 and int(sizes.size) == d["n_groups"]
        d.update(group=label, n_groups=int(sizes.size))
        if settled:
            return "absorbed"
        d["stages"] += 1
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled, state.data
        n = c.graph.n_nodes
        process = c.data["process"]
        out: dict[str, Any] = {"n_nodes": n}
        if process == "leaf-removal":
            assert state.codes is not None
            core = int(np.count_nonzero(state.codes == 2))
            edges = int(d.get("core_edges", 0))
            out.update(core_size=core, core_fraction=core / n, core_edges=edges,
                       core_edges_per_node=edges / n, n_rounds=d["stages"])
        elif process == "k-core":
            assert state.codes is not None
            core = int(np.count_nonzero(state.codes == 2))
            out.update(core_size=core, core_fraction=core / n, n_occupied=d["n_kept"],
                       n_rounds=d["stages"])
        else:
            out.update(giant_size=d["giant"], giant_fraction=d["giant"] / n)
            if process in ("bond-percolation", "limited-path"):
                out["n_bonds"] = d["n_kept"]
                if process == "limited-path":
                    limited = float(d.get("limited", n))
                    out.update(limited_size=limited, limited_fraction=limited / n,
                               n_origins=int(d.get("n_origins", 0)))
            else:
                out["n_occupied"] = d["n_kept"]
            if process == "mutual-percolation":
                out["n_stages"] = d["stages"]
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy()}
