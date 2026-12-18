"""Engine E2, the take-grant protection system (R. J. Lipton and L. Snyder,
'A linear time algorithm for deciding subject-object security', Yale
Research Report #72 (1976); J. ACM 24, 455-464 (1977)).

Executes :class:`~unde.spec.TakeGrantRule` on a static network.  Every link
{u, v} becomes one arc, u -> v or v -> u with equal chance, whose label holds
each right r (read), w (write), c (call) with probability rho (drawn again
when empty).  One step is one round of :func:`unde.analytic_take_grant.tg_round`:
every take and every grant applicable at the start of the round, at once;
with ``rules`` = ``all`` the given vertices also create one new vertex each
in round 1 and call, once, every vertex they hold c to (each call creates a
process vertex).  The run stops when a round changes nothing.  Rights among
the given vertices then match the theorem: p ends with right a over q
exactly when p and q are connected and some vertex holds, over q, a right
that enables a (r or c for r; w for w; c for c).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_take_grant import RIGHTS, tg_arc_count, tg_masks, tg_round
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, TakeGrantRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState


class TakeGrantEngine(SteppedEngine):
    """Engine E2 for the take-grant system (see the module docstring)."""

    code = "E2"
    default_max_steps = 100_000
    substrate_kinds = ("static",)
    time_label = "Round"
    needs_max_time = False
    init_modes = ("random",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TakeGrantRule)
        rho = float(params[rule.rights_param])
        if not 0 < rho <= 1:
            raise ValueError(f"{spec.id}: {rule.rights_param} must be in (0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, TakeGrantRule)
        n = graph.n_nodes
        if n > 400:
            raise ValueError(f"{spec.id}: the take-grant closure is run for networks of at most 400 nodes")
        ptr, idx = np.asarray(graph.indptr, np.int64), np.asarray(graph.indices, np.int64)
        links = sorted({(min(u, int(v)), max(u, int(v))) for u in range(n) for v in idx[ptr[u]:ptr[u + 1]]
                        if int(v) != u})
        return {"n": n, "links": links, "rho": float(params[rule.rights_param]), "rules": rule.rules}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("arcs", "vertices", "read rights", "write rights", "call rights")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, d = state.compiled.data, state.data
        n = c["n"]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 562])))
        arcs: dict[tuple[int, int], str] = {}
        for u, v in c["links"]:
            if rng.random() < 0.5:
                u, v = v, u
            lab = ""
            while not lab:
                lab = "".join(a for a in RIGHTS if rng.random() < c["rho"])
            arcs[(u, v)] = lab
        d.update(arcs=arcs, out=tg_masks(n, arcs), own=[], called=set(), start=None,
                 first_at=np.full((3, n, n), -1, np.int64))
        d["start"] = self._held(state)
        d["first_at"][d["start"]] = 0

    def _held(self, state: SteppedState) -> NDArray[np.bool_]:
        """held[k, p, q]: given vertex p holds right RIGHTS[k] over given vertex q."""
        n = state.compiled.data["n"]
        out = state.data["out"]
        held = np.zeros((3, n, n), np.bool_)
        full = (1 << n) - 1
        for p in range(n):
            for k in range(3):
                m = out[p][k] & full
                while m:
                    low = m & -m
                    held[k, p, low.bit_length() - 1] = True
                    m ^= low
        return held

    def _row(self, state: SteppedState) -> list[float]:
        out = state.data["out"]
        held = state.data.get("held")
        if held is None:
            held = state.data["start"]
        return [float(tg_arc_count(out)), float(len(out)), *(float(held[k].sum()) for k in range(3))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        state.time = float(state.step + 1)
        out = d["out"]
        everything = c["rules"] == "all"
        new = tg_round(out, c["n"], d["own"], d["called"], state.step == 0, create=everything, call=everything)
        changed = len(new) != len(out) or any(a != b for a, b in zip(new, out, strict=False))
        d["out"] = new
        held = self._held(state)
        d["first_at"][held & (d["first_at"] < 0)] = state.step + 1
        d["held"] = held
        return None if changed else "absorbed"

    @staticmethod
    def _predicted(n: int, arcs: dict[tuple[int, int], str]) -> NDArray[np.bool_]:
        """The theorem: pred[k, p, q] when p != q are connected and some arc
        into q carries a right that enables RIGHTS[k]."""
        parent = list(range(n))

        def find(u: int) -> int:
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        for u, v in arcs:
            parent[find(u)] = find(v)
        comp = np.array([find(u) for u in range(n)], np.int64)
        enabled = np.zeros((3, n), np.bool_)
        for (_, v), lab in arcs.items():
            enabled[0, v] |= "r" in lab or "c" in lab
            enabled[1, v] |= "w" in lab
            enabled[2, v] |= "c" in lab
        same = comp[:, None] == comp[None, :]
        np.fill_diagonal(same, False)
        out: NDArray[np.bool_] = same[None, :, :] & enabled[:, None, :]
        return out

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        n = c["n"]
        held = d.get("held", d["start"])
        out: dict[str, Any] = {"arcs": tg_arc_count(d["out"]), "vertices": len(d["out"]),
                               "created_vertices": len(d["own"]), "processes": len(d["called"])}
        pred = self._predicted(n, d["arcs"])
        for k, a in enumerate(RIGHTS):
            out[f"{a}_rights_start"] = int(d["start"][k].sum())
            out[f"{a}_rights"] = int(held[k].sum())
            out[f"{a}_rights_theorem"] = int(pred[k].sum())
        out["matches_theorem"] = bool((held == pred).all())
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        held = d.get("held", d["start"])
        return {"can_read": held[0].sum(axis=1).astype(np.int64),
                "can_write": held[1].sum(axis=1).astype(np.int64),
                "can_call": held[2].sum(axis=1).astype(np.int64),
                "readable_by": held[0].sum(axis=0).astype(np.int64)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        fa = state.data["first_at"]
        k, p, q = np.nonzero(fa > 0)
        return {"right": k.astype(np.int64), "holder": p.astype(np.int64), "over": q.astype(np.int64),
                "gained_at": fa[k, p, q].astype(np.int64)}
