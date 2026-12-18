"""Engine E2, grounded semantics of an abstract argumentation framework
(P. M. Dung, 'On the acceptability of arguments and its fundamental role in
nonmonotonic reasoning, logic programming and n-person games', Artificial
Intelligence 77, 321-357 (1995)).

Executes :class:`~unde.spec.ArgumentationRule`.  The network is the attack
relation: a stored link u -> v means that argument u attacks argument v
(an undirected link attacks both ways).  The network type drops self-loops,
so self-attacking arguments are marked by the initial values (1: attacks
itself).

``grounded``: S_0 = {} and S_{k+1} = F(S_k), where F(S) holds every argument
all of whose attackers are attacked by S.  F is monotone (Lemma 19), the
sets grow, and the run stops at the least fixed point, the grounded
extension.  Each argument ends labelled in (in the extension), out
(attacked by it) or undecided.

``pollock``: AR_0 holds every argument and AR_{k+1} the arguments that no
member of AR_k attacks; F = PL o PL (Lemma 45), so the even levels shrink
and the odd ones grow towards the grounded extension (Lemma 46).  The run
stops when two successive levels repeat.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ArgumentationRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

OUT, UNDEC, IN = -1, 0, 1


class ArgumentationEngine(SteppedEngine):
    """Engine E2 for Dung argumentation frameworks (see the module docstring)."""

    code = "E2"
    default_max_steps = 1_000_000
    substrate_kinds = ("static",)
    time_label = "Iteration"
    allow_directed = True
    needs_max_time = False
    init_modes = ("random", "values")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ArgumentationRule)

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ArgumentationRule)
        n = graph.n_nodes
        ptr, idx = np.asarray(graph.indptr, np.int64), np.asarray(graph.indices, np.int64)
        src = np.repeat(np.arange(n, dtype=np.int64), np.diff(ptr))
        keep = src != idx
        return {"n": n, "src": src[keep], "dst": idx[keep], "semantics": rule.semantics}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        if compiled.data["semantics"] == "pollock":
            return ("arguments in the level", "arguments attacked by the level")
        return ("accepted arguments (in)", "defeated arguments (out)")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, d = state.compiled.data, state.data
        n = c["n"]
        src, dst = c["src"], c["dst"]
        if init.mode == "values":
            if init.values is None or len(init.values) != n:
                raise ValueError("PM-563: give one initial value per argument (1: attacks itself)")
            selfish = np.flatnonzero(np.asarray(init.values, np.float64) > 0.5)
            src = np.concatenate([src, selfish])
            dst = np.concatenate([dst, selfish])
        start = np.ones(n, np.bool_) if c["semantics"] == "pollock" else np.zeros(n, np.bool_)
        d.update(src=src, dst=dst, s=start, history=[start.copy()],
                 first_in=np.full(n, -1, np.int64))
        if c["semantics"] == "grounded":
            d["first_in"][start] = 0

    def _attacked(self, d: dict[str, Any], s: NDArray[np.bool_]) -> NDArray[np.bool_]:
        hit = np.zeros(len(s), np.bool_)
        hit[d["dst"][s[d["src"]]]] = True
        return hit

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["s"].sum()), float(self._attacked(d, d["s"]).sum())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        s = d["s"]
        src, dst = d["src"], d["dst"]
        if c["semantics"] == "grounded":
            defeated = self._attacked(d, s)
            undefended = ~defeated[src]
            bad = np.bincount(dst[undefended], minlength=c["n"])
            new = bad == 0
        else:
            new = ~self._attacked(d, s)
        state.time = float(state.step + 1)
        d["s"] = new
        d["history"].append(new.copy())
        if c["semantics"] == "grounded":
            d["first_in"][new & (d["first_in"] < 0)] = state.step + 1
            return "absorbed" if np.array_equal(new, s) else None
        h = d["history"]
        # AR_k = AR_{k-2} fixes both parities from here on (AR_{k+1} = PL(AR_k) = AR_{k-1})
        return "absorbed" if len(h) >= 3 and np.array_equal(h[-1], h[-3]) else None

    def _labels(self, state: SteppedState) -> NDArray[np.int64]:
        d = state.data
        h = d["history"]
        if state.compiled.data["semantics"] == "pollock":
            # the odd levels grow to the grounded extension (Lemma 46)
            ge = (h[-1] if (len(h) - 1) % 2 == 1 else h[-2]) if len(h) > 1 else np.zeros_like(h[0])
        else:
            ge = d["s"]
        lab = np.full(len(ge), UNDEC, np.int64)
        lab[self._attacked(d, ge)] = OUT
        lab[ge] = IN
        return lab

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        lab = self._labels(state)
        return {"iterations": int(state.step), "in": int((lab == IN).sum()), "out": int((lab == OUT).sum()),
                "undecided": int((lab == UNDEC).sum())}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        h = state.data["history"]
        return {"level_size": np.asarray([int(x.sum()) for x in h], np.int64)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"label": self._labels(state), "first_in": d["first_in"].copy(),
                "in_last": d["s"].astype(np.int64)}
