"""Engine E1, resilient asymptotic consensus with the W-MSR algorithm
(LeBlanc, Zhang, Koutsoukos, Sundaram, IEEE J. Sel. Areas Commun. 31, 766
(2013)).

Executes :class:`~unde.spec.ResilientConsensusRule` on a static network,
directed or not; node i hears node j when there is an edge j -> i (an
undirected link counts both ways).  Synchronous steps.  Each normal node
sorts its in-neighbours' values; if fewer than F are strictly larger than
its own it discards all larger ones, otherwise exactly the F largest; the
same for smaller values (Section III-A).  It then takes the plain average
of its own value and the kept ones (the weights of the source's Section
VI).  With ``update='lcp'`` nothing is discarded.

Adversaries are malicious (they send the same value to every neighbour):
``ramp`` raises its value by ``drift`` every step, ``constant`` keeps its
initial value.  They are the ``adversaries`` nodes of highest degree
(``top-degree``, as the source's Section VI compromises the highest-degree
node) or random ones, unless an initial condition names them.  Initial
values are uniform on [0, 1] unless given.

With ``drop`` > 0 the network varies in time as in Section VI: in steps
not divisible by 10 each directed edge is missing with probability
``drop``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, ResilientConsensusRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState


def wmsr_value(own: float, values: NDArray[np.float64], f: int) -> float:
    """One W-MSR update of a node with value ``own`` hearing ``values``."""
    vals = np.sort(values)
    above = vals[vals > own]
    below = vals[vals < own]
    equal = vals[vals == own]
    keep_above = above[:above.size - f] if above.size >= f else above[:0]
    keep_below = below[f:] if below.size >= f else below[:0]
    kept = np.concatenate([keep_below, equal, keep_above, [own]])
    return float(kept.mean())


class ResilientConsensusEngine(SteppedEngine):
    """Engine E1 for W-MSR resilient consensus (see the module docstring)."""

    code = "E1"
    default_max_steps = 500
    substrate_kinds = ("static",)
    time_label = "Step"
    needs_max_time = False
    allow_directed = True
    init_modes = ("random", "nodes", "values")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ResilientConsensusRule)
        for name in (rule.trim_param, rule.adversaries_param):
            x = float(params[name])
            if x != int(x) or x < 0:
                raise ValueError(f"{spec.id}: {name} must be a whole number, at least 0")
        if not 0.0 <= float(params[rule.drop_param]) < 1.0:
            raise ValueError(f"{spec.id}: {rule.drop_param} must be in [0, 1)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ResilientConsensusRule)
        n = graph.n_nodes
        ptr, idx = np.asarray(graph.indptr, np.int64), np.asarray(graph.indices, np.int64)
        inn: list[list[int]] = [[] for _ in range(n)]
        for v in range(n):
            for u in idx[ptr[v]:ptr[v + 1]]:
                if int(u) != v:
                    inn[int(u)].append(v)
        k = int(float(params[rule.adversaries_param]))
        if k >= n:
            raise ValueError(f"{spec.id}: as many adversaries as nodes")
        return {"inn": [np.asarray(sorted(set(x)), np.int64) for x in inn], "n": n,
                "F": int(float(params[rule.trim_param])), "k": k, "drift": float(params[rule.drift_param]),
                "drop": float(params[rule.drop_param]), "wmsr": rule.update == "wmsr",
                "ramp": rule.attack == "ramp", "top": rule.placement == "top-degree",
                "degree": np.diff(ptr)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("normal max", "normal min", "adversary mean")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = c["n"]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 493])))
        x = rng.random(n)
        if init.mode == "values":
            if init.values is None or len(init.values) != n:
                raise ValueError("PM-493: give one initial value per node")
            x = np.asarray(init.values, float)
        if init.mode == "nodes":
            bad = np.asarray(sorted(set(init.nodes)), np.int64)
        elif c["top"]:
            bad = np.argsort(-c["degree"], kind="stable")[:c["k"]]
        else:
            bad = rng.choice(n, c["k"], replace=False)
        adversary = np.zeros(n, np.bool_)
        adversary[bad] = True
        normal = ~adversary
        state.data.update(rng=rng, x=x, adversary=adversary, hull=(float(x[normal].min()), float(x[normal].max())),
                          left_hull=0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        x, bad = d["x"], d["adversary"]
        return [float(x[~bad].max()), float(x[~bad].min()), float(x[bad].mean()) if bad.any() else float("nan")]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        x, bad = d["x"], d["adversary"]
        varying = c["drop"] > 0 and state.step % 10 != 0
        new = x.copy()
        for i in np.flatnonzero(~bad):
            nb = c["inn"][i]
            if varying:
                nb = nb[d["rng"].random(nb.size) >= c["drop"]]
            vals = x[nb]
            new[i] = wmsr_value(float(x[i]), vals, c["F"]) if c["wmsr"] else float(np.append(vals, x[i]).mean())
        if c["ramp"]:
            new[bad] = x[bad] + c["drift"]
        d["x"] = new
        lo, hi = d["hull"]
        if (new[~bad] < lo - 1e-12).any() or (new[~bad] > hi + 1e-12).any():
            d["left_hull"] += 1
        state.time = float(state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        x, bad = d["x"], d["adversary"]
        lo, hi = d["hull"]
        return {"normal_spread": float(x[~bad].max() - x[~bad].min()), "normal_max": float(x[~bad].max()),
                "normal_min": float(x[~bad].min()), "initial_min": lo, "initial_max": hi,
                "steps_outside_initial_range": int(d["left_hull"]), "adversaries": int(bad.sum())}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"value": d["x"].copy(), "adversary": d["adversary"].astype(np.int64)}
