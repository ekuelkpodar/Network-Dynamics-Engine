"""Engine E2, Furfine's sequential default simulation (C. H. Furfine,
'Interbank exposures: quantifying the risk of contagion', BIS Working Paper
No. 70 (1999); J. Money Credit Bank. 35, 111-128 (2003)).

Executes :class:`~unde.spec.SequentialDefaultRule` on a static network.
Each link is one interbank loan X[i, j] (i lent to j): on a directed network
the link i -> j, on an undirected one a direction drawn at random; the
amount is the link weight on a weighted network, otherwise drawn from an
exponential law of mean 1.  Bank i holds capital C_i = kappa * sum_j X[i, j].
The scenario's banks fail at time 0 (or the initial values name them).  One
step is one round: every surviving bank whose loss theta * sum of X[i, j]
over the failed banks j is greater than its capital fails.  The run stops
after a round with no new failure.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_furfine import furfine_significance
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SequentialDefaultRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

_RANKS = {"most-significant": [0], "second": [1], "tenth": [9], "top-two": [0, 1]}


class SequentialDefaultEngine(SteppedEngine):
    """Engine E2 for Furfine's sequential defaults (see the module docstring)."""

    code = "E2"
    default_max_steps = 1_000_000
    substrate_kinds = ("static",)
    time_label = "Round"
    allow_directed = True
    needs_max_time = False
    init_modes = ("random", "values")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SequentialDefaultRule)
        theta = float(params[rule.loss_param])
        if not 0 <= theta <= 1:
            raise ValueError(f"{spec.id}: {rule.loss_param} must be in [0, 1]")
        if float(params[rule.capital_param]) < 0:
            raise ValueError(f"{spec.id}: {rule.capital_param} must not be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SequentialDefaultRule)
        n = graph.n_nodes
        need = max(_RANKS[rule.scenario]) + 1
        if n < need:
            raise ValueError(f"{spec.id}: the scenario '{rule.scenario}' needs at least {need} banks")
        ptr, idx = np.asarray(graph.indptr, np.int64), np.asarray(graph.indices, np.int64)
        src = np.repeat(np.arange(n, dtype=np.int64), np.diff(ptr))
        w = None if graph.weights is None else np.asarray(graph.weights, np.float64)
        keep = src != idx
        if not graph.directed:
            keep &= src < idx  # each undirected link once
        return {"n": n, "src": src[keep], "dst": idx[keep], "w": None if w is None else w[keep],
                "directed": bool(graph.directed), "theta": float(params[rule.loss_param]),
                "kappa": float(params[rule.capital_param]), "scenario": rule.scenario}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("failed banks", "new failures", "capital of failed banks (share)")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, d = state.compiled.data, state.data
        n = c["n"]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 419])))
        src, dst = c["src"].copy(), c["dst"].copy()
        if not c["directed"]:
            flip = rng.random(len(src)) < 0.5
            src[flip], dst[flip] = c["dst"][flip], c["src"][flip]
        amount = c["w"] if c["w"] is not None else rng.exponential(1.0, len(src))
        x = np.zeros((n, n))
        np.add.at(x, (src, dst), amount)
        capital = c["kappa"] * x.sum(axis=1)
        if init.mode == "values":
            if init.values is None or len(init.values) != n:
                raise ValueError("PM-419: give one initial value per bank (1: fails at the start)")
            first = np.flatnonzero(np.asarray(init.values, np.float64) > 0.5)
        else:
            first = furfine_significance(x)[_RANKS[c["scenario"]]]
        failed_at = np.full(n, -1, np.int64)
        failed_at[first] = 0
        d.update(x=x, capital=capital, failed_at=failed_at, new=len(first))

    def _loss(self, state: SteppedState) -> NDArray[np.float64]:
        d = state.data
        out: NDArray[np.float64] = state.compiled.data["theta"] * d["x"][:, d["failed_at"] >= 0].sum(axis=1)
        return out

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        failed = d["failed_at"] >= 0
        total = float(d["capital"].sum())
        share = float(d["capital"][failed].sum()) / total if total > 0 else 0.0
        return [float(failed.sum()), float(d["new"]), share]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        state.time = float(state.step + 1)
        fa = d["failed_at"]
        new = (fa < 0) & (self._loss(state) > d["capital"])
        fa[new] = state.step + 1
        d["new"] = int(new.sum())
        return None if d["new"] else "absorbed"

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        fa = d["failed_at"]
        last = int(fa.max())
        return {"initial_failures": int((fa == 0).sum()), "contagious_failures": int((fa > 0).sum()),
                "direct_effect": int((fa == 1).sum()), "second_round": int((fa == 2).sum()),
                "rounds_with_failures": last, "interbank_lending": float(d["x"].sum())}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"failed_round": d["failed_at"].copy(), "capital": d["capital"].copy(),
                "loss": self._loss(state), "lent": d["x"].sum(axis=1), "borrowed": d["x"].sum(axis=0)}
