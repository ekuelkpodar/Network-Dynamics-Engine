"""Engine E1, selfish mining (I. Eyal and E. G. Sirer, 'Majority is not
enough: Bitcoin mining is vulnerable', arXiv 1311.0243, the authors'
Financial Cryptography 2014 paper).

Executes :class:`~unde.spec.SelfishMiningRule` with no network.  Each step is
one mining event (block intervals are exponential, so the order of finders is
what matters, Sec. 3.1): the pool finds the block with probability alpha.
The engine keeps the blocks themselves, not the analysis's revenue cases:
``priv`` counts the pool's blocks since the last point everyone agrees on,
``pub`` the honest blocks on the public branch since then, and ``tie`` marks
two public branches of length one (state 0').  Blocks join the main chain
only when a branch wins, as in Algorithm 1; the rest are stale.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_selfish import sm_relative_revenue, sm_threshold
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SelfishMiningRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState


class SelfishMiningEngine(SteppedEngine):
    """Engine E1 for selfish mining (see the module docstring)."""

    code = "E1"
    default_max_steps = 100_000
    substrate_kinds = ("none",)
    time_label = "Block"

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SelfishMiningRule)
        a, g = float(params[rule.power_param]), float(params[rule.tie_param])
        if not 0.0 <= a <= 0.5:
            raise ValueError(f"{spec.id}: {rule.power_param} must be in [0, 0.5], where the source's analysis holds")
        if not 0.0 <= g <= 1.0:
            raise ValueError(f"{spec.id}: {rule.tie_param} must be in [0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SelfishMiningRule)
        return {"alpha": float(params[rule.power_param]), "gamma": float(params[rule.tie_param]),
                "selfish": rule.strategy == "selfish"}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("pool share of the main chain", "pool lead", "main chain length", "stale share of blocks")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        state.data.update(rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 428]))),
                          priv=0, pub=0, tie=False, pool_main=0, others_main=0, found=0, pool_found=0,
                          leads=[])

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        main = d["pool_main"] + d["others_main"]
        share = d["pool_main"] / main if main else 0.0
        stale = (d["found"] - main - d["priv"] - d["pub"]) / d["found"] if d["found"] else 0.0
        return [share, float(d["priv"] - d["pub"]), float(main), stale]

    def _commit(self, d: dict[str, Any], pool: int, others: int) -> None:
        d["pool_main"] += pool
        d["others_main"] += others
        d["priv"] = d["pub"] = 0
        d["tie"] = False

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        pool = bool(d["rng"].random() < c["alpha"])
        d["found"] += 1
        d["pool_found"] += int(pool)
        if not c["selfish"]:
            self._commit(d, int(pool), int(not pool))
        elif pool:
            d["priv"] += 1
            if d["tie"]:  # was 0': publish the branch of two, the pool wins (lines 10-12)
                self._commit(d, d["priv"], 0)
        elif d["tie"]:
            if d["rng"].random() < c["gamma"]:  # mined on the pool's block
                self._commit(d, d["priv"], 1)
            else:  # mined on the honest block: the pool's block goes stale
                self._commit(d, 0, d["pub"] + 1)
        else:
            lead = d["priv"] - d["pub"]  # Delta_prev of line 15
            d["pub"] += 1
            if lead == 0:  # they win (lines 17-19)
                self._commit(d, 0, d["pub"])
            elif lead == 1:  # publish the last block: two branches of length one (line 21)
                d["tie"] = True
            elif lead == 2:  # publish all, the pool wins by one (lines 22-24)
                self._commit(d, d["priv"], 0)
            # lead > 2: publish the first unpublished block (line 26); the honest block will go stale
        d["leads"].append(d["priv"] - d["pub"])
        state.time = float(d["found"])
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        main = d["pool_main"] + d["others_main"]
        return {"pool_revenue": d["pool_main"] / main if main else 0.0,
                "predicted_revenue": sm_relative_revenue(c["alpha"], c["gamma"]) if c["selfish"] else c["alpha"],
                "threshold": sm_threshold(c["gamma"]), "pool_main_blocks": d["pool_main"],
                "others_main_blocks": d["others_main"], "blocks_found": d["found"],
                "pool_blocks_found": d["pool_found"],
                "stale_blocks": d["found"] - main - d["priv"] - d["pub"]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"lead_after_block": np.asarray(state.data["leads"], dtype=np.int64)}
