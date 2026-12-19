"""Engine E4, adaptive dynamics and the branching of the evolutionary tree
(S. A. H. Geritz, E. Kisdi, G. Meszena and J. A. J. Metz, IIASA Working
Paper WP-96-114 / Evolutionary Ecology 12 (1998) 35-57).

Executes :class:`~unde.spec.AdaptiveDynamicsRule` with no network.  Each
step is one generation of the haploid Levene soft-selection example: the
numbers of every resident strategy are updated by Eq. 19, a mutant appears
now and then at a small distance from a parent chosen in proportion to its
numbers, and a strategy whose share falls below the extinction threshold is
removed.  This is the simulation the source describes for Figs. 6b and
7b-c; it says that the mutation rate, mutation radius, inoculation and
extinction thresholds do not change the outcome, and gives no values for
them.

Strategies closer together than the clustering distance are counted as one
branch of the tree, so that the number of branches can be compared with the
monomorphic, dimorphic and trimorphic outcomes the source predicts.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_adaptivedyn import levene_patches
from ..run.config import InitSpec, StopSpec
from ..spec import AdaptiveDynamicsRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("patches", "difference", "width", "total", "start", "mutation_rate", "mutation_radius",
         "inoculation", "extinction", "cluster")
CAP = 200  # most strategies kept at once, so that a run cannot grow without bound


class AdaptiveDynamicsEngine(SteppedEngine):
    """Engine E4 for adaptive dynamics (see the module docstring)."""

    code = "E4"
    default_max_steps = 200000
    substrate_kinds = ("none",)
    time_label = "Generation"

    def _values(self, params: dict[str, Any], rule: AdaptiveDynamicsRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, AdaptiveDynamicsRule)
        v = self._values(params, rule)
        if v["patches"] < 2:
            raise ValueError(f"{spec.id}: at least two patches are needed for the example of "
                             "Appendix B to have anything to trade off")
        if v["width"] <= 0 or v["total"] <= 0:
            raise ValueError(f"{spec.id}: the width of the survival functions and the population "
                             "size must be positive")
        if v["difference"] < 0 or v["mutation_radius"] <= 0 or v["cluster"] <= 0:
            raise ValueError(f"{spec.id}: the patch difference must not be negative, and the mutation "
                             "radius and clustering distance must be positive")
        if not 0 < v["mutation_rate"] <= 1:
            raise ValueError(f"{spec.id}: the mutation rate is a probability per generation")
        if not 0 < v["extinction"] < v["inoculation"] < 1:
            raise ValueError(f"{spec.id}: a mutant must enter above the extinction threshold and "
                             "below the whole population")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, AdaptiveDynamicsRule)
        v = self._values(params, rule)
        optima = levene_patches(round(v["patches"]), v["difference"])
        return {**v, "optima": optima, "share": np.ones(len(optima)) / len(optima)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("branches", "strategies", "lowest strategy", "highest strategy", "mean strategy")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        state.data.update(strategies=np.array([c["start"]], dtype=np.float64),
                          numbers=np.array([c["total"]], dtype=np.float64),
                          rng=generator(state.seed), branched=-1)

    def _branches(self, state: SteppedState) -> list[tuple[float, float]]:
        """Strategies grouped into branches, as (mean strategy, numbers) pairs."""
        c, d = state.compiled.data, state.data
        order = np.argsort(d["strategies"])
        groups: list[list[tuple[float, float]]] = []
        for x, m in zip(d["strategies"][order], d["numbers"][order], strict=True):
            if groups and x - groups[-1][-1][0] < c["cluster"]:
                groups[-1].append((float(x), float(m)))
            else:
                groups.append([(float(x), float(m))])
        out = []
        for group in groups:
            weight = sum(m for _, m in group)
            out.append((sum(x * m for x, m in group) / weight if weight else group[0][0], weight))
        return out

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        strat, num = d["strategies"], d["numbers"]
        return [float(len(self._branches(state))), float(len(strat)), float(strat.min()),
                float(strat.max()), float((strat * num).sum() / num.sum())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        rng = d["rng"]
        strat, num = d["strategies"], d["numbers"]
        survival = np.exp(-((strat[:, None] - c["optima"][None, :]) ** 2) / (2 * c["width"] ** 2))
        taken = survival * num[:, None]  # Eq. 18, the share of each patch each strategy wins
        held = taken.sum(0)
        num = (c["share"][None, :] * c["total"] * taken / np.where(held > 0, held, 1.0)).sum(1)  # Eq. 19
        if rng.random() < c["mutation_rate"] and len(strat) < CAP:
            parent = int(rng.choice(len(strat), p=num / num.sum()))
            strat = np.append(strat, strat[parent] + rng.normal(0.0, c["mutation_radius"]))
            num = np.append(num, c["inoculation"] * c["total"])
        keep = num / num.sum() > c["extinction"]
        if not keep.any():  # cannot happen while the total is fixed, but keeps the state well formed
            return "absorbed"
        d["strategies"], d["numbers"] = strat[keep], num[keep]
        if d["branched"] < 0 and len(self._branches(state)) > 1:
            d["branched"] = state.step
        state.time = state.step + 1
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        branches = self._branches(state)
        star = float((c["share"] * c["optima"]).sum())  # Eq. B3
        spread = float((c["share"] * (star - c["optima"]) ** 2).sum()) / c["width"] ** 2  # Eq. B7
        return {"branches": len(branches),
                "strategies": len(d["strategies"]),
                "lowest_branch": branches[0][0],
                "highest_branch": branches[-1][0],
                "branch_spread": branches[-1][0] - branches[0][0],
                "largest_branch_share": max(m for _, m in branches) / c["total"],
                "branching_generation": float(d["branched"]) if d["branched"] >= 0 else float("nan"),
                "singular_strategy": star,
                "ess_condition": spread,
                "singular_is_ess": spread < 1}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        branches = self._branches(state)
        return {"branch_strategy": np.asarray([x for x, _ in branches], dtype=np.float64),
                "branch_numbers": np.asarray([m for _, m in branches], dtype=np.float64)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
