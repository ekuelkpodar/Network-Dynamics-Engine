"""Engine E1, two models of who contributes: best replies on a network and
tag-based donation in a mixed population.

:class:`BestResponseEngine` executes :class:`~unde.spec.BestResponseRule`,
the best-reply sequence of Bramoullé and Kranton (Sec. 3.3 and the proof of
their Theorem 2): e(n+1) = f(e(n)) with f_i(e) = max(e* - δ Σ_j g_ij e_j, 0),
all nodes at once.  The sequence either reaches a profile that a step leaves
unchanged (a Nash equilibrium of the source's game), or settles on two
profiles that alternate, or does neither within the step limit.  A cycle of
two profiles is detected by exact comparison with the profile of two steps
before; the run ends there because the rest of the sequence is known.

:class:`TagDonationEngine` executes :class:`~unde.spec.TagDonationRule`, the
model of Riolo, Cohen and Axelrod.  There is no network: the source pairs
agents at random from the whole population.  One step is one generation
(all pairings, then reproduction, then mutation).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import BestResponseRule, ModelSpec, TagDonationRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

NONE, PART, FULL = 0, 1, 2

#: most agents of a tag population (memory and time per generation grow with the number)
MOST_AGENTS = 1_000_000
#: most pairings per generation in total (agents x pairings per agent)
MOST_PAIRINGS = 20_000_000


def best_reply(adjacency: Any, levels: NDArray[np.float64], target: float,
               substitutability: float = 1.0) -> NDArray[np.float64]:
    """The best replies max(0, target - substitutability x neighbours' total) to ``levels``."""
    out: NDArray[np.float64] = np.maximum(target - substitutability * (adjacency @ levels), 0.0)
    return out


class BestResponseEngine(SteppedEngine):
    """Engine E1 for :class:`~unde.spec.BestResponseRule` (see the module docstring)."""

    code = "E1"
    default_max_steps = 100_000
    time_label = "Step"
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, BestResponseRule)
        if not float(params[rule.target]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.target} must be greater than 0")
        if not 0.0 < float(params[rule.substitutability]) <= 1.0:
            raise ValueError(f"{spec.id}: {rule.substitutability} must be greater than 0 and at most 1")
        if not float(params[rule.perturbation]) >= 0.0:
            raise ValueError(f"{spec.id}: {rule.perturbation} must not be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, BestResponseRule)
        n = graph.n_nodes
        src = np.repeat(np.arange(n), np.diff(graph.indptr))
        dst = np.asarray(graph.indices, np.int64)
        keep = src != dst  # a node's own level is not one of its neighbours' levels
        # links count once each whatever their weight: the source's g_ij is 0 or 1
        adjacency = sp.csr_array((np.ones(int(keep.sum())), (src[keep], dst[keep])), shape=(n, n))
        adjacency.sum_duplicates()
        adjacency.data[:] = 1.0
        return {"adjacency": adjacency, "degree": np.asarray(adjacency.sum(axis=1), np.float64).ravel(),
                "target": float(params[rule.target]), "delta": float(params[rule.substitutability]),
                "eps": float(params[rule.perturbation])}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("no contribution", "partial contribution", "full contribution")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("total contribution", "full contributors", "partial contributors", "largest change")

    def _codes(self, state: SteppedState) -> None:
        e, target = state.data["e"], state.compiled.data["target"]
        state.codes = np.where(e == 0.0, NONE, np.where(e == target, FULL, PART)).astype(np.int8)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        rng = generator(state.seed)
        start = choose_nodes(init, n, rng)
        e = np.zeros(n)
        e[start] = c["target"]
        if c["eps"] > 0.0:
            e = np.maximum(e + rng.uniform(-c["eps"], c["eps"], n), 0.0)
        state.data.update(e=e, before=None, change=0.0, period=0)
        self._codes(state)

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        d = state.data
        return [float(d["e"].sum()), float(np.count_nonzero(state.codes == FULL)),
                float(np.count_nonzero(state.codes == PART)), float(d["change"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        e = d["e"]
        new = best_reply(c["adjacency"], e, c["target"], c["delta"])
        if np.array_equal(new, e):
            d.update(change=0.0, period=1)
            return "absorbed"
        state.time += 1.0
        cycle = d["before"] is not None and np.array_equal(new, d["before"])
        d.update(before=e, e=new, change=float(np.abs(new - e).max()))
        self._codes(state)
        if cycle:
            d["period"] = 2
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        assert state.codes is not None
        c, d = state.compiled.data, state.data
        e = d["e"]
        full = state.codes == FULL
        specialised = not np.any(state.codes == PART)
        fixed = bool(np.array_equal(best_reply(c["adjacency"], e, c["target"], c["delta"]), e))
        # fewest full contributors next to a node that is not one (Theorem 2 needs two)
        rest = ~full
        cover = (c["adjacency"] @ full.astype(np.float64))[rest]
        return {
            "total_contribution": float(e.sum()),
            "n_full": int(full.sum()), "n_partial": int(np.count_nonzero(state.codes == PART)),
            "n_none": int(np.count_nonzero(state.codes == NONE)),
            "equilibrium": int(fixed), "specialised": int(specialised),
            "stable": int(fixed and specialised and (cover.size == 0 or cover.min() >= 2.0)
                          and c["delta"] == 1.0),
            "period": int(1 if fixed else d["period"]),
            "neighbour_weighted_contribution": float(c["degree"] @ e),
            "steps": int(state.time),
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        c, e = state.compiled.data, state.data["e"]
        return {"final_state": state.codes.copy(), "contribution": e.copy(),
                "available": e + c["delta"] * (c["adjacency"] @ e)}


def donation_share(tag: NDArray[np.float64], tol: NDArray[np.float64]) -> float:
    """Share of the ordered pairs of different agents in which the first would donate to the second."""
    n = tag.size
    ordered = np.sort(tag)
    within = np.searchsorted(ordered, tag + tol, "right") - np.searchsorted(ordered, tag - tol, "left")
    return float((within.sum() - n) / (n * (n - 1)))  # each agent is within its own tolerance


class TagDonationEngine(SteppedEngine):
    """Engine E1 for :class:`~unde.spec.TagDonationRule` (see the module docstring)."""

    code = "E1"
    default_max_steps = 30_000  # generations of one run of the source
    time_label = "Generation"
    substrate_kinds = ("none",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TagDonationRule)
        n, pairings = float(params[rule.agents]), float(params[rule.pairings])
        if n != int(n) or not 2 <= n <= MOST_AGENTS:
            raise ValueError(f"{spec.id}: {rule.agents} must be a whole number from 2 to {MOST_AGENTS}")
        if pairings != int(pairings) or pairings < 1:
            raise ValueError(f"{spec.id}: {rule.pairings} must be a whole number of at least 1")
        if n * pairings > MOST_PAIRINGS:
            raise ValueError(f"{spec.id}: {rule.agents} x {rule.pairings} must not exceed {MOST_PAIRINGS}")
        for name in (rule.cost, rule.benefit, rule.tolerance_noise):
            if not float(params[name]) >= 0.0:
                raise ValueError(f"{spec.id}: {name} must not be negative")
        for name in (rule.tag_mutation, rule.tolerance_mutation):
            if not 0.0 <= float(params[name]) <= 1.0:
                raise ValueError(f"{spec.id}: {name} is a probability and must lie in [0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, TagDonationRule)
        return {"n": int(params[rule.agents]), "pairings": int(params[rule.pairings]),
                "cost": float(params[rule.cost]), "benefit": float(params[rule.benefit]),
                "p_tag": float(params[rule.tag_mutation]), "p_tol": float(params[rule.tolerance_mutation]),
                "noise": float(params[rule.tolerance_noise])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("donation rate", "average tolerance", "share of the most common tag")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.data["n"]
        rng = generator(state.seed)
        state.data.update(rng=rng, tag=rng.random(n), tol=rng.random(n), donations=0, pairings=0,
                          tolerance_sum=0.0, last_rate=0.0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        _, counts = np.unique(d["tag"], return_counts=True)
        return [donation_share(d["tag"], d["tol"]), float(d["tol"].mean()),
                float(counts.max() / d["tag"].size)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        rng: np.random.Generator = d["rng"]
        n, pairings = c["n"], c["pairings"]
        tag, tol = d["tag"], d["tol"]
        me = np.arange(n)
        # every agent is the possible donor in `pairings` pairs, each with another agent
        donor = np.repeat(me, pairings)
        other = rng.integers(n - 1, size=donor.size)
        other += other >= donor
        gives = np.abs(tag[donor] - tag[other]) <= tol[donor]
        score = (c["benefit"] * np.bincount(other[gives], minlength=n)
                 - c["cost"] * np.bincount(donor[gives], minlength=n))
        given = int(np.count_nonzero(gives))
        d["donations"] += given
        d["pairings"] += donor.size
        d["tolerance_sum"] += float(tol.mean())
        d["last_rate"] = given / donor.size
        # reproduction: the place of each agent goes to the better of itself and one other
        rival = rng.integers(n - 1, size=n)
        rival += rival >= me
        parent = np.where(score[rival] > score, rival, me)
        tag, tol = tag[parent], tol[parent]
        fresh = rng.random(n) < c["p_tag"]
        tag = np.where(fresh, rng.random(n), tag)
        moved = rng.random(n) < c["p_tol"]
        tol = np.where(moved, np.maximum(tol + rng.normal(0.0, 1.0, n) * c["noise"], 0.0), tol)
        d.update(tag=tag, tol=tol)
        state.time += 1.0
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        generations = int(state.time)
        _, counts = np.unique(d["tag"], return_counts=True)
        return {
            "donation_rate": float(d["donations"] / d["pairings"]) if d["pairings"] else 0.0,
            "mean_tolerance": float(d["tolerance_sum"] / generations) if generations else float(d["tol"].mean()),
            "last_donation_rate": float(d["last_rate"]),
            "final_tolerance": float(d["tol"].mean()),
            "most_common_tag_share": float(counts.max() / d["tag"].size),
            "generations": generations,
        }

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"agent_tag": d["tag"].copy(), "agent_tolerance": d["tol"].copy()}
