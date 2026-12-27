"""Engine E6, word-of-mouth spreading in proportional elections (Fortunato
and Castellano, Phys. Rev. Lett. 99 (2007) 138701).

Executes :class:`~unde.spec.WordOfMouthElectionRule`.  Only counts are kept:
each convinced voter is an entry holding its candidate and the number of
its acquaintances still undecided.  In one iteration every such entry
persuades Binomial(undecided, r) new voters.  If that would take the list
past N convinced voters, a uniformly random subset of the new conversions
is kept, which is the same as letting the attempts of the iteration happen
in random order and stopping at the N-th success.  Each new voter draws its
number of acquaintances from the discrete power law p(k) ~ k^-alpha,
k >= k_min (cut at 10^6).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, WordOfMouthElectionRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("alpha", "kmin", "persuasion", "candidates", "electorate", "lists")
KMAX = 1_000_000


@lru_cache(maxsize=16)
def _cdf(alpha: float, kmin: int) -> NDArray[np.float64]:
    k = np.arange(kmin, KMAX + 1, dtype=np.float64)
    c = np.cumsum(k ** -alpha)
    out: NDArray[np.float64] = c / c[-1]
    return out


def contacts(rng: np.random.Generator, alpha: float, kmin: int, n: int) -> NDArray[np.int64]:
    """``n`` draws of k from p(k) ~ k^-alpha, k_min <= k <= 10^6."""
    return kmin + np.searchsorted(_cdf(alpha, kmin), rng.random(n), side="right").astype(np.int64)


def one_list(rng: np.random.Generator, candidates: int, electorate: int, alpha: float,
             kmin: int, r: float, parent_counts: bool = True) -> tuple[NDArray[np.int64], int]:
    """Votes of each candidate of one list, and the number of iterations taken."""
    q = candidates
    owner = np.arange(q)
    left = contacts(rng, alpha, kmin, q)
    votes = np.ones(q, np.int64)
    total, it = q, 0
    while total < electorate and owner.size:
        it += 1
        new = rng.binomial(left, r)
        s = int(new.sum())
        if s == 0:
            continue
        if total + s > electorate:
            keep = electorate - total
            who = np.repeat(np.arange(new.size), new)
            new = np.bincount(who[rng.choice(s, keep, replace=False)], minlength=new.size)
            s = keep
        left = left - new
        fresh = np.repeat(owner, new)
        votes += np.bincount(fresh, minlength=q)
        total += s
        k = contacts(rng, alpha, kmin, s) - (1 if parent_counts else 0)
        owner = np.concatenate([owner, fresh])
        left = np.concatenate([left, k])
        alive = left > 0
        owner, left = owner[alive], left[alive]
    return votes, it


class WordOfMouthElectionEngine(SteppedEngine):
    """Engine E6 for the word-of-mouth election model (see the module docstring)."""

    code = "E6"
    default_max_steps = 1_000_000
    time_label = "Lists"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: WordOfMouthElectionRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, WordOfMouthElectionRule)
        v = self._values(params, rule)
        for name in ("kmin", "candidates", "electorate", "lists"):
            if v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number")
        if v["persuasion"] <= 0.0:
            raise ValueError(f"{spec.id}: the persuasion probability must be positive")
        if v["alpha"] <= 1.0:
            raise ValueError(f"{spec.id}: alpha must exceed 1")
        if v["electorate"] < v["candidates"]:
            raise ValueError(f"{spec.id}: the electorate must include the candidates")
        if rule.parent_counts and v["kmin"] < 2:
            raise ValueError(f"{spec.id}: kmin must be at least 2 when the persuader counts "
                             "as an acquaintance")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return {**self._values(params, rule), "parent_counts": rule.parent_counts}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("mean of log(vQ/N)", "variance of log(vQ/N)", "share above the list average",
                "iterations of the last list")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        state.data.update(rng=generator(state.seed), scores=[], it=0)

    def _all(self, state: SteppedState) -> NDArray[np.float64]:
        s = state.data["scores"]
        return np.concatenate(s) if s else np.zeros(0)

    def _row(self, state: SteppedState) -> list[float]:
        x = self._all(state)
        if x.size == 0:
            return [0.0, 0.0, 0.0, 0.0]
        lx = np.log(x)
        return [float(lx.mean()), float(lx.var()), float(np.mean(x > 1.0)),
                float(state.data["it"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        q, n = int(c["candidates"]), int(c["electorate"])
        votes, it = one_list(d["rng"], q, n, c["alpha"], int(c["kmin"]), c["persuasion"],
                             bool(c["parent_counts"]))
        d["scores"].append(votes * q / n)
        d["it"] = it
        state.time = float(state.step + 1)
        return "absorbed" if state.step + 1 >= int(c["lists"]) else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        x = self._all(state)
        lx = np.log(x) if x.size else np.zeros(1)
        return {"lists": len(state.data["scores"]), "mean_score": float(x.mean()) if x.size else 0.0,
                "mu_log": float(lx.mean()), "sigma2_log": float(lx.var()),
                "share_above_1": float(np.mean(x > 1)) if x.size else 0.0,
                "share_above_2": float(np.mean(x > 2)) if x.size else 0.0,
                "share_above_4": float(np.mean(x > 4)) if x.size else 0.0}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"rescaled_votes": self._all(state)}
