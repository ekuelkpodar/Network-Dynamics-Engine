"""Engine E1, popularity market: items tried by appeal and popularity, adopted by quality.

Executes :class:`~unde.spec.PopularityMarketRule` specs.  There is no network
(substrate ``none``): the state is, for each of W separate worlds, the number
of adoptions D_i of each of S items and the order in which the items are shown.

One trial in a world (Krumme, Cebrian, Pickard, Pentland 2012, "Model
Description: Pólya Urn"; a trial is a *listen* there and an adoption a
*download*):

1. an item i is picked with probability proportional to
   V(position of i) * (D_i + α A_i) when the counts are visible, or to
   V(position of i) * A_i when they are not;
2. it is adopted with probability q_i; D_i then grows by 1.

When the counts are visible the items are shown in descending order of D_i.
The source does not say how equal counts are ordered: here an item moves up
only past items with strictly fewer adoptions, and the order before the first
adoption is a random one.  When the counts are not visible the source shows
the items in random order; here the order is drawn anew for every trial.  Both
readings are stated in the spec, and neither matters when every position has
the same availability.

One step of the engine is S trials in every world (fewer in the last step);
the time axis counts trials per world, and the run ends after the number of
trials the model asks for.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, PopularityMarketRule
from .base import Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState, generator

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


@njit(cache=True, nogil=True)
def market_trials(downloads: Ints, at: Ints, pos: Ints, base: Floats, quality: Floats,
                  availability: Floats, visible: bool, shuffle: bool, count: int,
                  rng: NDArray[np.uint64]) -> None:
    """``count`` trials in one world.

    ``downloads[i]`` is D_i; ``at[p]`` is the item shown at position p and
    ``pos[i]`` the position of item i (kept in step with each other);
    ``base[i]`` is α A_i.  With ``visible`` the weights include D_i and an
    adopted item moves up past items with fewer adoptions.  Without it the
    weights are V * A_i and, if ``shuffle``, the positions are drawn at random
    before every trial.
    """
    s = downloads.size
    weight = np.empty(s, np.float64)
    for _ in range(count):
        if not visible and shuffle:
            for p in range(s - 1, 0, -1):  # Fisher-Yates: every order equally likely
                r = randint(rng, p + 1)
                a, b = at[p], at[r]
                at[p], at[r] = b, a
                pos[b], pos[a] = p, r
        total = 0.0
        for i in range(s):
            w = availability[pos[i]] * (base[i] + downloads[i] if visible else base[i])
            weight[i] = w
            total += w
        u = uniform(rng) * total
        i = 0
        acc = weight[0]
        while acc <= u and i < s - 1:
            i += 1
            acc += weight[i]
        while weight[i] <= 0.0 and i > 0:  # only reachable through rounding at the top of the range
            i -= 1
        if uniform(rng) < quality[i]:
            downloads[i] += 1
            if visible:
                p = pos[i]
                while p > 0 and downloads[at[p - 1]] < downloads[i]:
                    other = at[p - 1]
                    at[p], pos[other] = other, p
                    p -= 1
                at[p], pos[i] = i, p


@njit(cache=True, nogil=True)
def market_block(downloads: Ints, at: Ints, pos: Ints, base: Floats, quality: Floats,
                 availability: Floats, visible: bool, shuffle: bool, count: int,
                 rng: NDArray[np.uint64]) -> None:
    """``count`` trials in every world, one world after the other (rows: worlds)."""
    for w in range(downloads.shape[0]):
        market_trials(downloads[w], at[w], pos[w], base, quality, availability, visible, shuffle,
                      count, rng)


def _pair_differences(x: Floats) -> Floats:
    """Sum of |a - b| over all unordered pairs of entries along the first axis.
    From the sorted values: the k-th smallest of n enters with weight 2k - n + 1."""
    xs = np.sort(x, axis=0)
    n = xs.shape[0]
    weight = 2.0 * np.arange(n) - (n - 1)
    return np.asarray(np.tensordot(weight, xs, axes=(0, 0)), np.float64)


def ginis(downloads: Any) -> Floats:
    """Gini coefficient of every world (rows: worlds) as the source defines it:
    the sum over all ordered pairs of items of |D_i - D_j|, divided by 2 S times
    the sum of the D_i.  0 for a world in which nothing has been adopted yet."""
    d = np.asarray(downloads, np.float64)
    total = d.sum(axis=1)
    pairs = 2.0 * _pair_differences(d.T)  # ordered pairs: every unordered pair twice
    return np.asarray(np.divide(pairs, 2.0 * d.shape[1] * total, out=np.zeros_like(total),
                                where=total > 0), np.float64)


def gini(counts: Any) -> float:
    """Gini coefficient of one world's counts (see :func:`ginis`)."""
    return float(ginis(np.asarray(counts, np.float64)[None, :])[0])


def market_shares(downloads: Any) -> Floats:
    """Market share of every item in every world (rows: worlds): D_i divided by
    the world's total; all zeros for a world without adoptions."""
    d = np.asarray(downloads, np.float64)
    total = d.sum(axis=1, keepdims=True)
    return np.asarray(np.divide(d, total, out=np.zeros_like(d), where=total > 0), np.float64)


def unpredictability(shares: Any) -> float:
    """Unpredictability as the source defines it: for every item the mean
    absolute difference of its market share between two worlds, over all pairs
    of worlds; then the mean over items.  0 with a single world."""
    m = np.asarray(shares, np.float64)
    w = m.shape[0]
    if w < 2:
        return 0.0
    return float((_pair_differences(m) / (w * (w - 1) / 2.0)).mean())


def _whole(spec: ModelSpec, params: dict[str, Any], name: str, least: int) -> int:
    value = float(params[name])
    if value != int(value) or value < least:
        raise ValueError(f"{spec.id}: {name} must be a whole number, {least} or more")
    return int(value)


def _per_item(spec: ModelSpec, params: dict[str, Any], name: str, s: int, what: str) -> Floats:
    value = np.asarray(params[name], np.float64).reshape(-1)
    if value.size not in (1, s):
        raise ValueError(f"{spec.id}: {name} needs one number, or one per {what} ({s})")
    return np.ascontiguousarray(np.broadcast_to(value, (s,)), np.float64)


class PopularityMarketEngine(SteppedEngine):
    """Engine E1 for the popularity market (see the module docstring)."""

    code = "E1"
    #: never the reason a run ends: a run ends after the model's own number of trials
    default_max_steps = 1_000_000
    time_label = "Listens"
    threaded = True
    substrate_kinds = ("none",)

    def _inputs(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, PopularityMarketRule)
        s = _whole(spec, params, rule.items, 2)
        worlds = _whole(spec, params, rule.worlds, 1)
        trials = _whole(spec, params, rule.trials, 1)
        signal = float(params[rule.signal])
        if not signal > 0.0:
            raise ValueError(f"{spec.id}: {rule.signal} must be greater than 0 (at 0 no item could be "
                             "picked before the first adoption)")
        appeal = _per_item(spec, params, rule.appeal, s, "item")
        quality = _per_item(spec, params, rule.quality, s, "item")
        availability = _per_item(spec, params, rule.availability, s, "position")
        if np.any(appeal < 0.0) or not appeal.sum() > 0.0:
            raise ValueError(f"{spec.id}: {rule.appeal} must not be negative and must not be all zero")
        if np.any(quality < 0.0) or np.any(quality > 1.0):
            raise ValueError(f"{spec.id}: {rule.quality} is a probability: between 0 and 1")
        if np.any(availability <= 0.0):
            raise ValueError(f"{spec.id}: {rule.availability} must be greater than 0 at every position")
        choices = spec.param(rule.condition).choices
        return {"s": s, "worlds": worlds, "trials": trials, "signal": signal,
                "appeal": appeal / appeal.sum(), "quality": quality, "availability": availability,
                "visible": params[rule.condition] == choices[0],
                "shuffle": bool(np.any(availability != availability[0]))}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        self._inputs(spec, params, rule)

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return self._inputs(spec, params, rule)

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("inequality (Gini coefficient, mean over worlds)", "unpredictability",
                "downloads per listen so far")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        # the order in which each world shows its items before anything is adopted: a random one
        at = np.argsort(rng.random((c["worlds"], c["s"])), axis=1).astype(np.int64)
        pos = np.argsort(at, axis=1).astype(np.int64)  # the inverse permutation, world by world
        state.data.update(downloads=np.zeros((c["worlds"], c["s"]), np.int64), at=at, pos=pos,
                          base=c["signal"] * c["appeal"], trials=0,
                          rng=seed_state(np.uint64(rng.integers(0, 2**63))))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        downloads = d["downloads"]
        done = d["trials"] * downloads.shape[0]
        return [float(ginis(downloads).mean()), unpredictability(market_shares(downloads)),
                float(downloads.sum() / done) if done else 0.0]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        count = min(c["s"], c["trials"] - d["trials"])
        market_block(d["downloads"], d["at"], d["pos"], d["base"], c["quality"], c["availability"],
                     c["visible"], c["shuffle"], count, d["rng"])
        d["trials"] += count
        state.time = float(d["trials"])
        return "absorbed" if d["trials"] >= c["trials"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        downloads = d["downloads"]
        worlds, s = downloads.shape
        each = ginis(downloads)
        shares = market_shares(downloads)
        done = d["trials"] * worlds
        return {"n_items": int(s), "worlds": int(worlds), "listens_per_world": int(d["trials"]),
                "downloads_per_world": float(downloads.sum() / worlds),
                "downloads_per_listen": float(downloads.sum() / done) if done else 0.0,
                "inequality": float(each.mean()), "inequality_lowest_world": float(each.min()),
                "inequality_highest_world": float(each.max()),
                "unpredictability": unpredictability(shares),
                "largest_market_share": float(shares.max(axis=1).mean())}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        return {"mean_market_share": market_shares(d["downloads"]).mean(axis=0),
                "mean_downloads": d["downloads"].mean(axis=0), "appeal": c["appeal"].copy(),
                "quality": c["quality"].copy()}
