"""Agent model of engine E12 in which agents pass arguments to each other.

One rule set, registered in :data:`unde.engines.e12_agent.MODELS` when this
module is imported:

* ``argument-exchange``  P arguments speak for an issue (value +1) and C
  against it (value -1).  Every agent keeps S of them in mind, ranked by how
  recently it heard each; its opinion is the mean value of those S arguments.
  In one event an agent i picked at random chooses a partner j, another agent
  with an opinion close to its own being more likely (the more so the larger
  the homophily h), and hears one of j's S arguments picked at random.  That
  argument becomes i's most recent one; if i did not have it in mind, i's
  least recent argument is forgotten (Mäs and Flache 2013).

The number of agents is ``InitSpec.count``; there is no network.  An agent's
memory is stored as the list of its S arguments from least to most recent,
which holds the same information as the source's recency vector (an
argument's recency is its position in the list, counted from 1).

Time is counted in events.  One step of the engine is a block of N events (N
the number of agents); the block length only sets how often the series is
recorded and how often the end of the run is tested.  The run ends
(``absorbed``) in an equilibrium of the source: all agents hold the same set
of arguments (consensus), or, with h > 0, every agent holds only arguments of
one sign, both signs occur, and the agents of each sign hold the same set
(a split into two groups at opinions -1 and +1 that never interact again).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e12_agent import MODELS, AgentModel, Params
from .rng import randint, seed_state, uniform
from .stepped import SteppedState, generator

Ints = NDArray[np.int64]
Floats = NDArray[np.float64]


def similarity(opinion_a: float, opinion_b: float) -> float:
    """Eq. (2) of the source: (2 - |o_a - o_b|)/2, 1 for equal opinions and 0 for -1 against +1."""
    return 0.5 * (2.0 - abs(opinion_a - opinion_b))


def partner_probabilities(opinions: Floats, i: int, h: float) -> Floats:
    """Eq. (3) of the source: the probability that agent ``i`` picks each agent
    as partner, proportional to similarity^h (0 for ``i`` itself).  With h = 0
    every other agent is equally likely.  All zeros if every other agent is
    at similarity 0 (then ``i`` has nobody to talk to)."""
    sim = 0.5 * (2.0 - np.abs(opinions - opinions[i]))
    weight = np.ones_like(sim) if h == 0.0 else sim ** h
    weight[i] = 0.0
    total = weight.sum()
    return np.asarray(weight / total if total > 0.0 else weight, np.float64)


@njit(cache=True, nogil=True)
def hear(memory: Ints, pro: Ints, i: int, argument: int, n_pro: int) -> None:
    """Agent ``i`` hears ``argument``.  ``memory[i]`` lists its arguments from
    least to most recent; ``pro[i]`` counts those that speak for the issue
    (arguments 0 .. n_pro-1).  The argument moves to (or enters at) the most
    recent place; if it is new to ``i`` the least recent one is forgotten."""
    s = memory.shape[1]
    at = 0  # where the gap opens: the argument's old place, or the least recent place
    for q in range(s):
        if memory[i, q] == argument:
            at = q
            break
    else:
        pro[i] += (1 if argument < n_pro else 0) - (1 if memory[i, 0] < n_pro else 0)
    for q in range(at, s - 1):
        memory[i, q] = memory[i, q + 1]
    memory[i, s - 1] = argument


@njit(cache=True, nogil=True)
def _events(memory: Ints, pro: Ints, rng: NDArray[np.uint64], count: int, weight: Floats,
            n_pro: int) -> int:
    """``count`` events; ``weight[k]`` is similarity^h for two agents whose
    numbers of pro arguments differ by k.  Returns how many changed an opinion."""
    n, s = memory.shape
    cum = np.empty(n, np.float64)
    changed = 0
    for _ in range(count):
        i = randint(rng, n)
        total = 0.0
        for j in range(n):
            if j != i:
                total += weight[abs(pro[i] - pro[j])]
            cum[j] = total
        if total <= 0.0:
            continue  # every other agent is at the opposite end: nobody to talk to
        u = uniform(rng) * total
        j = 0
        while j < n - 1 and (cum[j] <= u or j == i):
            j += 1
        if j == i:  # only reachable through rounding at the top of the range
            j = i - 1
        before = pro[i]
        hear(memory, pro, i, memory[j, randint(rng, s)], n_pro)
        if pro[i] != before:
            changed += 1
    return changed


def at_equilibrium(memory: Ints, pro: Ints, h: float) -> tuple[bool, bool]:
    """(whether the state is an equilibrium of the source, whether opinions
    can no longer change).  See the module docstring."""
    s = memory.shape[1]
    sets = np.sort(memory, axis=1)
    if np.all(sets == sets[0]):
        return True, True
    low, high = pro == 0, pro == s
    if not np.all(low | high):
        return False, False
    if low.any() and high.any():
        if h == 0.0:
            return False, False  # without homophily the two groups still talk
        return bool(np.all(sets[low] == sets[low][0]) and np.all(sets[high] == sets[high][0])), True
    return False, True  # all at one end with different arguments: opinions are fixed


def bipolarization(opinions: Floats) -> float:
    """Standard deviation of the distances |o_i - o_j| over all pairs of
    different agents: 0 at consensus, about 1 for two equal groups at -1 and +1."""
    n = opinions.size
    xs = np.sort(opinions)
    # sum over pairs of |difference| from the sorted values; sum of squares from the moments
    s1 = float(np.dot(2.0 * np.arange(n) - (n - 1), xs))
    s2 = float(n * np.dot(xs, xs) - xs.sum() ** 2)
    pairs = n * (n - 1) / 2.0
    return float(np.sqrt(max(s2 / pairs - (s1 / pairs) ** 2, 0.0)))


def _whole(spec: ModelSpec, p: Params, name: str, least: int) -> int:
    value = float(p[name])
    if value != int(value) or value < least:
        raise ValueError(f"{spec.id}: {name} must be a whole number, {least} or more")
    return int(value)


def _check(spec: ModelSpec, p: Params) -> None:
    n_pro, n_con, s = (_whole(spec, p, name, least) for name, least in (("pro", 0), ("con", 0), ("memory", 1)))
    if float(p["h"]) < 0.0:
        raise ValueError(f"{spec.id}: the homophily h must not be negative")
    if p["start"] == "balanced":
        if s % 2 or s // 2 > n_pro or s // 2 > n_con:
            raise ValueError(f"{spec.id}: a balanced start gives every agent memory/2 arguments of each "
                             "sign: memory must be even and at most twice pro and twice con")
    elif s > n_pro or s > n_con:
        raise ValueError(f"{spec.id}: a uniform start can give an agent arguments of one sign only: "
                         "memory must be at most pro and at most con")


def _begin(state: SteppedState, init: InitSpec) -> None:
    if init.mode != "random":
        raise ValueError("this model starts from a number of agents with arguments dealt at random: "
                         "use init mode 'random' with a count")
    n = int(init.count)
    if n < 2:
        raise ValueError("needs at least two agents")
    p = state.compiled.params
    n_pro, n_con, s, h = int(p["pro"]), int(p["con"]), int(p["memory"]), float(p["h"])
    rng = generator(state.seed)
    memory = np.empty((n, s), np.int64)
    pro = np.empty(n, np.int64)
    for i in range(n):
        k = s // 2 if p["start"] == "balanced" else int(rng.integers(0, s + 1))
        mine = np.concatenate((rng.choice(n_pro, size=k, replace=False),
                               n_pro + rng.choice(n_con, size=s - k, replace=False)))
        memory[i] = rng.permutation(mine)  # the order in which they were heard is random
        pro[i] = k
    weight = np.ones(s + 1) if h == 0.0 else (1.0 - np.arange(s + 1) / s) ** h
    done, fixed = at_equilibrium(memory, pro, h)
    start = bipolarization(2.0 * pro / s - 1.0)
    state.data.update(memory=memory, pro=pro, weight=weight, n_pro=n_pro, events=0, changes=0,
                      rng=seed_state(np.uint64(rng.integers(0, 2**63))), done=done,
                      fixed_at=0 if fixed else -1, initial=start, largest=start,
                      initial_pro_share=float(pro.sum() / (n * s)))


def _opinions(state: SteppedState) -> Floats:
    d = state.data
    return np.asarray(2.0 * d["pro"] / d["memory"].shape[1] - 1.0, np.float64)


def _step(state: SteppedState) -> str | None:
    d = state.data
    if d["done"]:
        return "absorbed"
    n = d["pro"].size
    d["changes"] += int(_events(d["memory"], d["pro"], d["rng"], n, d["weight"], d["n_pro"]))
    d["events"] += n
    state.time = float(d["events"])
    d["done"], fixed = at_equilibrium(d["memory"], d["pro"], float(state.compiled.params["h"]))
    if fixed and d["fixed_at"] < 0:
        d["fixed_at"] = d["events"]
    d["largest"] = max(d["largest"], bipolarization(_opinions(state)))
    return "absorbed" if d["done"] else None


def _row(state: SteppedState) -> list[float]:
    x = _opinions(state)
    return [bipolarization(x), float(x.mean()), float(np.mean(x == 1.0)), float(np.mean(x == -1.0)),
            float(np.unique(x).size)]


def _scalars(state: SteppedState) -> dict[str, Any]:
    d = state.data
    x = _opinions(state)
    high, low = int(np.count_nonzero(x == 1.0)), int(np.count_nonzero(x == -1.0))
    split = bool(high and low and high + low == x.size and d["fixed_at"] >= 0)
    return {"n_agents": int(x.size), "events": int(d["events"]), "opinion_changes": int(d["changes"]),
            "split": int(split), "consensus": int(d["fixed_at"] >= 0 and np.all(x == x[0])),
            "equilibrium": int(d["done"]), "events_until_opinions_fixed": int(d["fixed_at"]),
            "agents_at_plus_one": high, "agents_at_minus_one": low,
            "mean_opinion": float(x.mean()), "bipolarization": bipolarization(x),
            "initial_bipolarization": float(d["initial"]), "largest_bipolarization": float(d["largest"]),
            "initial_share_of_pro_arguments": float(d["initial_pro_share"])}


def _node(state: SteppedState) -> dict[str, NDArray[Any]]:
    return {"opinion": _opinions(state), "pro_arguments": state.data["pro"].copy()}


MODELS["argument-exchange"] = AgentModel(
    series=("bi-polarization (spread of pairwise opinion distances)", "mean opinion",
            "share of agents at +1", "share of agents at -1", "distinct opinions"),
    check=_check, begin=_begin, step=_step, row=_row, scalars=_scalars, node=_node)
