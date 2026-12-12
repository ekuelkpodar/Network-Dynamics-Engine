"""Engine E1, a threshold network that rewires itself by the activity of its nodes.

Executes :class:`~unde.spec.ActivityRewiringRule`.  There is no input network:
the model starts from a random directed network of N nodes with signed links
and changes it link by link.

The nodes have states σ = +1 or -1.  All nodes are updated together,
σ_i(t+1) = sgn(Σ_j c_ij σ_j(t)), where c_ij = +1 or -1 if node i receives a
link from node j and 0 otherwise; a sum of exactly zero gives the state named
by the rule's ``zero_sum``.  One step of the engine is one evolutionary step:

1. the states are drawn at random and updated until a state of the whole
   network comes back (an attractor: a cycle or a fixed point), at most
   ``max_updates`` times;
2. one node is drawn at random.  If it kept one state over the attractor (or,
   when no attractor was found, over the last half of the updates), it
   receives a link, of random sign, from a node drawn at random among those
   it has no link from; otherwise it loses one of its incoming links, drawn
   at random;
3. if the rule says so, one link of the network, drawn at random, changes sign.

The time axis counts evolutionary steps.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ActivityRewiringRule, ModelSpec
from .base import Compiled
from .rng import next_u64, randint, seed_state
from .stepped import SteppedEngine, SteppedState

#: the table of visited states has (max_updates + 1) x (number of nodes) entries of one byte
MAX_TABLE = 50_000_000
_FNV = np.uint64(1099511628211)
_ONE = np.uint64(1)
_SALT = np.uint64(0x9E3779B97F4A7C15)


@njit(cache=True, nogil=True)
def _place(n, count, source, sign, degree, rng, width):  # type: ignore[no-untyped-def]
    """Put ``count`` links on a network: each goes to a uniformly drawn ordered
    pair (receiver, sender) of different nodes not yet linked, with a sign +1
    or -1 of equal probability.  ``source[i, :degree[i]]`` are the senders of
    the links node i receives and ``sign`` their signs.  Gives up (returns
    False) if a node would receive more links than the arrays hold."""
    placed = 0
    while placed < count:
        i = randint(rng, n)
        j = randint(rng, n - 1)
        if j >= i:
            j += 1
        known = False
        for k in range(degree[i]):
            if source[i, k] == j:
                known = True
                break
        if known:
            continue
        if degree[i] >= width:
            return False
        source[i, degree[i]] = j
        sign[i, degree[i]] = 1 if next_u64(rng) & _ONE else -1
        degree[i] += 1
        placed += 1
    return True


def random_network(n: int, links: int, rng: NDArray[np.uint64]) -> tuple[NDArray[np.int32], NDArray[np.int8],
                                                                         NDArray[np.int64]]:
    """A random directed network of ``n`` nodes with ``links`` signed links
    (see :func:`_place`); advances ``rng``.  The arrays leave room for more
    links per node than the fullest node has."""
    width = min(n - 1, max(16, 4 * links // n + 8))
    while True:
        source = np.zeros((n, width), np.int32)
        sign = np.zeros((n, width), np.int8)
        degree = np.zeros(n, np.int64)
        trial = rng.copy()
        if _place(n, links, source, sign, degree, trial, width - 1 if width < n - 1 else width):
            rng[:] = trial
            return source, sign, degree
        width = min(n - 1, 2 * width)


@njit(cache=True, nogil=True)
def update(source, sign, degree, state, new, zero_sum):  # type: ignore[no-untyped-def]
    """One update of all nodes together; returns a 64-bit digest of the new state."""
    digest = np.uint64(1469598103934665603)
    for i in range(state.shape[0]):
        total = 0
        for k in range(degree[i]):
            total += sign[i, k] * state[source[i, k]]
        if total > 0:
            value = 1
        elif total < 0:
            value = -1
        elif zero_sum == 0:
            value = state[i]
        else:
            value = zero_sum
        new[i] = value
        digest = (digest ^ np.uint64(value + 2)) * _FNV
    return digest ^ (digest >> np.uint64(29))


@njit(cache=True, nogil=True)
def find_attractor(source, sign, degree, zero_sum, max_updates, history, slots, rng):  # type: ignore[no-untyped-def]
    """Draw a random state and update it until a state comes back.

    ``history[t]`` receives the state after ``t`` updates.  Returns
    ``(first, last, found)``: if a state came back, ``history[first]`` equals
    ``history[last]`` and the attractor is ``history[first:last]``; otherwise
    ``found`` is 0, ``last`` is ``max_updates`` and ``first`` is half of it
    (the window over which activity is then measured).
    ``slots`` is a work table whose size is a power of two above ``max_updates``.
    """
    n = history.shape[1]
    mask = slots.shape[0] - 1
    slots[:] = -1
    digests = np.empty(max_updates + 1, np.uint64)
    digest = np.uint64(1469598103934665603)
    for i in range(n):
        history[0, i] = 1 if next_u64(rng) & _ONE else -1
        digest = (digest ^ np.uint64(history[0, i] + 2)) * _FNV
    digests[0] = digest ^ (digest >> np.uint64(29))
    slots[int((digests[0] * _SALT) >> np.uint64(20)) & mask] = 0
    for t in range(1, max_updates + 1):
        digests[t] = update(source, sign, degree, history[t - 1], history[t], zero_sum)
        slot = int((digests[t] * _SALT) >> np.uint64(20)) & mask
        while slots[slot] >= 0:
            earlier = slots[slot]
            if digests[earlier] == digests[t]:
                same = True
                for i in range(n):
                    if history[earlier, i] != history[t, i]:
                        same = False
                        break
                if same:
                    return earlier, t, 1
            slot = (slot + 1) & mask
        slots[slot] = t
    return max_updates // 2, max_updates, 0


@njit(cache=True, nogil=True)
def frozen_nodes(history, first, last, found):  # type: ignore[no-untyped-def]
    """Number of nodes that keep one state over the window: ``history[first:last]``
    for an attractor, ``history[first + 1:last + 1]`` (the last updates) otherwise."""
    lo = first if found else first + 1
    hi = last if found else last + 1
    count = 0
    for i in range(history.shape[1]):
        still = True
        for t in range(lo + 1, hi):
            if history[t, i] != history[lo, i]:
                still = False
                break
        if still:
            count += 1
    return count


@njit(cache=True, nogil=True)
def rewire(source, sign, degree, node, still, flip, rng):  # type: ignore[no-untyped-def]
    """Apply the rewiring rule to ``node`` (``still``: it kept one state), then
    reverse the sign of one random link if ``flip``.  Returns the change in the
    number of links (+1, -1 or 0)."""
    n = degree.shape[0]
    change = 0
    if still:
        if degree[node] < n - 1:
            while True:
                j = randint(rng, n - 1)
                if j >= node:
                    j += 1
                known = False
                for k in range(degree[node]):
                    if source[node, k] == j:
                        known = True
                        break
                if not known:
                    break
            source[node, degree[node]] = j
            sign[node, degree[node]] = 1 if next_u64(rng) & _ONE else -1
            degree[node] += 1
            change = 1
    elif degree[node] > 0:
        k = randint(rng, degree[node])
        last = degree[node] - 1
        source[node, k] = source[node, last]
        sign[node, k] = sign[node, last]
        degree[node] = last
        change = -1
    if flip:
        most = 0
        for i in range(n):
            if degree[i] > most:
                most = degree[i]
        if most > 0:
            while True:  # a uniformly drawn link: a node and a slot, kept if the slot is in use
                i = randint(rng, n)
                k = randint(rng, most)
                if k < degree[i]:
                    sign[i, k] = -sign[i, k]
                    break
    return change


@njit(cache=True, nogil=True)
def evolve(source, sign, degree, zero_sum, max_updates, flip, history, slots, rng, track):  # type: ignore[no-untyped-def]
    """One evolutionary step (see the module docstring).  ``track`` receives:
    number of links, whether an attractor was found, its length (or the window
    length), the number of updates before it, the number of frozen nodes."""
    n = degree.shape[0]
    first, last, found = find_attractor(source, sign, degree, zero_sum, max_updates, history, slots, rng)
    track[1] = found
    track[2] = last - first
    track[3] = first if found else max_updates
    track[4] = frozen_nodes(history, first, last, found)
    node = randint(rng, n)
    lo = first if found else first + 1
    hi = last if found else last + 1
    still = True
    for t in range(lo + 1, hi):
        if history[t, node] != history[lo, node]:
            still = False
            break
    track[0] += rewire(source, sign, degree, node, still, flip, rng)


def frozen_share(n_nodes: int, connectivity: float, seed: int, *, max_updates: int = 10_000,
                 zero_sum: int = 1) -> float:
    """Share of nodes that keep one state along the attractor reached from a
    random state on one random network with ``connectivity`` x ``n_nodes``
    links (the frozen component C(K, N) of the source's Fig. 3 is the mean of
    this over networks).  If no attractor is found within ``max_updates``
    updates the last half of them is used."""
    n = int(n_nodes)
    rng = seed_state(np.uint64(seed))
    source, sign, degree = random_network(n, round(connectivity * n), rng)
    history = np.empty((max_updates + 1, n), np.int8)
    slots = np.empty(_table_size(max_updates), np.int64)
    first, last, found = find_attractor(source, sign, degree, zero_sum, max_updates, history, slots, rng)
    return float(frozen_nodes(history, first, last, found)) / n


def _table_size(max_updates: int) -> int:
    size = 16
    while size < 2 * (max_updates + 1):
        size *= 2
    return size


ZERO_SUM = {"plus": 1, "keep": 0}


class ActivityRewiringEngine(SteppedEngine):
    """Engine E1 for :class:`~unde.spec.ActivityRewiringRule` (see the module docstring)."""

    code = "E1"
    default_max_steps = 10_000_000
    time_label = "Evolutionary step"
    substrate_kinds = ("none",)
    needs_max_time = True
    threaded = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ActivityRewiringRule)
        for name, least in ((rule.nodes, 2), (rule.max_updates, 2)):
            value = float(params[name])
            if value != int(value) or value < least:
                raise ValueError(f"{spec.id}: {name} must be a whole number, {least} or more")
        n = int(float(params[rule.nodes]))
        k = float(params[rule.connectivity])
        if not 0.0 <= k <= n - 1:
            raise ValueError(f"{spec.id}: {rule.connectivity} must lie between 0 and {rule.nodes} - 1 "
                             "(a node can receive at most one link from every other node)")
        if (int(float(params[rule.max_updates])) + 1) * n > MAX_TABLE:
            raise ValueError(f"{spec.id}: ({rule.max_updates} + 1) x {rule.nodes} must not exceed "
                             f"{MAX_TABLE} (every state of a run of updates is kept)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ActivityRewiringRule)
        return {"n": int(float(params[rule.nodes])), "k": float(params[rule.connectivity]),
                "max_updates": int(float(params[rule.max_updates])),
                "zero_sum": ZERO_SUM[rule.zero_sum], "flip": bool(rule.sign_noise)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("links per node", "mean of links per node so far", "frozen share of nodes")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = c["n"]
        rng = seed_state(np.uint64(state.seed))
        links = round(c["k"] * n)
        source, sign, degree = random_network(n, links, rng)
        track = np.zeros(5, np.int64)
        track[0] = links
        state.data.update(rng=rng, source=source, sign=sign, degree=degree, track=track,
                          history=np.empty((c["max_updates"] + 1, n), np.int8),
                          slots=np.empty(_table_size(c["max_updates"]), np.int64),
                          sum_k=0.0, found=0, frozen_sum=0.0)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        k = float(d["track"][0]) / c["n"]
        mean = d["sum_k"] / state.step if state.step else k
        return [k, mean, float(d["track"][4]) / c["n"] if state.step else float("nan")]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if int(d["degree"].max()) + 1 >= d["source"].shape[1] and d["source"].shape[1] < c["n"] - 1:
            width = min(c["n"] - 1, 2 * d["source"].shape[1])
            for name in ("source", "sign"):
                wider = np.zeros((c["n"], width), d[name].dtype)
                wider[:, : d[name].shape[1]] = d[name]
                d[name] = wider
        evolve(d["source"], d["sign"], d["degree"], c["zero_sum"], c["max_updates"], c["flip"],
               d["history"], d["slots"], d["rng"], d["track"])
        d["sum_k"] += float(d["track"][0]) / c["n"]
        d["found"] += int(d["track"][1])
        d["frozen_sum"] += float(d["track"][4]) / c["n"]
        state.time = float(state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        rows = np.asarray(state.rows, np.float64)
        steps = rows.shape[0] - 1
        late = rows[1 + steps // 2:, 0] if steps else rows[:, 0]
        return {"n_nodes": int(c["n"]), "n_steps": int(steps), "links": int(d["track"][0]),
                "links_per_node": float(d["track"][0]) / c["n"],
                "late_mean_links_per_node": float(late.mean()),
                "mean_frozen_share": float(d["frozen_sum"] / steps) if steps else float("nan"),
                "share_of_steps_with_attractor": float(d["found"] / steps) if steps else float("nan"),
                "most_incoming_links": int(d["degree"].max())}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"incoming links": state.data["degree"].copy()}

