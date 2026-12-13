"""Engine E1, two message-passing protocols, each with its own small engine.

* :class:`BlockPropagationEngine` executes
  :class:`~unde.spec.BlockPropagationRule`: blocks of a chain are found at
  random by the nodes and relayed over the links with a delay; two blocks at
  the same height coexist until a longer chain reaches every node.
* :class:`PathVectorEngine` executes :class:`~unde.spec.PathVectorRule`: the
  simple path vector protocol on an instance of the stable paths problem.

Block propagation, event by event.  Two kinds of event: a block is found
(Poisson process; the finder is a uniformly random node; the block extends
the finder's head; the finder takes it as head and sends it to its
neighbours), and a block arrives at a node (``relay_delay`` after it was
sent).  A node takes an arriving block as head only if it is higher than its
head, and then sends it on; otherwise nothing happens.  Arrivals at the same
instant are handled in the order in which they were sent.  One step of the
engine applies the block found at the current time, if any, and then handles
all arrivals up to the moment the next block is found (or up to the time
limit).

Path vector protocol.  See :class:`PathVectorEngine`.
"""

from __future__ import annotations

import heapq
from collections import deque
from itertools import pairwise, product
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import BlockPropagationRule, ModelSpec, PathVectorRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

Path = tuple[int, ...]


# ------------------------------------------------------- block propagation
class BlockPropagationEngine(SteppedEngine):
    """Engine E1 for :class:`~unde.spec.BlockPropagationRule` (see the module docstring).

    Kept per height h >= 1: the time the first block of that height was found,
    the number of blocks found at it, the number of nodes whose head has
    reached it and the total time those nodes took after the first block of
    the height was found (the time during which they could still find a
    competing block)."""

    code = "E1"
    default_max_steps = 1_000_000
    time_label = "Time"
    substrate_kinds = ("static",)
    needs_max_time = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, BlockPropagationRule)
        if not float(params[rule.block_interval]) > 1.0:
            raise ValueError(f"{spec.id}: {rule.block_interval} must be greater than 1")
        if not float(params[rule.relay_delay]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.relay_delay} must be greater than 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, BlockPropagationRule)
        n = int(graph.n_nodes)
        if n < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        a = sp.csr_array(graph.to_scipy())
        a.sort_indices()
        neighbours = [[int(j) for j in a.indices[a.indptr[i]:a.indptr[i + 1]] if int(j) != i]
                      for i in range(n)]
        return {"n": n, "neighbours": neighbours, "interval": float(params[rule.block_interval]),
                "delay": float(params[rule.relay_delay])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("height of the chain", "different blocks held as head",
                "nodes not on the most common head", "heights with competing blocks so far")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.data["n"]
        rng = generator(state.seed)
        state.data.update(
            rng=rng, head=np.zeros(n, np.int64), adopted=np.zeros(n, np.float64),
            parent=[-1], height=[0], finder=[-1], found=[0.0],     # block 0 is the common start
            first_time=[0.0], blocks_at=[1], reached=[n], waited=[0.0],
            queue=[], sent=0, pending=False,
            next_find=float(rng.exponential(state.compiled.data["interval"])),
            forked=0, complete=0, waited_complete=0.0)

    def _take(self, state: SteppedState, node: int, block: int, t: float) -> None:
        """``node`` takes ``block`` as its head at time ``t`` and sends it to its neighbours."""
        c, d = state.compiled.data, state.data
        old, new = d["height"][int(d["head"][node])], d["height"][block]
        for h in range(old + 1, new + 1):
            d["reached"][h] += 1
            d["waited"][h] += t - d["first_time"][h]
            if d["reached"][h] == c["n"]:
                d["complete"] += 1
                d["waited_complete"] += d["waited"][h] / c["n"]
        d["head"][node] = block
        d["adopted"][node] = t
        arrival = t + c["delay"]
        for j in c["neighbours"][node]:
            d["sent"] += 1
            heapq.heappush(d["queue"], (arrival, d["sent"], j, block))

    def _find(self, state: SteppedState, t: float) -> None:
        """A uniformly random node finds a block on top of its head at time ``t``."""
        c, d = state.compiled.data, state.data
        node = int(d["rng"].integers(0, c["n"]))
        h = d["height"][int(d["head"][node])] + 1
        block = len(d["parent"])
        d["parent"].append(int(d["head"][node]))
        d["height"].append(h)
        d["finder"].append(node)
        d["found"].append(t)
        if h == len(d["blocks_at"]):
            d["first_time"].append(t)
            d["blocks_at"].append(0)
            d["reached"].append(0)
            d["waited"].append(0.0)
        d["blocks_at"][h] += 1
        if d["blocks_at"][h] == 2:
            d["forked"] += 1
        self._take(state, node, block, t)

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if d["pending"]:
            self._find(state, state.time)
            d["pending"] = False
            d["next_find"] = state.time + float(d["rng"].exponential(c["interval"]))
        target = d["next_find"]
        d["pending"] = True
        if stop.max_time is not None and stop.max_time < target:
            target, d["pending"] = float(stop.max_time), False
        queue, height, head = d["queue"], d["height"], d["head"]
        while queue and queue[0][0] <= target:
            t, _, node, block = heapq.heappop(queue)
            if height[block] > height[int(head[node])]:
                self._take(state, node, block, t)
        state.time = target
        return "size-limit" if len(queue) > MAX_WAITING else None

    def _heads(self, state: SteppedState) -> tuple[int, int]:
        """Number of different heads, and number of nodes not on the most common one."""
        _, counts = np.unique(state.data["head"], return_counts=True)
        return int(counts.size), int(state.compiled.data["n"] - counts.max())

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        different, away = self._heads(state)
        return [float(len(d["blocks_at"]) - 1), float(different), float(away), float(d["forked"])]

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        chain = len(d["blocks_at"]) - 1
        blocks = len(d["parent"]) - 1
        different, away = self._heads(state)
        waited = d["waited_complete"] / d["complete"] if d["complete"] else float("nan")
        predicted = 1.0 - (1.0 - 1.0 / c["interval"]) ** waited if d["complete"] else float("nan")
        return {"n_nodes": int(c["n"]), "blocks_found": int(blocks), "chain_height": int(chain),
                "blocks_off_chain": int(blocks - chain), "forked_heights": int(d["forked"]),
                "fork_rate": d["forked"] / chain if chain else 0.0,
                "mean_uninformed_time": float(waited), "predicted_fork_rate": float(predicted),
                "heads_at_end": different, "nodes_off_common_head": away}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        height = np.asarray(d["height"], np.int64)
        return {"head_height": height[d["head"]], "head_block": d["head"].copy(),
                "time_head_taken": d["adopted"].copy()}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return 1


# ------------------------------------------------------------- path vector
#: the named instances of the stable paths problem: for every node other than
#: the origin 0 its permitted paths, most preferred first
INSTANCES: dict[str, dict[int, tuple[Path, ...]]] = {
    "shortest-1": {1: ((1, 0), (1, 3, 0)), 2: ((2, 0), (2, 1, 0)), 3: ((3, 0),),
                   4: ((4, 3, 0), (4, 2, 0))},
    "shortest-2": {1: ((1, 0), (1, 3, 0)), 2: ((2, 0), (2, 1, 0)), 3: ((3, 0),),
                   4: ((4, 2, 0), (4, 3, 0))},
    "good-gadget": {1: ((1, 3, 0), (1, 0)), 2: ((2, 1, 0), (2, 0)), 3: ((3, 0),),
                    4: ((4, 3, 0), (4, 2, 0))},
    "naughty-gadget": {1: ((1, 3, 0), (1, 0)), 2: ((2, 1, 0), (2, 0)), 3: ((3, 4, 2, 0), (3, 0)),
                       4: ((4, 3, 0), (4, 2, 0))},
    "bad-gadget": {1: ((1, 3, 0), (1, 0)), 2: ((2, 1, 0), (2, 0)), 3: ((3, 4, 2, 0), (3, 0)),
                   4: ((4, 2, 0), (4, 3, 0))},
    "disagree": {1: ((1, 2, 0), (1, 0)), 2: ((2, 1, 0), (2, 0))},
    "bad-backup": {1: ((1, 3, 0), (1, 0)), 2: ((2, 1, 0), (2, 0)), 3: ((3, 4, 2, 0), (3, 0)),
                   4: ((4, 0), (4, 2, 0), (4, 3, 0))},
}
SCHEDULES = ("random", "round-robin")
#: a run ends with "size-limit" when more messages than this are waiting (path
#: vector protocol) or more blocks than this are on their way (block propagation)
MAX_WAITING = 1_000_000
#: the stable assignments are counted by trying all assignments, up to this many
MAX_ASSIGNMENTS = 1_000_000
#: largest node number of a custom instance
MAX_NODE = 10_000


def parse_paths(flat: Any) -> dict[int, tuple[Path, ...]]:
    """A custom instance from a flat list of node numbers: permitted paths
    separated by -1, each from its first node to the origin 0, a node's paths
    in order of preference (most preferred first)."""
    values = np.asarray(flat, np.float64).ravel()
    if values.size == 0 or np.any(values != np.round(values)) or np.any(values < -1):
        raise ValueError("paths must be whole node numbers (0 or more) separated by -1")
    if values.max() > MAX_NODE:
        raise ValueError(f"node numbers in paths must be at most {MAX_NODE}")
    permitted: dict[int, list[Path]] = {}
    current: list[int] = []
    for v in [*values.astype(np.int64).tolist(), -1]:
        if v != -1:
            current.append(int(v))
            continue
        if not current:
            continue
        path = tuple(current)
        current = []
        if len(path) < 2 or path[-1] != 0:
            raise ValueError(f"the path {path} does not lead from another node to the origin 0")
        if len(set(path)) != len(path):
            raise ValueError(f"the path {path} visits a node twice")
        if path in permitted.setdefault(path[0], []):
            raise ValueError(f"the path {path} is listed twice")
        permitted[path[0]].append(path)
    if not permitted:
        raise ValueError("paths lists no path")
    nodes = sorted({v for paths in permitted.values() for p in paths for v in p})
    if nodes != list(range(len(nodes))):
        raise ValueError("the nodes of a custom instance must be numbered 0, 1, 2, ... without gaps")
    missing = [v for v in nodes if v != 0 and v not in permitted]
    if missing:
        raise ValueError(f"node {missing[0]} lies on a path but has no permitted path of its own")
    return {u: tuple(paths) for u, paths in sorted(permitted.items())}


def peers_of(permitted: dict[int, tuple[Path, ...]]) -> dict[int, tuple[int, ...]]:
    """The graph of an instance: two nodes are peers when a permitted path
    uses the link between them."""
    links: dict[int, set[int]] = {0: set()}
    for paths in permitted.values():
        for path in paths:
            for a, b in pairwise(path):
                links.setdefault(a, set()).add(b)
                links.setdefault(b, set()).add(a)
    return {u: tuple(sorted(w)) for u, w in sorted(links.items())}


def best_path(permitted: dict[int, tuple[Path, ...]], u: int, told: dict[int, Path]) -> Path:
    """best(u): the most preferred permitted path of ``u`` of the form
    (u w) P with P = ``told[w]`` the path of peer w (the empty tuple: w has no
    path); the empty path if there is none.  The origin's path is always (0)."""
    if u == 0:
        return (0,)
    choices = {(u, *p) for p in told.values() if p}
    for path in permitted[u]:
        if path in choices:
            return path
    return ()


def is_stable(permitted: dict[int, tuple[Path, ...]], assignment: dict[int, Path]) -> bool:
    """Whether a path assignment is stable: every node holds its best path
    given the paths its peers hold."""
    peers = peers_of(permitted)
    return all(assignment[u] == best_path(permitted, u, {w: assignment.get(w, (0,) if w == 0 else ())
                                                          for w in peers[u]})
               for u in permitted)


def stable_assignments(permitted: dict[int, tuple[Path, ...]]) -> list[dict[int, Path]] | None:
    """All stable path assignments of an instance, by trying every assignment;
    ``None`` when there are more than :data:`MAX_ASSIGNMENTS` to try."""
    nodes = sorted(permitted)
    total = 1
    for u in nodes:
        total *= len(permitted[u]) + 1
        if total > MAX_ASSIGNMENTS:
            return None
    out = []
    for combo in product(*[((), *permitted[u]) for u in nodes]):
        assignment = dict(zip(nodes, combo, strict=True))
        assignment[0] = (0,)
        if is_stable(permitted, assignment):
            out.append({u: assignment[u] for u in nodes})
    return out


class PathVectorEngine(SteppedEngine):
    """Engine E1 for :class:`~unde.spec.PathVectorRule`.

    State: for every node u its path rib(u); for every pair of peers the path
    rib-in(u <= w) that w last told u, and the queue of messages from w to u.
    The start is the state induced by the empty assignment: nobody but the
    origin has a path, nothing has been told, and every queue holds one
    message, the sender's path ((0) from the origin, the empty path from all
    others).  One step processes one message (see the rule).  The run ends
    ('absorbed') when every queue is empty."""

    code = "E1"
    default_max_steps = 100_000
    time_label = "Messages processed"
    substrate_kinds = ("none",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, PathVectorRule)
        if params[rule.schedule] not in SCHEDULES:
            raise ValueError(f"{spec.id}: {rule.schedule} must be one of {SCHEDULES}")
        self.instance(spec, params, rule)

    @staticmethod
    def instance(spec: ModelSpec, params: dict[str, Any], rule: PathVectorRule) -> dict[int, tuple[Path, ...]]:
        """The permitted paths, most preferred first, of the chosen instance."""
        name = str(params[rule.instance])
        if name in INSTANCES:
            return INSTANCES[name]
        if name != "custom":
            raise ValueError(f"{spec.id}: {rule.instance} must be one of {(*INSTANCES, 'custom')}")
        try:
            return parse_paths(params[rule.paths])
        except ValueError as err:
            raise ValueError(f"{spec.id}: {err}") from err

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, PathVectorRule)
        permitted = self.instance(spec, params, rule)
        peers = peers_of(permitted)
        links = [(w, u) for u in peers for w in peers[u]]          # message queues, w -> u
        solutions = stable_assignments(permitted)
        return {"permitted": permitted, "peers": peers, "links": links, "n": len(peers),
                "random": params[rule.schedule] == "random",
                "n_solutions": -1 if solutions is None else len(solutions)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("messages waiting", "nodes with a path to the origin", "path changes so far")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rib: dict[int, Path] = {u: () for u in c["peers"]}
        rib[0] = (0,)
        state.data.update(
            rng=generator(state.seed), rib=rib,
            rib_in={u: {w: () for w in c["peers"][u]} for u in c["peers"]},
            queues={(w, u): deque([rib[w]]) for (w, u) in c["links"]},
            waiting=len(c["links"]), changes=0, cursor=0)

    def _next_link(self, state: SteppedState) -> tuple[int, int]:
        c, d = state.compiled.data, state.data
        links = c["links"]
        if c["random"]:
            busy = [link for link in links if d["queues"][link]]
            return busy[int(d["rng"].integers(0, len(busy)))]  # type: ignore[no-any-return]
        for k in range(len(links)):
            link = links[(d["cursor"] + k) % len(links)]
            if d["queues"][link]:
                d["cursor"] = (d["cursor"] + k + 1) % len(links)
                return link  # type: ignore[no-any-return]
        raise RuntimeError("no message is waiting")

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if d["waiting"] == 0:
            return "absorbed"
        w, u = self._next_link(state)
        d["rib_in"][u][w] = d["queues"][w, u].popleft()
        d["waiting"] -= 1
        best = best_path(c["permitted"], u, d["rib_in"][u])
        if best != d["rib"][u]:
            d["rib"][u] = best
            d["changes"] += 1
            for v in c["peers"][u]:
                d["queues"][u, v].append(best)
            d["waiting"] += len(c["peers"][u])
        state.time = float(state.step + 1)
        if d["waiting"] == 0:
            return "absorbed"
        return "size-limit" if d["waiting"] > MAX_WAITING else None

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        routed = sum(1 for u, p in d["rib"].items() if u != 0 and p)
        return [float(d["waiting"]), float(routed), float(d["changes"])]

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        return {"n_nodes": int(c["n"]), "messages_processed": int(state.time),
                "messages_waiting": int(d["waiting"]), "path_changes": int(d["changes"]),
                "nodes_with_path": sum(1 for u, p in d["rib"].items() if u != 0 and p),
                "converged": int(d["waiting"] == 0),
                "assignment_is_stable": int(is_stable(c["permitted"], d["rib"])),
                "n_stable_assignments": int(c["n_solutions"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        n = c["n"]
        rank, hop, length = np.zeros(n, np.int64), np.full(n, -1, np.int64), np.zeros(n, np.int64)
        for u in range(1, n):
            path = d["rib"][u]
            if path:
                rank[u] = c["permitted"][u].index(path) + 1
                hop[u] = path[1]
                length[u] = len(path) - 1
        return {"path_rank": rank, "next_hop": hop, "path_length": length}


__all__ = ["INSTANCES", "MAX_ASSIGNMENTS", "MAX_WAITING", "SCHEDULES", "BlockPropagationEngine",
           "PathVectorEngine", "best_path", "is_stable", "parse_paths", "peers_of",
           "stable_assignments"]
