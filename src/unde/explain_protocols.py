"""Plain-language explanation of Push-Sum gossip (PM-294), block propagation
(PM-295) and path-vector routing on the stable paths problem (PM-299).
Hooked into :mod:`unde.explain`; each function returns ``None`` (or nothing)
for rules that are not this module's.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import analytic_protocols as results
from .spec import BlockPropagationRule, ModelSpec, PathVectorRule, PushSumRule

#: the hint for block propagation needs all distances; larger networks get the general statements
DISTANCE_LIMIT = 2000


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if isinstance(rule, PushSumRule):
        return [
            "Every node holds two numbers: a sum, which starts as the node's own value, and a "
            "weight, which starts as 1. Its estimate of the average of all values is its sum "
            "divided by its weight.",
            "In every round, all nodes at once split their sum and weight into shares and send "
            "them; afterwards each node's new sum and weight are the totals of what it received "
            "(what it sent to itself included).",
            "The setting 'mechanism' says how a node splits. 'uniform': half to itself and half to "
            "a node picked uniformly among all nodes, as if everybody could reach everybody; the "
            "links of the network are not used. 'neighbour': half to itself and half to one of its "
            "neighbours, picked uniformly. 'flooding': equal shares to itself and to each of its "
            "neighbours.",
            "With 'loss' above 0, each message to another node is lost with that probability; the "
            "sender notices and keeps the share, so nothing disappears.",
            "The total of all sums and the total of all weights never change. That is why the "
            "estimates can only converge to the true average.",
            "With 'Random value on every node' each node starts with a value drawn uniformly "
            "between 0 and 1. With chosen nodes those nodes start at 1 and all others at 0.",
            "Time counts rounds. A run ends by itself when all estimates agree to rounding; no "
            "time limit is needed.",
        ]
    if isinstance(rule, BlockPropagationRule):
        return [
            "All nodes keep a copy of a chain of blocks and start with the same last block, their "
            "head. Every node tries to find the next block.",
            "Blocks are found at random moments, on average one per 'block_interval' for the "
            "network as a whole; each time, a node picked uniformly is the finder. The new block "
            "is placed on top of the finder's head and becomes the finder's new head.",
            "A node that takes a new head sends the block to all its neighbours. It arrives "
            "'relay_delay' later.",
            "A node takes an arriving block as its head only if that block is higher in the chain "
            "than its current head; it then sends it on. A block that is not higher is ignored "
            "and not passed on.",
            "So while a new block is still travelling, a node that has not received it may find a "
            "second block at the same height. Then part of the network works on one block and "
            "part on the other, until someone finds a block on top of one of them and that longer "
            "chain reaches everybody.",
            "Time is continuous. A run has no natural end: set a time limit. One step of the "
            "display runs to the moment the next block is found.",
        ]
    if isinstance(rule, PathVectorRule):
        return [
            "Node 0 is the destination. Every other node has a list of permitted paths to it, "
            "ranked from most to least preferred. A node may also have no path at all.",
            "Nodes tell their neighbours which path they currently use. Messages on a link are "
            "delivered in the order in which they were sent, but may wait any length of time.",
            "One step: one node takes the oldest waiting message from one neighbour and remembers "
            "it as that neighbour's current path. Then it looks at what each neighbour last said: "
            "going to neighbour w and then along w's path gives a candidate path. Among the "
            "candidates that are on its list it takes the highest ranked one; if none is on the "
            "list it has no path.",
            "If the node's path changed, it sends the new path (or 'no path') to all its "
            "neighbours.",
            "At the start nobody but the destination has a path, and every node has one message "
            "on its way to each neighbour saying so.",
            "The setting 'schedule' says which waiting message is processed next: 'random' picks "
            "uniformly among the links that have messages waiting; 'round-robin' goes through the "
            "links in a fixed order.",
            "Time counts messages processed. A run ends by itself when no message is waiting: "
            "then every node uses its best available path. Some rankings never get there; the "
            "run then stops at the step limit. No time limit is needed.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if isinstance(rule, PushSumRule):
        return [
            "The largest relative error of an estimate: on a logarithmic axis it falls along a "
            "straight line, by a constant factor per round.",
            "The number of rounds until agreement, for networks of different sizes: with "
            "'uniform' it grows only with the logarithm of the size.",
            "The scalars total_sum and total_weight, which stay exactly what they were.",
            "'neighbour' and 'flooding' on a ring or a grid against a well-mixed network: they "
            "are as slow as a random walk is at spreading out over the network.",
            "The effect of 'loss': the estimates still reach the true average, only later.",
            "The node values 'sum' and 'weight': both keep changing, while their ratio settles.",
        ]
    if isinstance(rule, BlockPropagationRule):
        return [
            "Different blocks held as head: 1 when the network agrees, 2 or more while competing "
            "blocks coexist.",
            "The scalar fork_rate, the share of heights with more than one block, against "
            "predicted_fork_rate, the source's formula with the run's own mean_uninformed_time.",
            "The effect of the relay delay and of the block interval: the fork rate depends "
            "(nearly) only on the ratio of the time a block needs to reach the nodes to the block "
            "interval.",
            "The effect of the network: a hub connected to everybody shortens all paths and "
            "lowers the fork rate, as in the source's experiment.",
            "blocks_off_chain: blocks that were found but are not part of the longest chain; the "
            "work spent on them is wasted.",
        ]
    if isinstance(rule, PathVectorRule):
        return [
            "Messages waiting: it reaches 0 when the routing has settled. For 'bad-gadget' it "
            "never does.",
            "Path changes so far: keeps climbing while the nodes go round in circles.",
            "The scalar n_stable_assignments: how many settled states the rankings allow. "
            "'bad-gadget' has none, 'disagree' has two, the others one.",
            "'naughty-gadget': it has one stable assignment, yet it can cycle; with 'random' it "
            "settles after a while, with 'round-robin' it never does.",
            "'disagree' with different seeds: some runs settle after 10 messages, on one or the "
            "other of its two solutions; in the others the two nodes each took the direct path "
            "first and then keep swapping paths for ever, whatever the order of the messages.",
            "'bad-backup' against 'bad-gadget': they differ only by the link between nodes 0 and "
            "4; losing that link turns a network that settles into one that cannot.",
            "The node values 'path_rank' (1: the node got its most preferred path) and 'next_hop'.",
        ]
    return None


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the results of the sources say about the chosen parameters."""
    rule = spec.rule
    try:
        if isinstance(rule, PathVectorRule):
            return _path_hints(spec, rule, p)
        if getattr(graph, "kind", "none") != "static" or graph.n_nodes < 2:
            return []
        if isinstance(rule, PushSumRule):
            return _push_hints(rule, graph, p)
        if isinstance(rule, BlockPropagationRule):
            return _block_hints(rule, graph, p)
    except (ValueError, TypeError, KeyError):
        return []  # refused by the parameter check; nothing to say
    return []


def _parts(graph: Any) -> int:
    count, _ = connected_components(sp.csr_array(graph.to_scipy()), directed=False)
    return int(count)


def _push_hints(rule: PushSumRule, graph: Any, p: dict[str, Any]) -> list[str]:
    n = int(graph.n_nodes)
    mechanism = str(p[rule.mechanism])
    out = []
    if mechanism == "uniform":
        factor = results.push_sum_potential_factor(n)
        out.append(f"Uniform gossip among {n} nodes: the potential (the summed squared distance of "
                   f"the nodes' holdings from an even spread) shrinks by the factor {_fmt(factor)} "
                   "per round on average (Lemma 2.3 of the source, with its constant corrected), so the "
                   "error falls by about "
                   f"{_fmt(float(np.sqrt(factor)))} per round. The links of the network play no part.")
        if 0.0 < float(p[rule.loss]) < 1.0:
            slow = 2.0 / (1.0 - float(p[rule.loss])) ** 2
            out.append(f"With loss {_fmt(float(p[rule.loss]))} the source bounds the number of rounds "
                       f"by {_fmt(slow)} times the number without loss (Theorem 2.4); runs are "
                       "usually slowed much less than that.")
    else:
        parts = _parts(graph)
        if parts > 1:
            out.append(f"The network is in {parts} separate parts. With '{mechanism}' every part "
                       "converges to its own average, the estimates never all agree, and the run "
                       "stops at the step limit.")
        else:
            out.append(f"With '{mechanism}' sums and weights spread like a random walk on the "
                       "network: fast on well-mixed networks, slow on rings, chains and grids "
                       "(Sec. 2.3 of the source proves this for 'flooding').")
    return out


def _block_hints(rule: BlockPropagationRule, graph: Any, p: dict[str, Any]) -> list[str]:
    interval, delay = float(p[rule.block_interval]), float(p[rule.relay_delay])
    if _parts(graph) > 1:
        return ["The network is in separate parts: blocks cannot pass between them, and each part "
                "builds its own chain."]
    if graph.n_nodes > DISTANCE_LIMIT:
        return ["The chance of a fork per block is 1 − (1 − 1/block_interval)^U (Eq. 2 of the "
                "source), U being the relay delay times the mean number of links between two nodes."]
    waited = float(results.block_uninformed_time(graph, delay).mean())
    chance = results.block_fork_probability(interval, waited)
    return [f"A block needs on average {_fmt(waited)} to reach a node (the relay delay times the "
            "mean number of links between two nodes). By Eq. 2 of the source the chance that a "
            f"competing block is found meanwhile is about {_fmt(100 * chance)}% per block; expect "
            f"one fork in about {_fmt(1 / chance)} blocks, that is in a time of about "
            f"{_fmt(interval / chance)}."]


def _path_hints(spec: ModelSpec, rule: PathVectorRule, p: dict[str, Any]) -> list[str]:
    from .engines.e1_protocols import PathVectorEngine, peers_of, stable_assignments

    permitted = PathVectorEngine.instance(spec, p, rule)
    solutions = stable_assignments(permitted)
    size = f"{len(peers_of(permitted))} nodes (the destination included)"
    if solutions is None:
        return [f"The instance has {size}; it is too large to list its stable assignments."]
    if not solutions:
        return [f"The instance has {size} and no stable assignment: whatever the order of the "
                "messages, the protocol can never settle, and the run stops at the step limit."]
    shown = "; ".join(" ".join("(" + " ".join(map(str, path)) + ")" if path else "(none)"
                               for path in s.values()) for s in solutions[:3])
    if len(solutions) == 1:
        return [f"The instance has {size} and exactly one stable assignment: {shown}. If the "
                "protocol settles, it settles there; some instances can still cycle for a long "
                "time, or for ever under an unlucky order of messages."]
    return [f"The instance has {size} and {len(solutions)} stable assignments (for example: {shown}). "
            "Which one is reached, if any, depends on the order of the messages: the protocol can "
            "also keep cycling between them."]


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any], max_time: float | None) -> list[str]:
    """What stops a run of one of these models before it starts and is found
    only when the engine prepares the run (nodes without links for the
    'neighbour' mechanism), as sentences for the check an interface makes.  Empty for every other
    model."""
    if not isinstance(rule, (PushSumRule, BlockPropagationRule, PathVectorRule)):
        return []
    from .engines import engine_for
    from .engines.stepped import SteppedEngine

    engine = engine_for(spec.engine, rule)
    assert isinstance(engine, SteppedEngine)
    if getattr(graph, "kind", "none") not in engine.substrate_kinds:
        return []  # reported by the general check of the network
    if getattr(graph, "directed", False):
        return []  # reported by the general check of the network
    try:
        engine.check_params(spec, p, rule)
    except ValueError:
        return []  # reported by the general parameter check
    try:
        engine._check(spec, graph, p, rule)
    except ValueError as exc:
        return [str(exc).removeprefix(f"{spec.id}: ").capitalize() + "."]
    return []
