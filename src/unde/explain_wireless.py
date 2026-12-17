"""Plain-language explanation of backpressure scheduling (PM-157), unslotted
ALOHA random access (PM-281) and belief propagation on trees (PM-289).
Hooked into :mod:`unde.explain`; each function returns ``None`` (or nothing)
for rules that are not this module's.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic_wireless as results
from .spec import BackpressureRule, BeliefPropagationRule, ModelSpec, RandomAccessRule

_RULES = (BackpressureRule, RandomAccessRule, BeliefPropagationRule)


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if isinstance(rule, BackpressureRule):
        return [
            "Nodes hold packets in queues; links move them. Every packet is bound for one "
            "destination node and leaves the network when it gets there. A node keeps a separate "
            "queue for each destination.",
            "Time runs in slots. A link from node q to node h can move one packet per slot from q "
            "to h. On a network without directions every link works both ways.",
            "At the start of a slot every link is given a weight: for each destination, the number "
            "of packets waiting at its start q minus the number waiting at its end h (the whole "
            "queue at q if h is the destination), times the service probability. The link's weight "
            "is the largest of these, and that destination is the one it would serve.",
            "Then a set of links is chosen whose weights add up to the most, among the sets that "
            "are allowed to work together: with the constraint 'matching' no two chosen links may "
            "touch the same node (a radio can talk to one neighbour at a time); with 'none' any "
            "set is allowed. Links whose weight is not positive are never chosen.",
            "A chosen link is switched on only if the queue it serves holds more packets than "
            "there are links leaving its node; so a few packets always stay behind at each node.",
            "Each link that is on moves one packet of its destination's queue; the move succeeds "
            "with the service probability, otherwise the packet stays.",
            "Finally new packets arrive: at every source node and for every destination a random "
            "(Poisson) number with the given mean. The network starts empty.",
            "Nothing ends the process, so a run needs a time limit, counted in slots.",
        ]
    if isinstance(rule, RandomAccessRule):
        return [
            "Many users send packets to one receiver over one shared radio channel. There is no "
            "network and no coordination: nobody listens before sending and there are no time "
            "slots.",
            "Every active user produces new packets at random instants, at the message rate. All "
            "packets take the same time on the air, the packet duration.",
            "If two packets overlap in time, even partly, both are lost. A packet that overlaps no "
            "other is delivered.",
            "A lost packet is sent again after a random delay, anywhere between 0 and "
            "'retransmission_spread' packet durations after its end, and again if it is lost "
            "again, until it gets through.",
            "The channel utilization is the share of time filled by delivered packets; the channel "
            "traffic counts all packets sent, repeats included.",
            "Nothing ends the process, so a run needs a time limit, in seconds. One step of the "
            "run covers 1000 packet durations. If more than 20000 packets are waiting to be sent "
            "again, the channel has collapsed and the run stops with 'size-limit'.",
        ]
    if isinstance(rule, BeliefPropagationRule):
        return [
            "The network must be a tree. Every node is a variable that can take one of a few "
            "values; the number of values is the length of the prior.",
            "Links point from a parent to its children: on a directed network as drawn, on a "
            "network without directions away from the chosen root. A link carries a table that "
            "says how likely each value of the child is for each value of the parent. The root "
            "has prior probabilities for its values.",
            "The starting nodes receive evidence: a list that says how likely the observation is "
            "under each value of that node. A single 1 among zeros means the value was seen for "
            "certain.",
            "Every node keeps two summaries: what its parent's side of the tree says about its "
            "values, and what its children's side (and its own evidence) says. Its belief is the "
            "product of the two, scaled to add up to 1.",
            "A node updates by reading the messages on its links and writing new ones: to its "
            "parent, what its own subtree says about the parent's values; to each child, what "
            "everything except that child's subtree says about its own values. A message never "
            "returns information to the neighbour it came from.",
            "With the schedule 'parallel' all nodes update at once in every step; with 'random' "
            "they update one after another in a fresh random order every step.",
            "A run begins from the settled state without evidence and ends by itself with the "
            "first step in which no message changes. No time limit is needed.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if isinstance(rule, BackpressureRule):
        return [
            "Packets in the network: at a load the network can carry it levels off and "
            "fluctuates; above it, it grows without end. The scalar late_growth_per_slot is the "
            "growth over the second half of the run.",
            "No routes are given, yet packets find the destination: queues become long far from "
            "the destination and short near it, and packets flow down that slope. See the node "
            "value 'queue'.",
            "A standing stock of packets: every node keeps back as many packets as it has links, "
            "so even a quiet network is never empty.",
            "'matching' against 'none': with matchings at most half of the nodes can send in a "
            "slot, and the load the network can carry is much smaller.",
            "A service probability below 1 lowers the load that can be carried in proportion.",
            "Links switched on in the slot, and delivered_per_slot against the arrival rate times "
            "the number of sources.",
        ]
    if isinstance(rule, RandomAccessRule):
        return [
            "Channel utilization against channel traffic. At light load they are nearly equal; "
            "as the load grows, the traffic grows faster, because lost packets are sent again. "
            "The source's formula: utilization = traffic x exp(-2 x traffic).",
            "The largest utilization is 1/(2e), about 0.184, reached at traffic 0.5. Raise the "
            "number of users past that point and the run does not settle.",
            "Collapse: once many packets wait to be sent again, they collide with each other, "
            "the number waiting grows faster and faster, and the utilization falls towards 0.",
            "Close below the limit the channel can work for a long time and then collapse after "
            "an unlucky burst; shorter retransmission delays make that happen sooner.",
            "sent_per_delivered: the average number of times a packet has to be sent.",
            "late_utilization and late_traffic_formula (the formula applied to late_traffic): they "
            "agree while the channel is stable.",
        ]
    if isinstance(rule, BeliefPropagationRule):
        return [
            "The step in which each node's belief moves: the news of the evidence crosses one "
            "link per step, up towards the root and down into the other branches.",
            "The number of steps: with 'parallel' it is the number of links from the evidence to "
            "the farthest node, never more than the longest path in the tree.",
            "Messages changed: with one evidence node exactly one message per link changes, once. "
            "Nothing echoes back.",
            "belief_shift per node: evidence moves beliefs strongly nearby and less and less far "
            "away, the faster the weaker the links are.",
            "The final beliefs are the exact probabilities given all the evidence, and they are "
            "the same for 'parallel' and 'random'.",
            "Two evidence nodes: the beliefs between them combine both; give certain evidence (a "
            "single 1) to see a node fixed.",
        ]
    return None


def _fmt(x: float) -> str:
    return f"{x:.3g}"


def _backpressure_hints(rule: BackpressureRule, graph: Any, p: dict[str, Any]) -> list[str]:
    if getattr(graph, "kind", "none") != "static" or graph.n_nodes < 2:
        return []
    n = int(graph.n_nodes)
    destinations = np.atleast_1d(np.asarray(p[rule.destinations], float))
    sources = np.atleast_1d(np.asarray(p[rule.sources], float))
    n_sources = n if (sources.size == 1 and sources[0] == -1) else int(sources.size)
    rate, service = float(p[rule.arrival_rate]), float(p[rule.service_probability])
    if not service > 0.0:
        return []
    out = ["The source proves (Theorem 3.2) that this rule keeps the queues bounded for every "
           "arrival rate that any way of switching the links could handle, and (Theorem 4.1) that "
           "beyond those rates the number of packets grows without end under every rule."]
    if p[rule.constraint] == "matching":
        # packets for one destination all enter that node, one per slot at most
        nodes = np.arange(n) if n_sources == n else sources.astype(int)
        senders = int(np.count_nonzero(nodes != int(destinations[0])))
        load = results.backpressure_node_load(senders, rate, service)
        verdict = ("more than it can take: the queues must grow without end"
                   if load > 1.0 else "this node alone is not overloaded; nodes on the way may still be")
        out.append(f"With 'matching' a node can receive one packet per slot. About {senders} nodes "
                   f"send {_fmt(rate)} packets per slot each towards node {int(destinations[0])}; at "
                   f"service probability {_fmt(service)} that keeps it busy {_fmt(100 * load)} per "
                   f"cent of the time: {verdict}.")
    degrees = np.diff(np.asarray(graph.indptr))
    out.append(f"Every node holds back as many packets per destination as it has outgoing links: "
               f"expect up to about {int(degrees.sum()) * destinations.size} packets resting in the "
               "network even at light load.")
    return out


def _aloha_hints(rule: RandomAccessRule, p: dict[str, Any]) -> list[str]:
    users, rate, tau = float(p[rule.users]), float(p[rule.message_rate]), float(p[rule.packet_duration])
    spread = float(p[rule.retransmission_spread])
    if not (rate > 0.0 and tau > 0.0):
        return []
    offered = users * rate * tau
    capacity = results.aloha_capacity()
    k_max = results.aloha_max_users(rate, tau)
    out = [f"The users offer {_fmt(offered)} new packets per packet duration. The source's limit is "
           f"1/(2e) = {capacity:.3f}; with this message rate and packet duration that is "
           f"{int(k_max)} users."]
    if offered <= capacity:
        traffic = results.aloha_traffic(offered)
        out.append(f"Below the limit: the source's formula gives a channel traffic of {_fmt(traffic)} "
                   f"packets per packet duration, so a packet is sent {_fmt(traffic / offered)} times on "
                   "average. The source reports that simulations agree with the formula up to a "
                   "utilization of 0.15; closer to the limit the channel tends to collapse.")
    else:
        out.append("Above the limit: the channel cannot carry this load. Packets waiting to be sent "
                   "again pile up and the run ends with 'size-limit'.")
    if spread < 50.0:
        out.append(f"Retransmission delays of at most {_fmt(spread)} packet durations are short: "
                   "repeated packets meet each other again, the formula is less accurate and the "
                   "channel collapses at lower loads. The source's analysis assumes delays that are "
                   "large compared to the packet duration.")
    return out


def _belief_hints(rule: BeliefPropagationRule, graph: Any, p: dict[str, Any]) -> list[str]:
    if getattr(graph, "kind", "none") != "static" or graph.n_nodes < 1:
        return []
    from .engines.e4_beliefs import depth_order, tree_parents

    try:
        parent = tree_parents(graph, int(float(p[rule.root])))
    except ValueError:
        return []  # reported as a blocking error
    _order, depth = depth_order(parent)
    k = np.atleast_1d(np.asarray(p[rule.prior], float)).size
    return [f"The tree has {graph.n_nodes} variables with {k} values each; its root is node "
            f"{int(np.flatnonzero(parent < 0)[0])} and its deepest node is {int(depth.max())} links "
            "below the root.",
            "The source shows that the beliefs settle after a number of steps proportional to the "
            f"longest path in the tree (here at most {2 * int(depth.max())} links), and that they are "
            "then the exact probabilities given the evidence."]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the sources' results say about the chosen network and parameters."""
    rule = spec.rule
    try:
        if isinstance(rule, BackpressureRule):
            return _backpressure_hints(rule, graph, p)
        if isinstance(rule, RandomAccessRule):
            return _aloha_hints(rule, p)
        if isinstance(rule, BeliefPropagationRule):
            return _belief_hints(rule, graph, p)
    except (ValueError, TypeError, KeyError, IndexError):
        return []  # refused by the parameter check; nothing to say
    return []


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any], max_time: float | None) -> list[str]:
    """What stops a run of these models before it starts and is found only
    when the engine prepares the run (a network that is not a tree, a
    destination that is not a node, packets that cannot reach their
    destination), as sentences for the check an interface makes.  Empty for
    every other model."""
    if not isinstance(rule, _RULES):
        return []
    from .engines import engine_for
    from .engines.stepped import SteppedEngine

    engine = engine_for(spec.engine, rule)
    assert isinstance(engine, SteppedEngine)
    if getattr(graph, "kind", "none") not in engine.substrate_kinds:
        return []  # reported by the general check of the network
    try:
        engine.check_params(spec, p, rule)
    except ValueError:
        return []  # reported by the general parameter check
    try:
        engine._check(spec, graph, p, rule)
    except ValueError as exc:
        text = str(exc).removeprefix(f"{spec.id}: ")
        return [text[0].upper() + text[1:] + "."]
    return []
