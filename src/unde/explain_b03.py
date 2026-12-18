"""Explanations for the models of batch B03 on engine E1.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b02`; each
function returns ``None`` (or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import (
    ApproximateMajorityRule,
    BroadcastStormRule,
    ChangRobertsRule,
    ColourRefinementRule,
    DeferredAcceptanceRule,
    DiffusingComputationRule,
    DirectedDiffusionRule,
    LamportClockRule,
    LinkReversalRule,
    LubyMISRule,
    ModelSpec,
    PeerSamplingRule,
    QuantumRepeaterRule,
    ResilientConsensusRule,
    SearchWalkRule,
    SelfishMiningRule,
    SnapshotRule,
    SpanningTreeRule,
    TokenRingRule,
)


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, TokenRingRule):
        n = _sym(spec, rule.machines_param)
        kinds = {"k-state": f"Each machine holds a number from 0 to K - 1 ({_sym(spec, rule.states_param)} "
                            "states). The bottom machine is privileged when its left neighbour (the top "
                            "machine) has the same number, and then adds 1 modulo K; any other machine is "
                            "privileged when its left neighbour differs, and then copies it.",
                 "three-state": "Each machine holds 0, 1 or 2. The bottom machine, the top machine and "
                                "the others each have their own privileges, which compare a machine with "
                                "its left and right neighbours (Dijkstra's third solution).",
                 "four-state": "Each machine holds two booleans, x and up (up is fixed true at the bottom "
                               "and false at the top). Privileges pass up the line and back down "
                               "(Dijkstra's second solution); bottom and top are not linked."}
        return [
            f"There is no given network: machines 0 to {n} sit on a ring, each seeing only its own state "
            "and its two neighbours'.",
            kinds[rule.machine],
            "At every move a daemon picks one of the privileges present, here at random, and that "
            "machine makes the move.",
            "Whatever the starting state, the ring ends up with exactly one privilege, which then "
            "travels round for ever: the system stabilizes itself.",
        ]
    if isinstance(rule, DiffusingComputationRule):
        env, mu, cap = (_sym(spec, x) for x in (rule.environment_param, rule.offspring_param, rule.cap_param))
        last = ("Each node remembers which predecessor sent its oldest unanswered message (its 'cornet') "
                "and signals that one last, only when it has nothing left outstanding (C = 1 and D = 0)."
                if rule.bookkeeping == "cornet" else
                "Each node may signal any predecessor it still owes a signal (a plain 'bag'); this can "
                "let the environment look finished too early.")
        return [
            f"Node {env} is the environment: it starts the computation by sending one message to each "
            "neighbour, and receives no messages itself.",
            f"Every message received makes its receiver send on average {mu} more messages to random "
            f"neighbours, up to {cap} messages in all.",
            "Every message must later be answered by a signal sent back along the same edge. A node "
            "may signal when it owes more than one signal, or owes one and is owed none (guard G).",
            last,
            "When the environment is owed nothing more, the whole computation has ended.",
        ]
    if isinstance(rule, SearchWalkRule):
        start = _sym(spec, rule.start_param)
        reach = ("its neighbours and their neighbours" if rule.scan == "second" else "its neighbours")
        move = ("It then moves to its best-connected neighbour that it has not visited yet; when every "
                "neighbour has been visited it moves to a random one, avoiding the node it just left."
                if rule.strategy == "degree" else
                "It then moves to a random neighbour, but not straight back to the node it just left "
                "unless there is no other choice.")
        return [
            f"A single query starts at node {start}.",
            f"At every node it reaches, it looks at {reach}; every node seen this way counts as found.",
            move,
            "The search ends once every node that can be reached has been found.",
        ]
    if isinstance(rule, DeferredAcceptanceRule):
        n, m, q = (_sym(spec, x) for x in (rule.applicants_param, rule.colleges_param, rule.quota_param))
        who = (f"{n} applicants and {m} colleges, each college with {q} places; everyone ranks everyone on "
               "the other side at random." if rule.preferences == "random" else
               "The men and women of a worked example from Gale and Shapley's paper, with their printed "
               "rankings.")
        if rule.proposers == "applicants":
            steps = ["At each stage, every applicant without a place on a waiting list applies to the next "
                     "college on their list.",
                     "Each college keeps its best applicants, up to its quota, on its waiting list and "
                     "rejects the rest (including anyone it held before who is now outranked)."]
        else:
            steps = ["At each stage, every college with places to fill bids for its next choices of "
                     "applicant.",
                     "Each applicant keeps only the best bid so far and turns the others down."]
        return [who, *steps,
                "When nobody is left to propose, everyone on a waiting list is admitted. The result is "
                "stable: no applicant and college would both rather be together."]
    if isinstance(rule, DirectedDiffusionRule):
        n, m = _sym(spec, rule.sources_param), _sym(spec, rule.sinks_param)
        ex, it = _sym(spec, rule.explore_param), _sym(spec, rule.interest_param)
        where = ("Sources sit on the left edge of a square grid and sinks on the right edge."
                 if rule.placement == "grid-edges" else "Sources and sinks sit on random nodes.")
        if rule.scheme == "omniscient":
            core = ["Every round each source sends its report along its quickest tree to all sinks, "
                    "worked out for free (an ideal that ignores the cost of finding routes)."]
        elif rule.scheme == "flooding":
            core = ["Every round each source floods its report to every node in the network."]
        else:
            core = [f"Every {it} rounds the sinks flood their interest, so each node learns which neighbours "
                    "want the data.",
                    f"Every {ex} rounds the reports go out to everyone who wants them (exploratory events); "
                    "each sink reinforces the neighbour whose copy arrived first, and so on back to a source.",
                    "In the other rounds reports travel only along reinforced links; routes not reinforced "
                    "again lapse."]
        dup = ("All sources report the same thing, so a node passes each report on only once."
               if rule.identical_events else "Each source reports something different.")
        return [f"{n} sources report one event each round to {m} sinks. {where}", *core, dup,
                "Each transmission costs one unit and each reception one unit."]
    if isinstance(rule, ApproximateMajorityRule):
        n, x0, y0, z = (_sym(spec, p) for p in (rule.agents_param, rule.x_param, rule.y_param,
                                                  rule.byzantine_param))
        return [
            f"{n} agents: {x0} prefer x, {y0} prefer y and the rest are undecided (blank); {z} extra "
            "Byzantine agents always push y.",
            "At each interaction a random agent (the initiator) meets another (the responder); only the "
            "responder can change.",
            "An x initiator turns an undecided responder to x and a y responder to undecided; a y "
            "initiator does the same the other way round. Undecided initiators change nothing.",
            "The run stops once all ordinary agents agree.",
        ]
    if isinstance(rule, BroadcastStormRule):
        n, size, w = (_sym(spec, p) for p in (rule.hosts_param, rule.map_param, rule.wait_param))
        p, c, dd, a = (_sym(spec, x) for x in (rule.probability_param, rule.counter_param,
                                               rule.distance_param, rule.coverage_param))
        decide = {
            "flooding": "Every host repeats the message (flooding).",
            "probabilistic": f"A host repeats the message with probability {p}.",
            "counter": f"A host gives up repeating once it has heard the message {c} times.",
            "distance": f"A host gives up once it has heard the message from a host closer than {dd} radii.",
            "location": f"A host gives up once the senders it has heard cover all but less than {a} of "
                        "its range.",
        }[rule.scheme]
        return [
            f"{n} hosts are scattered over a {size} x {size} map, measured in radio ranges; hosts within "
            "one range hear each other. They are scattered afresh for every broadcast.",
            "A random host broadcasts. A host hearing the message for the first time waits a random time "
            f"(up to {w} transmission times, and longer while a neighbour is transmitting) before "
            "repeating it.",
            decide,
        ]
    if isinstance(rule, PeerSamplingRule):
        n, c, h, s = (_sym(spec, p) for p in (rule.nodes_param, rule.view_param, rule.healer_param,
                                              rule.swapper_param))
        start = {"random": "Each node starts knowing a random set of others.",
                 "lattice": "The nodes start in a ring, each knowing its nearest ring neighbours.",
                 "growing": "The network starts with one node; new nodes join each cycle knowing only "
                            "that first node."}[rule.start]
        pick = ("a random node from its list" if rule.selection == "rand" else
                "the node whose entry is oldest in its list")
        swap = ("and gets the same back from it" if rule.propagation == "pushpull" else
                "(nothing comes back)")
        return [
            f"{n} nodes each keep a list of up to {c} other nodes, each entry with an age. {start}",
            f"Once per cycle every node contacts {pick}, sends it a fresh entry for itself and half of its "
            f"list {swap}.",
            f"Each node merges what it received, keeps the newest entry per node, then trims back to {c} "
            f"entries: first up to {h} of the oldest, then up to {s} of those it just sent, then at random.",
        ]
    if isinstance(rule, ResilientConsensusRule):
        f, k, drift = (_sym(spec, p) for p in (rule.trim_param, rule.adversaries_param, rule.drift_param))
        upd = (f"Each normal node lists its neighbours' values, throws away the {f} highest above its own "
               f"and the {f} lowest below its own (or all of them if there are fewer), and takes the "
               "average of its own value and the rest (W-MSR)."
               if rule.update == "wmsr" else
               "Each normal node takes the plain average of its own value and all its neighbours' values.")
        who = ("the best-connected nodes" if rule.placement == "top-degree" else "random nodes")
        act = (f"raise their value by {drift} every step" if rule.attack == "ramp" else
               "keep their starting value")
        return [
            "Every node starts with a value between 0 and 1.",
            f"{k} malicious nodes ({who}) send the same value to all neighbours and {act}.",
            upd,
        ]
    if isinstance(rule, ColourRefinementRule):
        s = _sym(spec, rule.split_param)
        steps = ["Every vertex starts with its given colour (or all the same colour)."]
        if rule.dimension == 1:
            steps.append("In each round a vertex's new colour is its old colour together with how many "
                         "neighbours it has of each colour.")
        else:
            steps.append("Every ordered pair of vertices starts with a colour saying whether they are equal "
                         "or joined and what colours they have. In each round a pair (u, v) takes a new "
                         "colour from its old one and, over every vertex g, the colours of (u, g) and (g, v).")
        steps += ["The run stops when a round splits no colour class: the stable colouring.",
                  f"If {s} > 0, vertices before {s} form one graph and the rest another; the two graphs "
                  "are told apart when their colour counts differ."]
        return steps
    if isinstance(rule, SpanningTreeRule):
        hello, age = _sym(spec, rule.hello_param), _sym(spec, rule.max_age_param)
        return [
            "Every bridge starts by claiming to be Root, with all its links waiting to forward "
            "(PRE-FORWARDING).",
            f"The Root sends a HELLO on each of its LANs every {hello} ticks; a HELLO crosses a LAN in one tick. "
            "It names the Root, the sender's distance to it and how old the news is.",
            "A bridge believes the lowest Root ID it hears, takes as distance one more than the best "
            "distance offered, and passes the news on to the LANs where it is the closest bridge to the "
            "Root (the Designated Bridge, lowest ID on ties).",
            f"News older than {age} ticks is thrown away, so a failed Root is forgotten.",
            "The link towards the Root and the Designated links forward data; the rest are blocked. Links "
            "start forwarding only after a delay of 3 MAX-AGE and stop after 2 MAX-AGE, so loops do not form "
            "while news spreads.",
        ]
    if isinstance(rule, ChangRobertsRule):
        n, m = _sym(spec, rule.processes_param), _sym(spec, rule.initiators_param)
        order = {"random": "in random order", "increasing": "increasing in the direction of travel",
                 "decreasing": "decreasing in the direction of travel"}[rule.order]
        steps = [f"{n} processes numbered 1 to {n} ({order}) sit on a one-way ring; a message crosses one "
                 "link per step.",
                 f"{m} processes start by sending their own number; a process that receives a message before "
                 "starting joins in and sends its own number too."]
        if rule.variant == "lelann":
            steps.append("Every number is passed all the way round (LeLann's method); the highest is elected "
                         "when its number comes back.")
        else:
            steps.append("A process passes on a number above its own and throws away one below; a process "
                         "whose own number comes back is the highest and is elected.")
        if rule.variant == "suppress":
            steps.append("A process that has already seen a higher number does not send its own.")
        if rule.variant == "voluntary":
            steps.append("A process reached before it started stays out and passes every message on.")
        return steps
    if isinstance(rule, LamportClockRule):
        if rule.mode == "logical":
            return [
                f"Each process has events at rate {_sym(spec, rule.rate_param)}: half are internal, half send a "
                "message to a random neighbour, which arrives after a random delay.",
                "A process adds one to its clock before every event (IR1).",
                "A message carries the sender's clock; the receiver first moves its clock past that "
                "timestamp (IR2), so anything that could have caused an event has a smaller clock value.",
            ]
        if rule.mode == "mutex":
            return [
                "All processes share one resource, first held by process 0; messages between two "
                "processes arrive in the order sent.",
                "To ask for it a process stamps a request with its logical clock, queues it and sends it "
                "to everyone, who queue it and acknowledge.",
                "A process gets the resource when its request is first in its queue by (timestamp, "
                "process number) and it has heard from everyone with a later timestamp.",
                "Releasing removes the request everywhere.",
            ]
        steps = [
            f"Every clock runs a little fast or slow (by less than {_sym(spec, rule.drift_param)}) and "
            "starts at a different reading.",
            f"Every {_sym(spec, rule.period_param)} time units each link carries a message stamped with the "
            "sender's clock; it arrives after the known minimum delay plus a small unknown part.",
        ]
        steps.append("The receiver sets its clock forward to the timestamp plus the minimum delay if it is "
                     "behind; clocks are never set back (IR2')." if rule.synchronise else
                     "Messages do not change the clocks (no synchronisation).")
        return steps
    if isinstance(rule, SnapshotRule):
        return [
            f"Every process starts with {_sym(spec, rule.money_param)} units of money and, at random times, sends "
            "part of its balance to a neighbour along a one-way channel"
            + (" (messages on a channel arrive in the order sent)." if rule.fifo else
               " (messages may overtake each other, which the source does not allow)."),
            f"Every {_sym(spec, rule.interval_param)} time units {_sym(spec, rule.initiators_param)} processes "
            "record their balance and send a marker down each outgoing channel before anything else.",
            "A process that gets a marker records its balance if it has not yet (that channel is then empty); "
            "otherwise it records the money that came in on that channel since its own recording.",
            "When every process has recorded and every channel has delivered its marker, the pieces form the "
            "snapshot.",
        ]
    if isinstance(rule, LubyMISRule):
        pick = {
            "A": "every remaining vertex draws a random number and is picked if its number is smaller than all "
                 "its remaining neighbours'",
            "B": "every remaining vertex tosses a coin that lands heads with chance 1/(2 x its degree); where two "
                 "neighbours both get heads the one of smaller degree is dropped",
            "C": "as B, but the coins come from one random point (x, y) of a small table that makes them pairwise "
                 "independent; a vertex of degree at least n/16 is picked alone",
            "D": "as C, but every point of the table is tried and the one deleting the most edges is used, so "
                 "nothing is random",
        }[rule.algorithm]
        return [
            f"In each phase {pick}.",
            "The picked vertices join the independent set; they and their neighbours leave the graph.",
            "Phases repeat until no vertex is left; the result is a maximal independent set.",
        ]
    if isinstance(rule, LinkReversalRule):
        dest = _sym(spec, rule.destination_param)
        if rule.start == "failure":
            start = (f"Nodes start numbered by their hop distance to the destination ({dest}), so every node "
                     f"has a route; then {_sym(spec, rule.failures_param)} links fail.")
        else:
            start = f"Nodes start with numbers in random order; node {dest} is the destination."
        act = ("raises its number above all its neighbours', reversing all its links"
               if rule.method == "full" else
               "raises its number just above its lowest neighbour's, reversing only the links to "
               "neighbours that have not reversed towards it since it last acted")
        when = "all such nodes act together" if rule.order == "synchronous" else "one such node acts per step"
        return [
            start,
            "Each link carries traffic from the higher-numbered node to the lower, so there are never loops.",
            f"A node (not next to the destination) with no link leading onward {act}; {when}.",
            "This repeats until every node has a route to the destination.",
        ]
    if isinstance(rule, QuantumRepeaterRule):
        L, n, f1 = _sym(spec, rule.segments_param), _sym(spec, rule.levels_param), _sym(spec, rule.fidelity_param)
        if not rule.purify:
            return [
                f"A channel is split into {L}^{n} segments, each holding an entangled pair of fidelity {f1}.",
                "All pairs are joined at once by entanglement swapping, with imperfect gates and measurements.",
                "Without purification the fidelity of the joined pair falls towards 1/4 exponentially.",
            ]
        return [
            f"A channel is split into {L}^{n} segments, each holding an entangled pair of fidelity {f1}.",
            f"At each level, {L} neighbouring pairs are joined by entanglement swapping, which lowers the fidelity.",
            f"Pairs are then purified two at a time (one is sacrificed) until the fidelity is back to {f1}; "
            "a failed purification is repeated with fresh pairs.",
            f"After {n} levels one pair spans the whole channel; the number of elementary pairs used grows "
            "only polynomially with the distance.",
        ]
    if isinstance(rule, SelfishMiningRule):
        a, g = _sym(spec, rule.power_param), _sym(spec, rule.tie_param)
        if rule.strategy == "honest":
            return [
                f"Each step one block is found, by a pool holding the share {a} of the mining power or by "
                "the honest miners.",
                "The pool publishes every block at once, so no block is wasted and the pool earns its share.",
            ]
        return [
            f"Each step one block is found, by a pool holding the share {a} of the mining power or by the "
            "honest miners.",
            "The pool keeps its blocks secret and publishes them only to overtake the public chain, so honest "
            "blocks go stale.",
            f"When two branches of length one compete, the share {g} of honest miners builds on the pool's.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, in words, or ``None``."""
    if isinstance(rule, TokenRingRule):
        return [
            "privileges: how many privileges (tokens) are present before each move; it falls to 1 and "
            "stays there.",
            "machine that moved: which machine the daemon chose; in the stable regime it walks round "
            "the ring.",
            "The scalars give the number of moves until the state became legitimate (exactly one "
            "privilege) for good.",
        ]
    if isinstance(rule, DiffusingComputationRule):
        return [
            "engaged nodes: nodes that owe or are owed a signal (the tree of the computation).",
            "messages and signals: how many have been sent so far; at the end they are equal.",
            "environment D: the signals the environment is still owed; it returns to 0 only once the "
            "computation has ended (Theorems 1 and 2 of Dijkstra and Scholten).",
            "The scalars say when the computation ended, when the environment became neutral, and "
            "whether it was ever neutral while the computation went on (never, with cornets).",
        ]
    if isinstance(rule, SearchWalkRule):
        return [
            "found nodes: how many nodes have been seen so far; on a power-law network it climbs very "
            "fast at first and then crawls (the last few nodes are hard to find).",
            "visited nodes: how many different nodes the query has stood on.",
            "The scalars give the average step at which a node is found (the search time), the step "
            "at which half the network had been found, and how many visits went to new (white), "
            "half-explored (gray) and fully explored (black) nodes.",
        ]
    if isinstance(rule, DeferredAcceptanceRule):
        return [
            "proposals and rejections this stage: they die away as the matching settles.",
            "applicants held: how many are on a waiting list (or holding a bid) so far.",
            "The scalars give the number of stages, the number of unstable pairs (always 0), and the "
            "average rank each side got (1 = first choice); the proposing side does better.",
        ]
    if isinstance(rule, DirectedDiffusionRule):
        return [
            "cost this round: transmissions plus receptions; spikes are interest floods and "
            "exploratory rounds.",
            "events delivered this round: sink-event pairs that arrived (drops show broken paths "
            "under node failures until the next exploratory round).",
            "reinforced links: the size of the routes in use.",
            "The scalars split the cost into data, interest, exploratory and reinforcement parts, and "
            "give the delivery ratio and the mean delay.",
        ]
    if isinstance(rule, ApproximateMajorityRule):
        return [
            "x, blank and y: the counts of each kind; time is in units of n interactions (parallel "
            "time).",
            "Undecided agents appear quickly where x and y clash, then get absorbed by the larger camp.",
            "The scalars give the time to consensus (about 3 ln n from an even split), the winner, and "
            "whether the initial majority won.",
        ]
    if isinstance(rule, BroadcastStormRule):
        return [
            "reachability: the share of reachable hosts that got the broadcast.",
            "saved rebroadcast: the share of hosts that got it without repeating it.",
            "latency: when the last repeat ended, in transmission times.",
            "Dense maps waste the most repeats under flooding; the schemes save most there.",
        ]
    if isinstance(rule, PeerSamplingRule):
        return [
            "indegree std and max indegree: how unevenly nodes are known; low and steady means the load "
            "is balanced.",
            "dead links (%): entries pointing at failed nodes; healing (H) clears them fast.",
            "The scalars give the clustering coefficient and average path length of the overlay "
            "(undirected), and how many live nodes are cut off from the largest cluster.",
        ]
    if isinstance(rule, ResilientConsensusRule):
        return [
            "normal max and normal min: the honest nodes' range; they close in on each other when "
            "consensus is reached.",
            "adversary mean: what the malicious nodes are pushing.",
            "The scalars report the final spread and how many steps the honest values spent outside "
            "their starting range (zero for W-MSR on a robust network).",
        ]
    if isinstance(rule, ColourRefinementRule):
        return [
            "colour classes: the number of colours in use; it grows every round until it stops.",
            "vertex colour classes: how many different vertex colours there are; when it equals the "
            "number of vertices every vertex is identified.",
            "The scalar 'distinguished' says whether two graphs given side by side were told apart.",
        ]
    if isinstance(rule, SpanningTreeRule):
        return [
            "bridges claiming root falls to one as the lowest ID becomes known.",
            "forwarding links climbs once the start-up delay ends; links in transition shows waiting links.",
            "loop is 1 in any tick where links carrying data form a cycle; it should stay 0.",
            "The scalars report the Root, when the tree was computed and settled, and whether the "
            "forwarding links form a tree over every LAN.",
        ]
    if isinstance(rule, ChangRobertsRule):
        return [
            "messages in transit: how many numbers are still travelling; it falls as lower numbers are "
            "thrown away, and reaches zero after the election.",
            "The scalar passes counts every send; for a random ring it is about n times the n-th harmonic "
            "number.",
        ]
    if isinstance(rule, LamportClockRule):
        if rule.mode == "physical":
            return [
                "clock skew: the gap between the fastest and slowest clock; it should drop below the skew "
                "bound d (2 kappa tau + xi) within tau d and stay there.",
            ]
        if rule.mode == "logical":
            return ["events and messages in transit grow; the event log holds every clock value."]
        return ["waiting requests and holders: never more than one holder at a time."]
    if isinstance(rule, SnapshotRule):
        return [
            "processes recorded climbs to the number of processes during each snapshot.",
            "The scalars check every snapshot: the recorded money must equal the money in the system "
            "(conservation_errors 0), and termination must be reported only when it is true.",
        ]
    if isinstance(rule, LubyMISRule):
        return [
            "edges left falls by a large fraction every phase, so few phases are needed even for big "
            "networks.",
            "independent set size grows to its final value; the scalars confirm the set is independent "
            "and maximal.",
        ]
    if isinstance(rule, LinkReversalRule):
        return [
            "nodes without a route falls to zero; nodes with no outgoing link are the ones about to act.",
            "The scalars count the reversals and confirm that nodes which kept a route never took part.",
        ]
    if isinstance(rule, QuantumRepeaterRule):
        return [
            "the fidelity after each connection, and how many purification steps bring it back.",
            "The scalars give the final fidelity and the log10 of the elementary pairs used; the events give "
            "the copies needed per level, with a sampled count.",
        ]
    if isinstance(rule, SelfishMiningRule):
        return [
            "the pool's share of the main chain against its share of the mining power, and the stale share.",
            "The scalars give the pool's revenue next to the source's formula and the threshold above which "
            "selfish mining pays; the events give the pool's lead after each block.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, params: dict[str, Any]) -> list[str]:
    """Remarks on particular parameter values."""
    out: list[str] = []
    rule = spec.rule
    if isinstance(rule, TokenRingRule) and rule.machine == "k-state":
        n, k = float(params[rule.machines_param]), float(params[rule.states_param])
        if k < n:
            out.append("The source needs K >= N (Note 1); with fewer states the ring may never "
                       "stabilize.")
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, params: dict[str, Any],
             max_time: float | None) -> list[str]:
    """Reasons a run cannot start, in words."""
    return []
