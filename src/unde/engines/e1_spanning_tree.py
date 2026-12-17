"""Engine E1, Perlman's spanning tree algorithm for bridges in an extended
LAN (R. Perlman, 'An algorithm for distributed computation of a spanning
tree in an extended LAN', SIGCOMM 1985, 44-53).

Executes :class:`~unde.spec.SpanningTreeRule` on a static undirected
network.  With ``lans`` = 0 every node is a bridge and every link a LAN
with two bridges on it; with ``lans`` = L > 0 nodes 0..L-1 are LANs and the
rest bridges, and each link attaches a bridge to a LAN (a bridge needs two
links).  A bridge's ID is its node number, or a random ranking with
``ids='random'``.

Time runs in ticks; a HELLO sent in one tick reaches the other bridges on
its LAN in the next (each copy lost with probability ``loss``).  As in the
source:

* A HELLO carries (Root ID, hops to the Root, sender ID, age).  A bridge
  keeps, per link, the HELLO of the Designated Bridge of that LAN: a
  received HELLO replaces the stored one when it is no worse in the order
  (Root ID, hops, sender ID) or comes from the same sender.  Stored
  information ages by one per tick and is discarded past MAX-AGE.
* A bridge's Root is the lowest ID it knows (its own included); its
  distance is one more than the hops on its link closest to the Root (the
  Root link, ties by sender ID and link); it is Designated Bridge on every
  link where its own claim beats the stored HELLO.
* The Root sends a HELLO on all its links every HELLO TIME; another bridge
  sends on the links where it is Designated Bridge when a HELLO arrives on
  its Root link, with that HELLO's age; a Designated Bridge also answers a
  worse HELLO on its LAN (at most once per HELLO TIME).
* The Root link and Designated links are brought to FORWARDING, the rest to
  BACKUP, through PRE-FORWARDING (3 MAX-AGE) and PRE-BACKUP (2 MAX-AGE), the
  source's simplest delay settings.  Every link starts in PRE-FORWARDING.

Data would cross links in FORWARDING and PRE-BACKUP; the run counts the
ticks in which those links hold a loop.  With ``fail`` > 0 the Root (the
lowest live ID) fails at that tick.  The run stops when, after any failure,
no link is in transition and nothing has changed for 2 MAX-AGE ticks
(counted from MAX-AGE after the failure at the earliest).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SpanningTreeRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

BACKUP, PRE_FWD, FWD, PRE_BK = 0, 1, 2, 3


def _find(parent: list[int], x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def forest_check(n_nodes: int, edges: list[tuple[int, int]]) -> tuple[bool, int]:
    """(has a cycle, number of components) of a graph given by its edges."""
    parent = list(range(n_nodes))
    cycle = False
    comps = n_nodes
    for a, b in edges:
        ra, rb = _find(parent, a), _find(parent, b)
        if ra == rb:
            cycle = True
        else:
            parent[ra] = rb
            comps -= 1
    return cycle, comps


class SpanningTreeEngine(SteppedEngine):
    """Engine E1 for the spanning tree algorithm (see the module docstring)."""

    code = "E1"
    default_max_steps = 2_000
    substrate_kinds = ("static",)
    time_label = "Tick"
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SpanningTreeRule)
        for name, low in ((rule.lans_param, 0), (rule.hello_param, 1), (rule.max_age_param, 1),
                          (rule.fail_param, 0)):
            x = float(params[name])
            if x != int(x) or x < low:
                raise ValueError(f"{spec.id}: {name} must be a whole number, at least {low}")
        if not 0.0 <= float(params[rule.loss_param]) < 1.0:
            raise ValueError(f"{spec.id}: {rule.loss_param} must be in [0, 1)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SpanningTreeRule)
        n = graph.n_nodes
        n_lans = int(float(params[rule.lans_param]))
        ptr, idx = np.asarray(graph.indptr, np.int64), np.asarray(graph.indices, np.int64)
        pairs = sorted({(min(u, int(v)), max(u, int(v))) for u in range(n) for v in idx[ptr[u]:ptr[u + 1]]
                        if u != int(v)})
        if n_lans == 0:
            bridges = list(range(n))
            lan_ports = [[a, b] for a, b in pairs]  # LAN e holds the two bridges of link e
            lan_node = [-1] * len(pairs)
        else:
            if n_lans >= n:
                raise ValueError(f"{spec.id}: the LANs must leave some bridges")
            bridges = list(range(n_lans, n))
            lan_ports = [[] for _ in range(n_lans)]
            for a, b in pairs:
                if (a < n_lans) == (b < n_lans):
                    raise ValueError(f"{spec.id}: every link must join a LAN (node < {n_lans}) to a bridge")
                lan_ports[a].append(b)
            lan_node = list(range(n_lans))
        index = {v: k for k, v in enumerate(bridges)}
        port_bridge: list[int] = []
        port_lan: list[int] = []
        for lan, members in enumerate(lan_ports):
            for v in members:
                port_bridge.append(index[v])
                port_lan.append(lan)
        n_b = len(bridges)
        ports_of: list[list[int]] = [[] for _ in range(n_b)]
        for p, b in enumerate(port_bridge):
            ports_of[b].append(p)
        ports_on: list[list[int]] = [[] for _ in lan_ports]
        for p, lan in enumerate(port_lan):
            ports_on[lan].append(p)
        max_age = int(float(params[rule.max_age_param]))
        return {"n": n, "bridges": bridges, "n_lans": len(lan_ports), "lan_node": lan_node,
                "port_bridge": port_bridge, "port_lan": port_lan, "ports_of": ports_of, "ports_on": ports_on,
                "hello": int(float(params[rule.hello_param])), "max_age": max_age,
                "loss": float(params[rule.loss_param]), "fail": int(float(params[rule.fail_param])),
                "pre_fwd": 3 * max_age, "pre_bk": 2 * max_age, "ids": rule.ids, "lans_given": n_lans > 0}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("forwarding links", "links in transition", "bridges claiming root", "loop")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 527])))
        n_b, n_p = len(c["bridges"]), len(c["port_bridge"])
        ids = (np.arange(n_b) if c["ids"] == "index" else rng.permutation(n_b)).tolist()
        d = state.data
        d.update(rng=rng, ids=ids, alive=[True] * n_b,
                 s_root=[-1] * n_p, s_hops=[0] * n_p, s_tx=[-1] * n_p, s_age=[0] * n_p,
                 st=[PRE_FWD] * n_p, timer=[c["pre_fwd"]] * n_p, last_resp=[-10 ** 9] * n_p,
                 root=list(ids), dist=[0] * n_b, rport=[-1] * n_b, desig=[True] * n_p,
                 outbox=[], hellos=0, sent_at=[], last_change=0, last_state=0, loop_ticks=0,
                 loop=False, failed=-1)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        live = [p for p, b in enumerate(state.compiled.data["port_bridge"]) if d["alive"][b]]
        claim = sum(1 for b, r in enumerate(d["root"]) if d["alive"][b] and r == d["ids"][b])
        return [float(sum(d["st"][p] == FWD for p in live)),
                float(sum(d["st"][p] in (PRE_FWD, PRE_BK) for p in live)), float(claim), float(d["loop"])]

    def _key(self, d: dict[str, Any], p: int) -> tuple[int, int, int]:
        return (d["s_root"][p], d["s_hops"][p], d["ids"][d["s_tx"][p]])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        t = state.step
        ids, alive, pb = d["ids"], d["alive"], c["port_bridge"]
        n_b, n_p = len(ids), len(pb)
        if c["fail"] > 0 and t == c["fail"]:
            live = [b for b in range(n_b) if alive[b]]
            victim = min(live, key=lambda b: ids[b])
            alive[victim] = False
            d["failed"] = victim
            d["outbox"] = [m for m in d["outbox"] if m[1] != victim]
        # 1. deliver last tick's HELLOs
        refreshed = [False] * n_p
        respond = [False] * n_p
        rng, loss = d["rng"], c["loss"]
        for lan, s, root, hops, age in d["outbox"]:
            for p in c["ports_on"][lan]:
                b = pb[p]
                if b == s or not alive[b] or (loss > 0 and rng.random() < loss):
                    continue
                m = (root, hops, ids[s])
                if d["s_tx"][p] < 0 or m <= self._key(d, p) or d["s_tx"][p] == s:
                    d["s_root"][p], d["s_hops"][p], d["s_tx"][p], d["s_age"][p] = root, hops, s, age
                    refreshed[p] = True
                elif d["desig"][p]:
                    respond[p] = True
        d["outbox"] = []
        # 2. age stored information
        for p in range(n_p):
            if d["s_tx"][p] >= 0 and not refreshed[p]:
                d["s_age"][p] += 1
                if d["s_age"][p] > c["max_age"]:
                    d["s_tx"][p] = -1
        # 3. Root, distance, Root link and Designated links
        changed = False
        for b in range(n_b):
            if not alive[b]:
                continue
            best = (ids[b], -1, -1, -1)
            for p in c["ports_of"][b]:
                if d["s_tx"][p] >= 0:
                    k = (*self._key(d, p), p)
                    if k < best:
                        best = k
            root, rport = best[0], best[3]
            dist = 0 if rport < 0 else best[1] + 1
            if (root, dist, rport) != (d["root"][b], d["dist"][b], d["rport"][b]):
                changed = True
            d["root"][b], d["dist"][b], d["rport"][b] = root, dist, rport
            own = (root, dist, ids[b])
            for p in c["ports_of"][b]:
                des = p != rport and (d["s_tx"][p] < 0 or own < self._key(d, p))
                if des != d["desig"][p]:
                    changed = True
                d["desig"][p] = des
        if changed:
            d["last_change"] = t + 1
        # 4. link states
        st, timer = d["st"], d["timer"]
        moved = False
        for p in range(n_p):
            b = pb[p]
            if not alive[b]:
                continue
            old = st[p]
            if st[p] in (PRE_FWD, PRE_BK):
                timer[p] -= 1
                if timer[p] <= 0:
                    st[p] = FWD if st[p] == PRE_FWD else BACKUP
            if p == d["rport"][b] or d["desig"][p]:
                if st[p] == PRE_BK:
                    st[p] = FWD
                elif st[p] == BACKUP:
                    st[p], timer[p] = PRE_FWD, c["pre_fwd"]
            elif st[p] == PRE_FWD:
                st[p] = BACKUP
            elif st[p] == FWD:
                st[p], timer[p] = PRE_BK, c["pre_bk"]
            moved = moved or st[p] != old
        if moved:
            d["last_state"] = t + 1
        # 5. send HELLOs
        out = d["outbox"]
        sent = 0
        for b in range(n_b):
            if not alive[b]:
                continue
            is_root = d["root"][b] == ids[b]
            rp = d["rport"][b]
            relay = (is_root and t % c["hello"] == 0) or (not is_root and rp >= 0 and refreshed[rp])
            age = 0 if is_root else d["s_age"][rp]
            for p in c["ports_of"][b]:
                if not (is_root or d["desig"][p]):
                    continue
                if relay or (respond[p] and t - d["last_resp"][p] >= c["hello"]):
                    if not relay:
                        d["last_resp"][p] = t
                    out.append((c["port_lan"][p], b, d["root"][b], d["dist"][b], age))
                    sent += int(sum(alive[pb[q]] for q in c["ports_on"][c["port_lan"][p]]) >= 2)
        d["hellos"] += sent
        d["sent_at"].append(sent)
        # 6. loops among links that carry data
        n_lan = c["n_lans"]
        edges = [(pb[p], n_b + c["port_lan"][p]) for p in range(n_p) if alive[pb[p]] and st[p] in (FWD, PRE_BK)]
        d["loop"] = forest_check(n_b + n_lan, edges)[0]
        d["loop_ticks"] += int(d["loop"])
        state.time = float(t + 1)
        window = 2 * c["max_age"]
        if ((c["fail"] == 0 or t >= c["fail"]) and not any(st[p] in (PRE_FWD, PRE_BK) for p in range(n_p)
                                                           if alive[pb[p]])
                and t + 1 - max(d["last_change"], d["last_state"], c["fail"] + c["max_age"]) >= window):
            return "absorbed"
        return None

    def _component(self, state: SteppedState) -> tuple[int, set[int]]:
        """The live Root (lowest live ID) and the bridges (0..B-1) and LANs
        (B + LAN number) physically joined to it."""
        c, d = state.compiled.data, state.data
        pb, n_b = c["port_bridge"], len(d["ids"])
        root = min((b for b in range(n_b) if d["alive"][b]), key=lambda b: d["ids"][b])
        n_all = n_b + c["n_lans"]
        parent = list(range(n_all))
        for p in range(len(pb)):
            if d["alive"][pb[p]]:
                parent[_find(parent, pb[p])] = _find(parent, n_b + c["port_lan"][p])
        r = _find(parent, root)
        return root, {v for v in range(n_all) if _find(parent, v) == r}

    def _tree(self, state: SteppedState) -> bool:
        """Do the FORWARDING links form a tree joining every LAN that a live
        bridge can reach from the Root?"""
        c, d = state.compiled.data, state.data
        pb, n_b = c["port_bridge"], len(d["ids"])
        live = [p for p in range(len(pb)) if d["alive"][pb[p]]]
        n_all = n_b + c["n_lans"]
        root, cset = self._component(state)
        fwd = [(pb[p], n_b + c["port_lan"][p]) for p in live if d["st"][p] == FWD and pb[p] in cset]
        cycle, comps = forest_check(n_all, fwd)
        used = {v for e in fwd for v in e} | {root}
        return not cycle and used == cset and comps == n_all - len(cset) + 1

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        root, comp = self._component(state)
        window = min(len(d["sent_at"]), 2 * c["max_age"])
        recent = sum(d["sent_at"][-window:]) if window else 0
        lans_live = sum(1 for lan in range(c["n_lans"])
                        if sum(d["alive"][c["port_bridge"][p]] for p in c["ports_on"][lan]) >= 2)
        rate = recent * c["hello"] / (window * lans_live) if window and lans_live else 0.0
        return {"root": c["bridges"][root], "root_id": int(d["ids"][root]),
                "agreed_root": all(d["root"][b] == d["ids"][root] for b in comp if b < len(d["ids"])),
                "computed_tick": int(d["last_change"]), "settled_tick": int(d["last_state"]),
                "loop_ticks": int(d["loop_ticks"]), "hellos": int(d["hellos"]),
                "hellos_per_lan_per_hello_time": float(rate), "tree": self._tree(state),
                "failed": c["bridges"][d["failed"]] if d["failed"] >= 0 else -1}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        pb = c["port_bridge"]
        if c["lans_given"]:
            lan = [c["lan_node"][x] for x in c["port_lan"]]
        else:  # the LAN of a link is named by the bridge at its other end
            lan = [c["bridges"][next(pb[q] for q in c["ports_on"][x] if q != p)] for p, x in enumerate(c["port_lan"])]
        return {"port_bridge": np.asarray([c["bridges"][b] for b in pb], np.int64),
                "port_lan": np.asarray(lan, np.int64),
                "port_state": np.asarray(d["st"], np.int64),
                "port_designated": np.asarray(d["desig"], np.bool_)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        dist = np.full(c["n"], -1, np.int64)
        bid = np.full(c["n"], -1, np.int64)
        for k, v in enumerate(c["bridges"]):
            if d["alive"][k]:
                dist[v] = d["dist"][k]
            bid[v] = d["ids"][k]
        return {"distance": dist, "bridge_id": bid}
