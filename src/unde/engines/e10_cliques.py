"""Engine E10, k-clique communities (Palla, Derenyi, Farkas and Vicsek,
Nature 435 (2005) 814-818).

Executes :class:`~unde.spec.CliquePercolationRule` with no input
network.  The source works on three empirical networks; with no data to
hand, the engine plants overlapping communities in a weighted random
network, so the communities found can be scored against the ones put in.

Communities are found the way the source does it: list the maximal
cliques, keep those of at least k nodes, join two of them when they
share at least k - 1 nodes (the clique-clique overlap matrix), and take
the union of each connected group.  That is exactly the set of k-clique
communities; the verification tests check it against a literal
enumeration of k-cliques.

The threshold weight is lowered step by step, keeping a larger and
larger share f of the strongest links, until the largest community is
twice the size of the second, which is the source's criterion for being
just below the percolation point.  The statistics of the source's Table
1 and Fig. 4 are reported for that network.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from ..analytic_cliquepercolation import (
    community_degrees,
    community_memberships,
    shared_node_fraction,
)
from ..run.config import InitSpec, StopSpec
from ..spec import CliquePercolationRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("nodes", "communities", "size_exponent", "largest", "inside", "background", "k",
         "steps")


def clique_communities(graph: nx.Graph, k: int) -> list[frozenset[int]]:
    """The k-clique communities of ``graph`` through its maximal cliques and their
    overlap matrix.  Sorted by size, then by smallest member."""
    cliques = [frozenset(c) for c in nx.find_cliques(graph) if len(c) >= k]
    parent = list(range(len(cliques)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    members: dict[int, list[int]] = {}
    for idx, c in enumerate(cliques):
        for v in c:
            members.setdefault(v, []).append(idx)
    for idx, c in enumerate(cliques):
        seen: set[int] = set()
        for v in c:
            for other in members[v]:
                if other > idx and other not in seen:
                    seen.add(other)
                    if len(c & cliques[other]) >= k - 1:
                        a, b = find(idx), find(other)
                        if a != b:
                            parent[a] = b
    groups: dict[int, set[int]] = {}
    for idx, c in enumerate(cliques):
        groups.setdefault(find(idx), set()).update(c)
    return sorted((frozenset(g) for g in groups.values()), key=lambda g: (-len(g), min(g)))


class CliquePercolationEngine(SteppedEngine):
    """Engine E10 for k-clique communities (see the module docstring)."""

    code = "E10"
    default_max_steps = 10_000
    time_label = "Share of links kept"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: CliquePercolationRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, CliquePercolationRule)
        v = self._values(params, rule)
        for name in ("nodes", "communities", "largest", "k", "steps"):
            if v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number")
        if v["largest"] <= v["k"]:
            raise ValueError(f"{spec.id}: the largest planted community must exceed k")
        if v["largest"] > v["nodes"]:
            raise ValueError(f"{spec.id}: a community cannot be larger than the network")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        return {**v, "randomised": rule.randomised}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("communities", "largest community", "second largest community")

    def _plant(self, c: dict[str, Any], rng: np.random.Generator) -> tuple[nx.Graph, list[frozenset[int]]]:
        n, k = int(c["nodes"]), int(c["k"])
        lo, hi, tau = k + 1, int(c["largest"]), c["size_exponent"]
        # cumulative P(s) ~ s^-tau between lo and hi, drawn by inverting it
        u = rng.random(int(c["communities"]))
        sizes = np.floor(lo * (1.0 - u * (1.0 - (lo / (hi + 1.0)) ** tau)) ** (-1.0 / tau))
        sizes = np.clip(sizes, lo, hi).astype(int)
        planted = [frozenset(rng.choice(n, size=s, replace=False).tolist()) for s in sizes]
        weights: dict[tuple[int, int], float] = {}
        for group in planted:
            members = sorted(group)
            for i, a in enumerate(members):
                for b in members[i + 1:]:
                    if rng.random() < c["inside"]:
                        weights[a, b] = max(weights.get((a, b), 0.0), 0.3 + 0.7 * rng.random())
        n_bg = round(c["background"] * n / 2.0)
        for a, b in rng.integers(0, n, size=(n_bg, 2)):
            if a != b:
                key = (int(min(a, b)), int(max(a, b)))
                weights.setdefault(key, 0.6 * rng.random())
        g = nx.Graph()
        g.add_nodes_from(range(n))
        g.add_weighted_edges_from((a, b, w) for (a, b), w in weights.items())
        if c["randomised"]:
            g = self._rewire(g, rng)
        return g, planted

    @staticmethod
    def _rewire(g: nx.Graph, rng: np.random.Generator) -> nx.Graph:
        """Degree-preserving randomisation: double edge swaps, each link keeping its weight."""
        h = g.copy()
        m = h.number_of_edges()
        nx.double_edge_swap(h, nswap=10 * m, max_tries=200 * m, seed=int(rng.integers(2**31)))
        old = sorted((d["weight"] for _, _, d in g.edges(data=True)), reverse=True)
        order = rng.permutation(len(old))
        for (a, b), i in zip(h.edges(), order, strict=True):
            h[a][b]["weight"] = old[i]
        return h

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        g, planted = self._plant(c, rng)
        w = np.array(sorted((d["weight"] for _, _, d in g.edges(data=True)), reverse=True))
        state.data.update(rng=rng, graph=g, planted=planted, weights=w, found=[], kept=0.0,
                          history=[], chosen=-1,
                          threshold=float("inf"), kept_graph=nx.Graph())
        state.data["kept_graph"].add_nodes_from(range(int(c["nodes"])))

    def _row(self, state: SteppedState) -> list[float]:
        found = state.data["found"]
        sizes = [len(f) for f in found] + [0, 0]
        return [float(len(found)), float(sizes[0]), float(sizes[1])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        steps = int(c["steps"])
        share = (state.step + 1) / steps
        w = d["weights"]
        keep = max(1, round(share * w.size))
        threshold = float(w[keep - 1])
        h = nx.Graph()
        h.add_nodes_from(range(int(c["nodes"])))
        h.add_edges_from((a, b) for a, b, x in d["graph"].edges(data="weight") if x >= threshold)
        found = clique_communities(h, int(c["k"]))
        d["history"].append((found, h.number_of_edges() / max(w.size, 1), threshold, h))
        d.update(found=found, kept=d["history"][-1][1], threshold=threshold, kept_graph=h)
        state.time = d["kept"]
        if state.step + 1 < steps:
            return None
        self._choose(state)
        return "absorbed"

    @staticmethod
    def _ratio_reached(found: list[frozenset[int]]) -> bool:
        return len(found) == 1 or (len(found) >= 2 and len(found[0]) >= 2 * len(found[1]))

    def _choose(self, state: SteppedState) -> None:
        """Settle on the network of the source's criterion: the threshold at which the
        largest community becomes twice the second for good.  Early on, with only a
        handful of small communities, the ratio can pass two by chance and fall back;
        the criterion is meant for the onset of a giant community, so the step taken is
        the first from which the ratio stays at two or more as the threshold is lowered
        further."""
        d = state.data
        history = d["history"]
        chosen = len(history) - 1
        for i in range(len(history) - 1, -1, -1):
            if not self._ratio_reached(history[i][0]):
                break
            chosen = i
        found, kept, threshold, h = history[chosen]
        d.update(found=found, kept=kept, threshold=threshold, kept_graph=h, chosen=chosen)

    def _recovery(self, state: SteppedState) -> tuple[float, float, float]:
        """Mean best Jaccard index of each planted community among those found; and,
        for nodes planted in two or more communities, the share of their planted
        communities that are recovered (best match with a Jaccard index of a half or
        more) by a community containing the node -- for the communities found here
        and for a modularity partition of the same network (Clauset-Newman-Moore, the
        source's ref. 18), which can give each node only one community."""
        d = state.data
        found, planted = d["found"], d["planted"]
        if not found:
            return 0.0, 0.0, 0.0
        partition = [frozenset(q) for q in
                     nx.community.greedy_modularity_communities(d["kept_graph"])]

        def best(p: frozenset[int], pool: list[frozenset[int]]) -> tuple[float, frozenset[int]]:
            scores = [len(p & q) / len(p | q) for q in pool]
            i = int(np.argmax(scores))
            return scores[i], pool[i]

        cpm = [best(p, found) for p in planted]
        mod = [best(p, partition) for p in planted]
        n = int(state.compiled.data["nodes"])
        planted_m = community_memberships(n, planted)
        hit_cpm = hit_mod = total = 0
        for i, p in enumerate(planted):
            for v in p:
                if planted_m[v] < 2:
                    continue
                total += 1
                hit_cpm += cpm[i][0] >= 0.5 and v in cpm[i][1]
                hit_mod += mod[i][0] >= 0.5 and v in mod[i][1]
        d["recovery_modularity"] = float(np.mean([s for s, _ in mod]))
        return (float(np.mean([s for s, _ in cpm])), hit_cpm / total if total else 0.0,
                hit_mod / total if total else 0.0)

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        found = d["found"]
        n = int(c["nodes"])
        deg = community_degrees(found)
        net = nx.Graph()
        net.add_nodes_from(range(len(found)))
        for i in range(len(found)):
            for j in range(i + 1, len(found)):
                if found[i] & found[j]:
                    net.add_edge(i, j)
        memberships = community_memberships(n, found)
        recovery, overlap_cpm, overlap_mod = self._recovery(state)
        sizes = [len(f) for f in found] + [0, 0]
        return {
            "n_nodes": n, "n_links": d["graph"].number_of_edges(), "k": int(c["k"]),
            "f_star": float(d["kept"]), "w_star": float(d["threshold"]),
            "n_communities": len(found), "largest": sizes[0], "second_largest": sizes[1],
            "mean_community_degree": float(np.mean(deg)) if deg else 0.0,
            "community_clustering": float(nx.average_clustering(net)) if found else 0.0,
            "shared_fraction": shared_node_fraction(n, found),
            "max_membership": max(memberships) if memberships else 0,
            "overlapping_nodes": int(sum(m > 1 for m in memberships)),
            "n_planted": len(d["planted"]), "recovery": recovery,
            "overlap_recall": overlap_cpm, "overlap_recall_modularity": overlap_mod,
            "recovery_modularity": float(d.get("recovery_modularity", 0.0)),
            "chosen_step": int(d["chosen"]) + 1,
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        n = int(state.compiled.data["nodes"])
        return {"membership": np.asarray(community_memberships(n, state.data["found"]), float),
                "planted_membership": np.asarray(
                    community_memberships(n, state.data["planted"]), float)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        found = state.data["found"]
        return {"community_size": np.asarray([len(f) for f in found], float),
                "community_degree": np.asarray(community_degrees(found), float)}
