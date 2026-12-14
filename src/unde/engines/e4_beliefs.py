"""Engine E4, belief propagation on a tree of variables.

Executes :class:`~unde.spec.BeliefPropagationRule`.  The network must be a
tree.  On a directed network the links point from parent to child (every
node but one, the root, has exactly one incoming link); on an undirected
network the parameter ``root`` names the root and the links are directed
away from it.

Every node is a variable with n values.  The link into node B from its
parent A carries the n x n matrix M with M[i, j] = P(B = i | A = j) (columns
add up to 1).  Node B keeps

* lambda(B): the product, value by value, of the messages lambda_c(B) from
  its children c and of its evidence vector (all ones without evidence),
* pi(B) = normalised M pi_B(A), from the message pi_B(A) of its parent
  (the prior probabilities at the root),
* BEL(B) = normalised lambda(B) x pi(B),

and sends lambda_B(A) = M^T lambda(B) to its parent and, to each child c,
pi_c(B) = normalised pi(B) x evidence x (product of lambda_m(B) over the
other children m).  Evidence at a node is the message of a dummy child
("virtual evidence"); observing a value for certain is the vector with a
single 1.

A run starts from the equilibrium without evidence; the evidence then
arrives at the starting nodes.  ``schedule`` 'parallel': in every step all
nodes update at once from the messages of the step before.  'random': in
every step all nodes update once, one after another in a random order, each
seeing the messages already renewed.  The run ends with the first step that changes
no message (by more than rounding, 1e-12 relative).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.csgraph import breadth_first_order

from ..run.config import InitSpec, StopSpec
from ..spec import BeliefPropagationRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

SCHEDULES = ("parallel", "random")
MAX_STATES = 16
#: (nodes) x (values)^2 numbers are handled per step
MAX_WORK = 50_000_000
#: with the schedule 'random' nodes are updated one by one
MAX_NODES_RANDOM = 20_000
_TOL = 1e-9
_TINY = 1e-200
#: two messages closer than this (relatively) are the same message
_SAME = 1e-12


def tree_parents(graph: Any, root: int) -> Ints:
    """Parent of every node (-1 for the root) of a network that is a tree;
    raises ``ValueError`` if it is not one.  ``root`` is used on undirected
    networks only."""
    n = int(graph.n_nodes)
    indptr = np.asarray(graph.indptr, np.int64)
    indices = np.asarray(graph.indices, np.int64)
    parent = np.full(n, -1, np.int64)
    if graph.directed:
        if indices.size != n - 1:
            raise ValueError(f"a directed tree of {n} nodes has {n - 1} links; this network has {indices.size}")
        tails = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
        incoming = np.bincount(indices, minlength=n)
        if int(incoming.max(initial=0)) > 1:
            raise ValueError(f"node {int(np.argmax(incoming))} has more than one parent; only trees "
                             "(one parent per node) are implemented")
        parent[indices] = tails
        root = int(np.flatnonzero(incoming == 0)[0])
    else:
        if indices.size != 2 * (n - 1):
            raise ValueError(f"a tree of {n} nodes has {n - 1} links; this network has {indices.size // 2}")
    a = sp.csr_array((np.ones(indices.size), indices, indptr), shape=(n, n))
    order, pred = breadth_first_order(a, root, directed=bool(graph.directed), return_predecessors=True)
    if order.size != n:
        raise ValueError("the network is not connected (it must be one tree)")
    if not graph.directed:
        parent = np.asarray(pred, np.int64).copy()
        parent[root] = -1
    return parent


def depth_order(parent: Ints) -> tuple[Ints, Ints]:
    """Nodes ordered from the root downwards, and the depth of every node."""
    n = parent.size
    depth = np.full(n, -1, np.int64)
    children: list[list[int]] = [[] for _ in range(n)]
    root = -1
    for b in range(n):
        if parent[b] < 0:
            root = b
        else:
            children[int(parent[b])].append(b)
    order = [root]
    depth[root] = 0
    for a in order:
        for b in children[a]:
            depth[b] = depth[a] + 1
            order.append(b)
    return np.asarray(order, np.int64), depth


def _normalise(v: Floats) -> Floats:
    """Rows divided by their sums; rows that add up to 0 stay 0."""
    total = v.sum(axis=-1, keepdims=True)
    out: Floats = np.divide(v, total, out=np.zeros_like(v), where=total > 0.0)
    return out


def _others(product: Floats, message: Floats, factors: Callable[[], list[Floats]]) -> Floats:
    """``product`` without the factor ``message`` (value by value): by division
    where the factor is not 0, else by multiplying the other ``factors``."""
    if np.all(message != 0.0):
        out: Floats = product / message
        return out
    out = np.ones_like(product)
    for s in factors():
        out = out * s
    return out


def _rescued(message: Floats) -> Floats:
    """A lambda message whose largest entry has fallen below 1e-200 is scaled
    to largest entry 1 (lambda messages matter only up to a common factor)."""
    top = float(message.max())
    return message / top if 0.0 < top < _TINY else message


def _differs(new: Floats, old: Floats) -> Any:
    """Whether a message (the last axis) differs from the one already posted by
    more than rounding (:data:`_SAME`, relative to its larger entry); such a
    message is posted, any other is left as it is."""
    return np.any(np.abs(new - old) > _SAME * np.maximum(np.abs(new), np.abs(old)), axis=-1)


class Tree:
    """The messages on a tree and the update of its nodes."""

    def __init__(self, parent: Ints, matrices: Floats, prior: Floats) -> None:
        self.parent = parent
        self.n = int(parent.size)
        self.k = int(prior.size)
        #: matrices[b] is the matrix of the link into b (unused for the root)
        self.matrices = matrices
        self.prior = prior
        self.order, self.depth = depth_order(parent)
        self.root = int(self.order[0])
        self.nonroot = np.flatnonzero(parent >= 0)
        self.children: list[list[int]] = [[] for _ in range(self.n)]
        for b in self.nonroot:
            self.children[int(parent[b])].append(int(b))
        self.evidence = np.ones((self.n, self.k))
        #: lam_up[b]: message of b to its parent; pi_down[b]: message of its parent to b
        self.lam_up = np.ones((self.n, self.k))
        self.pi_down = np.zeros((self.n, self.k))
        self.pi_down[self.root] = prior
        # equilibrium without evidence: the priors passed down the tree
        pi = np.zeros((self.n, self.k))
        for b in self.order:
            pi[b] = prior if parent[b] < 0 else _normalise(matrices[b] @ self.pi_down[b])
            for c in self.children[int(b)]:
                self.pi_down[c] = pi[b]

    # ---- quantities held by the nodes ------------------------------------
    def lam(self) -> Floats:
        """lambda of every node: evidence x the messages of its children."""
        out = self.evidence.copy()
        np.multiply.at(out, self.parent[self.nonroot], self.lam_up[self.nonroot])
        return out

    def pi(self) -> Floats:
        """pi of every node."""
        out = np.einsum("bij,bj->bi", self.matrices, self.pi_down)
        out[self.root] = self.prior
        return _normalise(out)

    def beliefs(self) -> Floats:
        """BEL of every node (a row of zeros where the evidence is impossible)."""
        return _normalise(self.lam() * self.pi())

    def _factors(self, a: int, skip: int) -> list[Floats]:
        """The evidence of ``a`` and the messages of its children other than ``skip``."""
        return [self.evidence[a]] + [self.lam_up[m] for m in self.children[a] if m != skip]

    # ---- updates ---------------------------------------------------------
    def update_all(self) -> int:
        """All nodes at once, from the present messages.  Returns the number of
        messages that changed."""
        lam, pi = self.lam(), self.pi()
        new_up = np.einsum("bij,bi->bj", self.matrices, lam)
        new_up[self.root] = 1.0
        tiny = np.flatnonzero(new_up.max(axis=1) < _TINY)
        for b in tiny:
            new_up[b] = _rescued(new_up[b])
        new_down = self.pi_down.copy()
        for b in self.nonroot:
            a = int(self.parent[b])
            rest = _others(lam[a], self.lam_up[b], partial(self._factors, a, int(b)))
            new_down[b] = _normalise(pi[a] * rest)
        up, down = _differs(new_up, self.lam_up), _differs(new_down, self.pi_down)
        self.lam_up[up] = new_up[up]
        self.pi_down[down] = new_down[down]
        return int(up.sum() + down.sum())

    def update_node(self, b: int) -> int:
        """Node ``b`` alone: it reads the messages on its links and renews the
        messages it sends.  Returns the number of messages that changed."""
        lam = self.evidence[b].copy()
        for c in self.children[b]:
            lam = lam * self.lam_up[c]
        changed = 0
        if self.parent[b] >= 0:
            pi = _normalise(self.matrices[b] @ self.pi_down[b])
            up = _rescued(self.matrices[b].T @ lam)
            if _differs(up, self.lam_up[b]):
                self.lam_up[b] = up
                changed += 1
        else:
            pi = self.prior
        for c in self.children[b]:
            rest = _others(lam, self.lam_up[c], partial(self._factors, b, c))
            down = _normalise(pi * rest)
            if _differs(down, self.pi_down[c]):
                self.pi_down[c] = down
                changed += 1
        return changed


def link_matrices(spec_id: str, name: str, value: Any, k: int, parent: Ints) -> Floats:
    """The matrix of the link into every node, from the parameter: k x k
    numbers (one matrix for all links) or k x k numbers per link, the links
    taken in the order of their child nodes; row by row, entry [i][j] being
    P(child = i | parent = j)."""
    flat = np.atleast_1d(np.asarray(value, np.float64))
    n = parent.size
    links = n - 1
    if flat.size == k * k:
        one = flat.reshape(k, k)
        check = one[None]
        matrices = np.broadcast_to(one, (n, k, k)).copy()
    elif links > 0 and flat.size == k * k * links:
        check = flat.reshape(links, k, k)
        matrices = np.zeros((n, k, k))
        matrices[parent >= 0] = check
    else:
        raise ValueError(f"{spec_id}: {name} must hold {k} x {k} = {k * k} numbers (one matrix for all "
                         f"links) or {k * k} numbers for each of the {links} links")
    if np.any(check < 0.0) or np.any(np.abs(check.sum(axis=1) - 1.0) > _TOL):
        raise ValueError(f"{spec_id}: every column of {name} must be probabilities that add up to 1 "
                         "(entry [i][j] is the probability that the child has value i when the parent "
                         "has value j)")
    return matrices


class BeliefPropagationEngine(SteppedEngine):
    """Engine E4 for :class:`~unde.spec.BeliefPropagationRule` (see the module docstring)."""

    code = "E4"
    default_max_steps = 100_000
    time_label = "Step"
    substrate_kinds = ("static",)
    allow_directed = True
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, BeliefPropagationRule)
        if params[rule.schedule] not in SCHEDULES:
            raise ValueError(f"{spec.id}: {rule.schedule} must be one of {SCHEDULES}")
        prior = np.atleast_1d(np.asarray(params[rule.prior], np.float64))
        k = prior.size
        if not 2 <= k <= MAX_STATES:
            raise ValueError(f"{spec.id}: {rule.prior} must have between 2 and {MAX_STATES} entries, one "
                             "per value of a variable")
        if np.any(prior < 0.0) or abs(float(prior.sum()) - 1.0) > _TOL:
            raise ValueError(f"{spec.id}: {rule.prior} must be probabilities that add up to 1")
        evidence = np.atleast_1d(np.asarray(params[rule.evidence], np.float64))
        if evidence.size != k or np.any(evidence < 0.0) or not np.any(evidence > 0.0):
            raise ValueError(f"{spec.id}: {rule.evidence} must have {k} entries (one per value), none "
                             "negative and not all 0")
        matrix = np.atleast_1d(np.asarray(params[rule.link_matrix], np.float64))
        if matrix.size % (k * k) != 0:
            raise ValueError(f"{spec.id}: {rule.link_matrix} must hold {k} x {k} = {k * k} numbers, or "
                             "that many for each link")
        root = float(params[rule.root])
        if root != int(root) or root < 0:
            raise ValueError(f"{spec.id}: {rule.root} must be the number of a node (0, 1, 2, ...)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, BeliefPropagationRule)
        n = int(graph.n_nodes)
        prior = np.atleast_1d(np.asarray(params[rule.prior], np.float64))
        k = int(prior.size)
        if n < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        if n * k * k > MAX_WORK:
            raise ValueError(f"{spec.id}: nodes x values x values is {n * k * k}; at most {MAX_WORK}")
        schedule = str(params[rule.schedule])
        if schedule == "random" and n > MAX_NODES_RANDOM:
            raise ValueError(f"{spec.id}: at most {MAX_NODES_RANDOM} nodes with the schedule 'random'")
        root = int(float(params[rule.root]))
        if not graph.directed and root >= n:
            raise ValueError(f"{spec.id}: the root is node {root}, but the network has only the nodes "
                             f"0 to {n - 1}")
        try:
            parent = tree_parents(graph, root)
        except ValueError as exc:
            raise ValueError(f"{spec.id}: {exc}") from None
        matrices = link_matrices(spec.id, rule.link_matrix, params[rule.link_matrix], k, parent)
        order, depth = depth_order(parent)
        return {"n": n, "k": k, "parent": parent, "matrices": matrices, "prior": prior,
                "evidence": np.atleast_1d(np.asarray(params[rule.evidence], np.float64)),
                "schedule": schedule, "root": int(order[0]), "depth": depth}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("messages changed in the step", "nodes whose belief changed in the step",
                "largest change of a belief in the step")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        nodes = choose_nodes(init, c["n"], rng)
        tree = Tree(c["parent"], c["matrices"], c["prior"])
        before = tree.beliefs()
        tree.evidence[nodes] = c["evidence"]
        state.data.update(tree=tree, rng=rng, nodes=nodes, before=before, beliefs=tree.beliefs(),
                          row=[0.0, 0.0, 0.0], total=0, settled=False, activations=0, busy=0)
        # the evidence nodes fuse their evidence at once (their own belief changes at time 0)
        self._note(state, 0, before)

    @staticmethod
    def _note(state: SteppedState, changed: int, old: Floats) -> None:
        d = state.data
        new = d["tree"].beliefs()
        delta = np.abs(new - old).max(axis=1) if new.size else np.zeros(0)
        d["beliefs"] = new
        d["row"] = [float(changed), float(np.count_nonzero(delta > 0.0)), float(delta.max(initial=0.0))]

    def _row(self, state: SteppedState) -> list[float]:
        return list(state.data["row"])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if d["settled"]:
            return "absorbed"
        tree: Tree = d["tree"]
        old = d["beliefs"]
        if c["schedule"] == "parallel":
            changed = tree.update_all()
        else:
            changed = 0
            for b in d["rng"].permutation(c["n"]):
                changed += tree.update_node(int(b))
        d["activations"] += c["n"]
        d["total"] += changed
        self._note(state, changed, old)
        state.time = float(state.step + 1)
        if changed == 0:
            d["settled"] = True
            return "absorbed"
        d["busy"] += 1
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        beliefs: Floats = d["beliefs"]
        nodes: Ints = d["nodes"]
        moved = np.abs(beliefs - d["before"]).max(axis=1)
        out = {"n_nodes": int(c["n"]), "n_values": int(c["k"]), "root": int(c["root"]),
               "evidence_nodes": int(nodes.size),
               "first_evidence_node": int(nodes[0]) if nodes.size else -1,
               "depth_of_tree": int(c["depth"].max()),
               "steps_with_changes": int(d["busy"]), "converged": int(d["settled"]),
               "messages_changed": int(d["total"]), "node_updates": int(d["activations"]),
               "nodes_whose_belief_moved": int(np.count_nonzero(moved > 0.0)),
               "largest_belief_shift": float(moved.max(initial=0.0)),
               "impossible_evidence": int(np.any(beliefs.sum(axis=1) == 0.0))}
        for i in range(c["k"]):
            out[f"root_belief_{i}"] = float(beliefs[c["root"], i])
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        beliefs: Floats = d["beliefs"]
        out: dict[str, NDArray[Any]] = {f"belief_{i}": beliefs[:, i].copy() for i in range(c["k"])}
        out["most_likely_value"] = np.argmax(beliefs, axis=1).astype(np.float64)
        out["belief_shift"] = np.abs(beliefs - d["before"]).max(axis=1)
        out["has_evidence"] = np.isin(np.arange(c["n"]), d["nodes"]).astype(np.float64)
        return out


__all__ = ["SCHEDULES", "BeliefPropagationEngine", "Tree", "depth_order", "link_matrices", "tree_parents"]
