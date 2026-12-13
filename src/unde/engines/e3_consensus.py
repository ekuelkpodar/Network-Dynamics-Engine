"""Engine E3, averaging and consensus: one real number (or two) per node,
changed by weighted averages over the links.

Three kinds of rule, each with its own small engine; all share the engine code
E3 with the linear operator engine, and :func:`unde.engines.engine_for` picks
the implementation from the kind of rule.

* :class:`GossipAveragingEngine` executes
  :class:`~unde.spec.GossipAveragingRule`: at every clock tick a random node
  and one node it contacts replace their values by the mean of the two.
* :class:`ConsensusSubgradientEngine` executes
  :class:`~unde.spec.ConsensusSubgradientRule`: every node averages its
  estimate with its neighbours' and steps against a subgradient of its own
  cost.
* :class:`ExpressedPrivateEngine` executes
  :class:`~unde.spec.ExpressedPrivateRule`: a private and an expressed opinion
  per node, the first moved by the neighbours' expressed opinions, the second
  pulled towards a public opinion.

The start.  All three read one number per node from the initial condition
(:func:`initial_values`): ``random-values`` draws them uniformly on [0, 1],
``values`` gives them, and ``random`` or ``nodes`` put 1 on the chosen nodes
and 0 elsewhere.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import (
    ConsensusSubgradientRule,
    ExpressedPrivateRule,
    GossipAveragingRule,
    ModelSpec,
)
from .base import Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

Floats = NDArray[np.float64]

#: a gossip run ends when (largest - smallest value) <= TOL x the largest initial magnitude
TOL = 1e-12
#: an opinion run ends when no opinion moves by more than this x the largest initial magnitude
SETTLED = 1e-13
#: largest network for which the second eigenvalue of the mean gossip matrix is computed
SPECTRUM_LIMIT = 1000
CONTACTS = ("natural", "max-degree", "metropolis")
PUBLIC = ("local", "local-weighted", "global")


def initial_values(init: InitSpec, n: int, rng: np.random.Generator) -> Floats:
    """One number per node from an initial condition (see the module docstring)."""
    if init.mode == "values":
        x = np.asarray(init.values if init.values is not None else [], np.float64)
        if x.ndim != 1 or x.size != n:
            raise ValueError(f"init mode 'values' needs one value per node ({n})")
        if not np.all(np.isfinite(x)):
            raise ValueError("initial values must be finite numbers")
        return x.copy()
    if init.mode == "random-values":
        return rng.random(n)
    x = np.zeros(n)
    x[choose_nodes(init, n, rng)] = 1.0
    return x


def _adjacency(spec: ModelSpec, graph: Any) -> sp.csr_array:
    """The weighted adjacency matrix (1 for a link without weight), checked."""
    if graph.n_nodes < 1:
        raise ValueError(f"{spec.id}: the network has no nodes")
    a = sp.csr_array(graph.to_scipy(), dtype=np.float64)
    if a.nnz and a.data.min() <= 0.0:
        raise ValueError(f"{spec.id}: link weights must be greater than 0")
    return a


# ---------------------------------------------------------------- gossip
def contact_probabilities(graph: Any, contact: str) -> sp.csr_array:
    """The off-diagonal part of the contact matrix P of a gossip algorithm:
    entry (i, j) is the probability that node i, when its clock ticks,
    contacts its neighbour j.  A row sums to at most 1; what is missing is the
    probability P_ii that the tick changes nothing.

    ``natural``: P_ij = a_ij / (strength of i).  ``max-degree``: 1 / d_max.
    ``metropolis``: min(1 / d_i, 1 / d_j).  The last two ignore link weights.
    """
    a = sp.csr_array(graph.to_scipy(), dtype=np.float64)
    a.sort_indices()
    degree = np.diff(a.indptr).astype(np.float64)
    if a.shape[0] and degree.min() == 0:
        raise ValueError("some nodes have no links: they could never take part in the averaging")
    rows = np.repeat(np.arange(a.shape[0]), np.diff(a.indptr))
    if contact == "natural":
        strength = np.asarray(a.sum(axis=1), np.float64).ravel()
        data = a.data / strength[rows]
    elif contact == "max-degree":
        data = np.full(a.nnz, 1.0 / degree.max())
    elif contact == "metropolis":
        data = np.minimum(1.0 / degree[rows], 1.0 / degree[a.indices])
    else:
        raise ValueError(f"unknown contact rule {contact!r}; one of {CONTACTS}")
    return sp.csr_array((data, a.indices.copy(), a.indptr.copy()), shape=a.shape)


def mean_gossip_matrix(p: Any) -> Floats:
    """The mean W of the random averaging matrices of the asynchronous gossip
    algorithm with contact matrix ``p`` (Boyd et al. 2006, Eq. 7):
    W = I - D / (2n) + (P + P^T) / (2n), D_i = sum_j (P_ij + P_ji).  A diagonal
    of ``p`` cancels and may be left out.  Dense."""
    m = np.array(p.toarray() if hasattr(p, "toarray") else p, np.float64)
    n = m.shape[0]
    np.fill_diagonal(m, 0.0)
    both = m + m.T
    out: Floats = np.eye(n) - np.diag(both.sum(axis=1)) / (2 * n) + both / (2 * n)
    return out


def second_eigenvalue(p: Any) -> float:
    """The second largest eigenvalue of :func:`mean_gossip_matrix`."""
    w = mean_gossip_matrix(p)
    if w.shape[0] < 2:
        return 0.0
    return float(np.linalg.eigvalsh(w)[-2])


@njit(cache=True, nogil=True)
def _gossip_ticks(x: Floats, n_ticks: int, indptr: NDArray[np.int64], indices: NDArray[np.int64],
                  cumulative: Floats, rng: NDArray[np.uint64]) -> None:
    """``n_ticks`` clock ticks: a uniformly random node i contacts the node j
    found from one uniform number in the cumulative contact probabilities of
    i's row (no node, if the number falls above the row's total), and both
    take the mean of their two values."""
    n = x.size
    for _ in range(n_ticks):
        i = randint(rng, n)
        u = uniform(rng)
        lo = indptr[i]
        hi = indptr[i + 1]
        q = lo + np.searchsorted(cumulative[lo:hi], u, side="right")
        if q < hi:
            j = indices[q]
            mean = 0.5 * (x[i] + x[j])
            x[i] = mean
            x[j] = mean


class GossipAveragingEngine(SteppedEngine):
    """Engine E3 for asynchronous gossip averaging (see the module docstring)."""

    code = "E3"
    default_max_steps = 100_000
    time_label = "Clock ticks"
    substrate_kinds = ("static",)
    init_modes = ("random-values", "random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, GossipAveragingRule)
        if params[rule.contact] not in CONTACTS:
            raise ValueError(f"{spec.id}: {rule.contact} must be one of {CONTACTS}")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, GossipAveragingRule)
        _adjacency(spec, graph)
        try:
            p = contact_probabilities(graph, str(params[rule.contact]))
        except ValueError as err:
            raise ValueError(f"{spec.id}: {err}") from err
        n = int(graph.n_nodes)
        cumulative = np.empty(p.nnz)
        for i in range(n):
            lo, hi = int(p.indptr[i]), int(p.indptr[i + 1])
            cumulative[lo:hi] = np.cumsum(p.data[lo:hi])
            if cumulative[hi - 1] > 1.0 - 1e-12:
                cumulative[hi - 1] = 1.0  # the row is a full distribution: no idle ticks
        lam2 = second_eigenvalue(p) if n <= SPECTRUM_LIMIT else float("nan")
        return {"n": n, "indptr": p.indptr.astype(np.int64), "indices": p.indices.astype(np.int64),
                "cumulative": cumulative, "lambda2": lam2}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("relative deviation from the average", "largest minus smallest value")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.data["n"]
        rng = generator(state.seed)
        x = initial_values(init, n, rng)
        norm = float(np.linalg.norm(x))
        state.data.update(x=x.copy(), x0=x, ticks=0, average=float(x.mean()), norm=norm,
                          scale=max(float(np.abs(x).max()), 1e-300),
                          rng=seed_state(np.uint64(rng.integers(0, 2**63))))

    def _deviation(self, state: SteppedState) -> float:
        d = state.data
        if d["norm"] == 0.0:
            return 0.0
        return float(np.linalg.norm(d["x"] - d["average"])) / float(d["norm"])

    def _spread(self, state: SteppedState) -> float:
        x = state.data["x"]
        return float(x.max() - x.min())

    def _row(self, state: SteppedState) -> list[float]:
        return [self._deviation(state), self._spread(state)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if self._spread(state) <= TOL * d["scale"]:
            return "absorbed"
        _gossip_ticks(d["x"], c["n"], c["indptr"], c["indices"], c["cumulative"], d["rng"])
        d["ticks"] += c["n"]
        state.time = float(d["ticks"])
        return "absorbed" if self._spread(state) <= TOL * d["scale"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        x = d["x"]
        return {"n_nodes": int(c["n"]), "clock_ticks": int(d["ticks"]),
                "average": float(d["average"]), "mean_value": float(x.mean()),
                "relative_deviation": self._deviation(state), "spread": self._spread(state),
                "second_eigenvalue": float(c["lambda2"]),
                "agreed": int(self._spread(state) <= TOL * d["scale"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"value": d["x"].copy(), "initial_value": d["x0"].copy()}


# ------------------------------------------------------------ subgradient
def symmetric_weights(graph: Any) -> sp.csr_array:
    """The doubly stochastic weight matrix A of the consensus-subgradient
    rule: a_ij = min(1 / (d_i + 1), 1 / (d_j + 1)) for linked i and j, and
    a_ii = 1 - sum_j a_ij (Nedic and Ozdaglar's symmetric weights with the
    equal-neighbour weights 1 / (d_i + 1) as planned weights)."""
    a = sp.csr_array(graph.to_scipy(), dtype=np.float64)
    a.sort_indices()
    n = a.shape[0]
    planned = 1.0 / (np.diff(a.indptr) + 1.0)
    rows = np.repeat(np.arange(n), np.diff(a.indptr))
    off = sp.csr_array((np.minimum(planned[rows], planned[a.indices]), a.indices.copy(), a.indptr.copy()),
                       shape=a.shape)
    own = 1.0 - np.asarray(off.sum(axis=1), np.float64).ravel()
    return sp.csr_array(off + sp.diags_array(own))


def absolute_cost(x: float, targets: Floats) -> float:
    """f(x) = sum_i |x - c_i|."""
    return float(np.abs(x - targets).sum())


class ConsensusSubgradientEngine(SteppedEngine):
    """Engine E3 for the distributed subgradient method (see the module docstring)."""

    code = "E3"
    default_max_steps = 100_000
    time_label = "Round"
    substrate_kinds = ("static",)
    init_modes = ("random-values", "random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ConsensusSubgradientRule)
        if not float(params[rule.step]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.step} must be greater than 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ConsensusSubgradientRule)
        _adjacency(spec, graph)
        return {"n": int(graph.n_nodes), "weights": symmetric_weights(graph),
                "alpha": float(params[rule.step])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("cost at the mean estimate minus the least cost",
                "cost at the time-averaged mean estimate minus the least cost",
                "largest distance of an estimate from the mean estimate")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.data["n"]
        targets = initial_values(init, n, generator(state.seed))
        best = float(np.median(targets))
        state.data.update(targets=targets, x=np.zeros(n), total=np.zeros(n), rounds=0,
                          least=absolute_cost(best, targets), still=False)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        x, c = d["x"], d["targets"]
        y = float(x.mean())
        # the time average of eq. (25): over the estimates of rounds 0 .. k - 1 (the start, before round 1)
        averaged = float(d["total"].mean()) / d["rounds"] if d["rounds"] else y
        return [absolute_cost(y, c) - d["least"], absolute_cost(averaged, c) - d["least"],
                float(np.abs(x - y).max())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if d["still"]:
            return "absorbed"
        x = d["x"]
        d["total"] += x
        d["rounds"] += 1
        new = c["weights"] @ x - c["alpha"] * np.sign(x - d["targets"])
        d["still"] = bool(np.array_equal(new, x))
        d["x"] = new
        state.time = float(d["rounds"])
        return "absorbed" if d["still"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        x, targets = d["x"], d["targets"]
        y = float(x.mean())
        ordered = np.sort(targets)
        n = ordered.size
        row = self._row(state)
        return {"n_nodes": int(n), "rounds": int(d["rounds"]), "step_size": float(c["alpha"]),
                "mean_estimate": y, "lowest_estimate": float(x.min()), "highest_estimate": float(x.max()),
                "disagreement": row[2],
                "optimum_low": float(ordered[(n - 1) // 2]), "optimum_high": float(ordered[n // 2]),
                "least_cost": float(d["least"]), "cost_gap_at_mean": row[0],
                "cost_gap_at_time_average": row[1]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        averaged = d["total"] / d["rounds"] if d["rounds"] else d["x"].copy()
        return {"estimate": d["x"].copy(), "target": d["targets"].copy(),
                "time_averaged_estimate": np.asarray(averaged, np.float64)}


# ------------------------------------------------------ expressed / private
def influence_matrices(graph: Any, self_weight: Any, public: str) -> tuple[Floats, sp.csr_array, sp.csr_array]:
    """``(w_self, w_off, m)`` of the expressed-private rule on ``graph``.

    The influence matrix is W = diag(w_self) + w_off: w_self is ``self_weight``
    (1 for a node with no out-link) and row i of w_off shares 1 - w_self[i]
    among the nodes i has links to, in proportion to the link weights.  ``m``
    is the row-stochastic matrix of the public opinion: ``local`` gives equal
    weights to the nodes i listens to (i itself when w_self[i] > 0),
    ``local-weighted`` is W itself, ``global`` has every entry 1 / n.
    """
    a = sp.csr_array(graph.to_scipy(), dtype=np.float64)
    a.sort_indices()
    n = a.shape[0]
    own = np.broadcast_to(np.asarray(self_weight, np.float64), (n,)).copy()
    strength = np.asarray(a.sum(axis=1), np.float64).ravel()
    own[strength == 0.0] = 1.0
    share = np.zeros(n)
    listens = strength > 0.0
    share[listens] = (1.0 - own[listens]) / strength[listens]
    off = sp.csr_array(sp.diags_array(share) @ a)
    if public == "global":
        m = sp.csr_array(np.full((n, n), 1.0 / n))
    elif public == "local-weighted":
        m = sp.csr_array(off + sp.diags_array(own))
    elif public == "local":
        pattern = sp.csr_array((np.ones(off.nnz), off.indices.copy(), off.indptr.copy()), shape=(n, n))
        pattern.data[off.data == 0.0] = 0.0
        pattern = sp.csr_array(pattern + sp.diags_array((own > 0.0).astype(np.float64)))
        count = np.asarray(pattern.sum(axis=1), np.float64).ravel()
        m = sp.csr_array(sp.diags_array(1.0 / count) @ pattern)
    else:
        raise ValueError(f"unknown public opinion {public!r}; one of {PUBLIC}")
    return own, off, m


class ExpressedPrivateEngine(SteppedEngine):
    """Engine E3 for expressed and private opinions (see the module docstring)."""

    code = "E3"
    default_max_steps = 10_000
    time_label = "Round"
    substrate_kinds = ("static",)
    allow_directed = True
    init_modes = ("random-values", "random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ExpressedPrivateRule)
        if params[rule.public] not in PUBLIC:
            raise ValueError(f"{spec.id}: {rule.public} must be one of {PUBLIC}")
        for name in (rule.susceptibility, rule.resilience, rule.self_weight):
            v = np.asarray(params[name], np.float64)
            if np.any(v < 0.0) or np.any(v > 1.0):
                raise ValueError(f"{spec.id}: {name} must lie between 0 and 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ExpressedPrivateRule)
        _adjacency(spec, graph)
        n = int(graph.n_nodes)
        vectors = {}
        for key, name in (("lam", rule.susceptibility), ("phi", rule.resilience), ("own", rule.self_weight)):
            v = np.asarray(params[name], np.float64)
            if v.ndim == 1 and v.size != n:
                raise ValueError(f"{spec.id}: {name} needs one number, or one per node ({n})")
            vectors[key] = np.broadcast_to(v, (n,)).astype(np.float64)
        public = str(params[rule.public])
        own, off, m = influence_matrices(graph, vectors["own"], public)
        return {"n": n, "lam": vectors["lam"], "phi": vectors["phi"], "own": own, "off": off,
                "m": None if public == "global" else m}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("spread of private opinions", "spread of expressed opinions",
                "mean gap between private and expressed opinion")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.data["n"]
        y0 = initial_values(init, n, generator(state.seed))
        state.data.update(y0=y0, y=y0.copy(), voiced=y0.copy(), change=float("inf"), settled=False,
                          scale=max(1.0, float(np.abs(y0).max())))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        y, v = d["y"], d["voiced"]
        return [float(y.max() - y.min()), float(v.max() - v.min()), float(np.abs(y - v).mean())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if d["settled"]:
            return "absorbed"
        y, v = d["y"], d["voiced"]
        new_y = c["lam"] * (c["own"] * y + c["off"] @ v) + (1.0 - c["lam"]) * d["y0"]
        public = np.full(c["n"], v.mean()) if c["m"] is None else c["m"] @ v
        new_v = c["phi"] * new_y + (1.0 - c["phi"]) * public
        d["change"] = max(float(np.abs(new_y - y).max()), float(np.abs(new_v - v).max()))
        d["y"], d["voiced"] = new_y, new_v
        state.time = float(state.step + 1)
        d["settled"] = d["change"] <= SETTLED * d["scale"]
        return "absorbed" if d["settled"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        y, v, phi = d["y"], d["voiced"], c["phi"]
        top = float(phi.max())
        kappa = 1.0 - (float(phi.min()) / top) * (1.0 - top) if top > 0.0 else float("nan")
        return {"n_nodes": int(c["n"]), "rounds": int(state.step),
                "private_spread": float(y.max() - y.min()), "expressed_spread": float(v.max() - v.min()),
                "mean_private": float(y.mean()), "mean_expressed": float(v.mean()),
                "largest_gap": float(np.abs(y - v).max()), "mean_gap": float(np.abs(y - v).mean()),
                "highest_private": float(y.max()), "lowest_private": float(y.min()),
                "highest_expressed": float(v.max()), "lowest_expressed": float(v.min()),
                "kappa": kappa, "settled": int(d["settled"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"private_opinion": d["y"].copy(), "expressed_opinion": d["voiced"].copy(),
                "initial_opinion": d["y0"].copy(), "gap": d["y"] - d["voiced"]}


__all__ = ["CONTACTS", "PUBLIC", "ConsensusSubgradientEngine", "ExpressedPrivateEngine",
           "GossipAveragingEngine", "absolute_cost", "contact_probabilities", "influence_matrices",
           "initial_values", "mean_gossip_matrix", "second_eigenvalue", "symmetric_weights"]
