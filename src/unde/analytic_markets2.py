"""Exact results for the second markets package: the connections model of
network formation (PM-271; Jackson and Wolinsky 1996), the job-contact network
(PM-317; Calvo-Armengol and Jackson 2004) and rate control by congestion
prices (PM-200; Kelly, Maulloo and Tan 1998).  Proposition, section and
equation numbers are those of the sources.  :mod:`unde.analytic` re-exports
the functions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.optimize import root
from scipy.stats import poisson

__all__ = ["connections_defeating_changes", "connections_distance_counts",
           "connections_efficient_network", "connections_link_gain", "connections_utilities",
           "job_contact_hearing_probability", "job_contact_isolated_unemployment",
           "job_contact_steady_state", "job_contact_transition_matrix",
           "rate_control_covariance", "rate_control_decay_matrix", "rate_control_dual_equilibrium",
           "rate_control_dual_matrix", "rate_control_equilibrium", "rate_control_incidence",
           "rate_control_penalty", "rate_control_price", "rate_control_supply"]

Arr = NDArray[np.float64]

#: largest number of agents for which the exact chain of the job-contact model is built (2^n states)
JOB_CHAIN_MAX_AGENTS = 12


def _adjacency(network: Any) -> NDArray[np.bool_]:
    """A symmetric 0/1 matrix without a diagonal, from a graph or a square array."""
    if hasattr(network, "to_scipy"):
        if network.directed:
            raise ValueError("the network must be undirected")
        a = np.asarray(network.to_scipy().toarray()) != 0
    else:
        a = np.asarray(network) != 0
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("the network must be a graph or a square matrix")
    if not np.array_equal(a, a.T):
        raise ValueError("the network must be undirected (a symmetric matrix)")
    a = a.copy()
    np.fill_diagonal(a, False)
    return np.asarray(a, bool)


# ------------------------------------------------------ connections model
def connections_distance_counts(network: Any, node: int) -> NDArray[np.int64]:
    """How many other nodes are at each distance from ``node``: entry t - 1 is
    the number of nodes whose shortest path to ``node`` has t links (nodes that
    cannot be reached are not counted).  The result has one entry per possible
    distance, 1 to N - 1."""
    a = _adjacency(network)
    n = a.shape[0]
    counts = np.zeros(max(n - 1, 0), np.int64)
    seen = np.zeros(n, bool)
    seen[node] = True
    frontier = seen.copy()
    for t in range(1, n):
        frontier = a[frontier].any(axis=0) & ~seen
        found = int(frontier.sum())
        if not found:
            break
        counts[t - 1] = found
        seen |= frontier
    return counts


def _worth(counts: NDArray[np.int64], delta: float, reach: int) -> float:
    """sum over distances t of (number of nodes at distance t) x delta^t, the
    distances above ``reach`` left out when ``reach`` is positive."""
    t = np.arange(1, counts.size + 1)
    powers = np.power(float(delta), t)
    if reach > 0:
        powers[t > reach] = 0.0
    return float(counts @ powers)


def connections_utilities(network: Any, delta: float, cost: float, reach: int = 0) -> Arr:
    """Utility of every player in the symmetric connections model (Sec. 3.1):

        u_i(g) = sum over j != i of delta^t_ij  -  cost x (number of links of i),

    t_ij being the number of links on the shortest path between i and j (no
    path: no benefit).  With ``reach`` = D > 0 this is the truncated model of
    the same section, in which players further than D links apart are worth
    nothing to each other.  The source adds a constant w_ii to every utility,
    which it sets to 0 in the symmetric model; it is left out.
    """
    a = _adjacency(network)
    degree = a.sum(axis=1)
    return np.array([_worth(connections_distance_counts(a, i), delta, reach) - cost * degree[i]
                     for i in range(a.shape[0])])


def connections_link_gain(network: Any, i: int, j: int, delta: float, cost: float,
                          reach: int = 0) -> tuple[float, float]:
    """What players i and j each gain if the link between them is changed: added
    when they are not linked, cut when they are (u(g + ij) - u(g), or
    u(g - ij) - u(g)).  Computed from the change in the number of players at
    each distance, so that a change that leaves those numbers alone gives a
    gain of exactly +cost or -cost and no rounding decides a tie."""
    a = _adjacency(network)
    if i == j:
        raise ValueError("a link joins two different players")
    b = a.copy()
    b[i, j] = b[j, i] = not a[i, j]
    paid = cost if a[i, j] else -cost  # cutting saves the cost, adding costs it
    out = []
    for node in (i, j):
        change = connections_distance_counts(b, node) - connections_distance_counts(a, node)
        out.append(_worth(change, delta, reach) + paid)
    return out[0], out[1]


def connections_defeating_changes(network: Any, delta: float, cost: float,
                                  reach: int = 0) -> list[tuple[int, int, str]]:
    """Every single change that defeats the network (Sec. 2.3): a link (i, j,
    "cut") that at least one of its two players is strictly better off
    without, and a missing link (i, j, "add") that makes one player strictly
    better off and the other not worse off.  The network is pairwise stable
    exactly when the list is empty."""
    a = _adjacency(network)
    n = a.shape[0]
    out: list[tuple[int, int, str]] = []
    for i in range(n):
        for j in range(i + 1, n):
            gi, gj = connections_link_gain(a, i, j, delta, cost, reach)
            if a[i, j]:
                if gi > 0 or gj > 0:
                    out.append((i, j, "cut"))
            elif (gi > 0 and gj >= 0) or (gj > 0 and gi >= 0):
                out.append((i, j, "add"))
    return out


def connections_efficient_network(n: int, delta: float, cost: float) -> tuple[str, float]:
    """The network of n players with the largest total utility in the symmetric
    connections model, and that total (Proposition 1): the complete network if
    cost < delta - delta^2, a star around one player if
    delta - delta^2 < cost < delta + (n - 2) delta^2 / 2, and no links above
    that.  At a boundary both neighbours have the same value; the denser one is
    named."""
    if n < 2:
        return "empty", 0.0
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie strictly between 0 and 1")
    if cost <= delta - delta * delta:
        return "complete", n * (n - 1) * (delta - cost)
    star = (n - 1) * (2 * delta - 2 * cost) + (n - 1) * (n - 2) * delta * delta
    if star >= 0:
        return "star", star
    return "empty", 0.0


# ----------------------------------------------------- job-contact network
def job_contact_isolated_unemployment(arrival: float, breakup: float) -> float:
    """Long-run probability that an agent without contacts is unemployed: an
    unemployed agent ends a period employed with probability a (1 - b), an
    employed one stays employed with probability 1 - b, so the probability is
    b / (b + a (1 - b)); 0.132 for a = 0.1, b = 0.015 (the source's Fig. 2,
    first row)."""
    if arrival == 0 and breakup == 0:
        raise ValueError("with no arrivals and no job losses nobody ever changes state")
    return breakup / (breakup + arrival * (1.0 - breakup))


def job_contact_hearing_probability(network: Any, employed: Any, arrival: float) -> Arr:
    """For every agent, the probability of getting at least one job offer in
    the coming period, given who is employed at its start (the p_ij(s) of
    Sec. I): an unemployed agent hears directly with probability a, and from
    each employed acquaintance i with probability a divided by the number of
    unemployed acquaintances of i, all independently.  0 for employed agents
    (they take no job)."""
    a = _adjacency(network)
    s = np.asarray(employed).astype(bool)
    if s.shape != (a.shape[0],):
        raise ValueError("employed needs one entry per agent")
    idle = a[:, ~s].sum(axis=1)  # unemployed acquaintances of every agent
    miss = np.full(a.shape[0], 1.0 - arrival)
    for i in np.flatnonzero(s & (idle > 0)):
        miss[a[i] & ~s] *= 1.0 - arrival / idle[i]
    out = 1.0 - miss
    out[s] = 0.0
    return np.asarray(out)


def job_contact_transition_matrix(network: Any, arrival: float, breakup: float) -> Arr:
    """The exact Markov chain of the job-contact model on a small network.

    State number s has bit i set when agent i is employed at the end of a
    period; entry [s, t] is the probability of going from s to t in one
    period.  In a period every agent hears of a job with probability a; an
    unemployed agent takes it, an employed one passes it to one of its
    unemployed acquaintances chosen at random (lost if there is none); then
    every employed agent, the newly hired included, loses the job with
    probability b.  At most 12 agents (4096 states).
    """
    adj = _adjacency(network)
    n = adj.shape[0]
    if n > JOB_CHAIN_MAX_AGENTS:
        raise ValueError(f"the exact chain is built for at most {JOB_CHAIN_MAX_AGENTS} agents")
    if not (0.0 <= arrival <= 1.0 and 0.0 <= breakup <= 1.0):
        raise ValueError("arrival and breakup are probabilities")
    size = 1 << n
    matrix = np.zeros((size, size))
    for s in range(size):
        # distribution of the set of agents hired in this period: one independent
        # outcome per agent that may hear of a job
        hired: dict[int, float] = {0: 1.0}
        for i in range(n):
            if not (s >> i) & 1:
                outcomes = [(1 << i, arrival), (0, 1.0 - arrival)]
            else:
                idle = [k for k in range(n) if adj[i, k] and not (s >> k) & 1]
                if not idle:
                    continue
                outcomes = [(1 << k, arrival / len(idle)) for k in idle] + [(0, 1.0 - arrival)]
            merged: dict[int, float] = {}
            for mask, prob in hired.items():
                for extra, q in outcomes:
                    merged[mask | extra] = merged.get(mask | extra, 0.0) + prob * q
            hired = merged
        for mask, prob in hired.items():
            middle = s | mask
            # every employed agent keeps the job with probability 1 - b: the end
            # state is any subset of `middle`
            sub = middle
            while True:
                kept, lost = sub.bit_count(), (middle ^ sub).bit_count()
                matrix[s, sub] += prob * (1.0 - breakup) ** kept * breakup ** lost
                if sub == 0:
                    break
                sub = (sub - 1) & middle
    return matrix


def job_contact_steady_state(network: Any, arrival: float, breakup: float) -> dict[str, Arr]:
    """Long-run behaviour of the job-contact model on a small network, from the
    exact chain: ``unemployment`` (probability that each agent is unemployed
    at the end of a period), ``correlation`` (between the employment of every
    two agents; NaN where an agent's state never varies), ``distribution``
    (probability of every state, numbered as in
    :func:`job_contact_transition_matrix`) and ``time_average_variance`` (for
    every agent, the variance of its share of periods unemployed over a run of
    T periods is this number divided by T, for large T).
    """
    matrix = job_contact_transition_matrix(network, arrival, breakup)
    size = matrix.shape[0]
    n = size.bit_length() - 1
    if not (0.0 < arrival and 0.0 < breakup < 1.0):
        raise ValueError("the long-run state is unique only for arrival > 0 and 0 < breakup < 1")
    system = np.vstack([matrix.T - np.eye(size), np.ones(size)])
    target = np.zeros(size + 1)
    target[-1] = 1.0
    mu = np.linalg.lstsq(system, target, rcond=None)[0]
    mu = np.clip(mu, 0.0, None)
    mu /= mu.sum()
    bits = ((np.arange(size)[:, None] >> np.arange(n)[None, :]) & 1).astype(np.float64)
    mean = mu @ bits
    cov = (bits * mu[:, None]).T @ bits - np.outer(mean, mean)
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / np.outer(sd, sd)
    # variance of a time average: 2 <f, (I - P + 1 mu)^-1 f>_mu - <f, f>_mu, f centred
    centred = (1.0 - bits) - (1.0 - mean)[None, :]
    solved = np.linalg.solve(np.eye(size) - matrix + np.outer(np.ones(size), mu), centred)
    weighted = centred * mu[:, None]
    variance = 2.0 * np.einsum("si,si->i", weighted, solved) - np.einsum("si,si->i", weighted, centred)
    return {"unemployment": 1.0 - mean, "correlation": corr, "distribution": mu,
            "time_average_variance": variance}


# ------------------------------------------------------------ rate control
def rate_control_incidence(graph: Any, resources: int = 0) -> tuple[Any, NDArray[np.int64], NDArray[np.int64]]:
    """The 0-1 matrix A of the source (one row per resource, one column per
    route; 1 where the resource lies on the route) from a network whose nodes
    are resources and routes, a link joining a route to every resource it
    uses.  Returns (A as a sparse matrix, the resource nodes, the route nodes).

    ``resources`` = J > 0: the nodes 0 to J - 1 are the resources.
    ``resources`` = 0: the two sides are found from the links; in every
    connected piece the side of its lowest-numbered node is the resources
    (a ring of 8 nodes is then the four-node network of the source's Fig. 1).
    """
    if graph.directed:
        raise ValueError("the network of routes and resources must be undirected")
    n = int(graph.n_nodes)
    adj = sp.csr_array(graph.to_scipy())
    if resources < 0 or resources != int(resources) or resources >= n:
        raise ValueError(f"resources must be a whole number from 0 to {n - 1} (0: found from the links)")
    side = np.full(n, -1, np.int64)
    if resources > 0:
        side[:] = 1
        side[:int(resources)] = 0
    else:
        indptr, indices = adj.indptr, adj.indices
        for start in range(n):
            if side[start] >= 0:
                continue
            side[start] = 0
            stack = [start]
            while stack:
                u = stack.pop()
                for v in indices[indptr[u]:indptr[u + 1]]:
                    if side[v] < 0:
                        side[v] = 1 - side[u]
                        stack.append(int(v))
    coo = adj.tocoo()
    if np.any(side[coo.row] == side[coo.col]):
        raise ValueError("every link must join a route to a resource: the network must have two "
                         "sides with no link inside a side")
    res, routes = np.flatnonzero(side == 0), np.flatnonzero(side == 1)
    if routes.size == 0:
        raise ValueError("the network has no routes (nodes linked to resources)")
    a = sp.csr_array(adj[res][:, routes])
    a.data[:] = 1.0
    if np.any(np.asarray(a.sum(axis=0)).ravel() == 0):
        raise ValueError("every route must use at least one resource (a route node without links)")
    return a, res, routes


_PRICES = ("threshold", "threshold-shared", "threshold-cells", "capacity")


def rate_control_price(load: Any, kind: str = "threshold", threshold: int = 128, slot: float = 50.0,
                       capacity: Any = 1.0, epsilon: float = 0.1, derivative: bool = False) -> Arr:
    """The price p_j(y) a resource charges per unit flow when its load is y, or
    its derivative.

    * ``threshold`` (Eq. 40): the load arrives as a Poisson stream of cells and
      a slot of length ``slot`` signals congestion when it holds more than
      ``threshold`` cells; every route through the resource gets the signal:
      p(y) = P(Poisson(y slot) > threshold) / slot.
    * ``threshold-shared`` (Eq. 41): the signal goes to one route only, picked
      in proportion to its flow: p(y) = P(Poisson(y slot) > threshold) / (slot y).
    * ``threshold-cells`` (Eq. 42): every cell of an overloaded slot sends a
      signal: p(y) = P(Poisson(y slot) >= threshold).
    * ``capacity`` (text below Theorem 1): p(y) = max(y - capacity, 0) / epsilon^2,
      which for small epsilon forbids loads above the capacity.
    """
    y = np.asarray(load, np.float64)
    lam = y * slot
    if kind == "threshold":
        return np.asarray(poisson.pmf(threshold, lam) if derivative else poisson.sf(threshold, lam) / slot)
    if kind == "threshold-shared":
        safe = np.where(y > 0, y, 1.0)
        tail = poisson.sf(threshold, lam)
        if derivative:
            return np.asarray(np.where(y > 0, poisson.pmf(threshold, lam) / safe - tail / (slot * safe**2), 0.0))
        return np.asarray(np.where(y > 0, tail / (slot * safe), 0.0))
    if kind == "threshold-cells":
        return np.asarray(slot * poisson.pmf(threshold - 1, lam) if derivative
                          else poisson.sf(threshold - 1, lam))
    if kind == "capacity":
        over = y - np.asarray(capacity, np.float64)
        return np.asarray((over > 0) / epsilon**2 if derivative else np.maximum(over, 0.0) / epsilon**2)
    raise ValueError(f"price must be one of {_PRICES}")


def rate_control_penalty(load: Any, kind: str = "threshold", threshold: int = 128, slot: float = 50.0,
                         capacity: Any = 1.0, epsilon: float = 0.1) -> Arr:
    """The integral of the price from 0 to the load, the cost term of the
    function the primal algorithm maximises (Eq. 7; Eq. 46 calls it the rate
    at which cost is incurred).  With X a Poisson number of mean y slot:
    E[(X - N - 1)^+] / slot^2 for ``threshold``, E[(X - N)^+] / slot for
    ``threshold-cells``, the sum over n > N of P(X >= n) / n, divided by slot,
    for ``threshold-shared``, and max(y - C, 0)^2 / (2 epsilon^2) for
    ``capacity``."""
    y = np.asarray(load, np.float64)
    lam = y * slot

    def excess(m: int) -> Arr:  # E[(X - m)^+] = lam P(X >= m - 1) - m P(X >= m)
        return np.asarray(lam * poisson.sf(m - 2, lam) - m * poisson.sf(m - 1, lam))

    if kind == "threshold":
        return np.asarray(np.maximum(excess(threshold + 1), 0.0) / slot**2)
    if kind == "threshold-cells":
        return np.asarray(np.maximum(excess(threshold), 0.0) / slot)
    if kind == "threshold-shared":
        top = float(np.max(lam, initial=0.0))
        last = int(max(threshold + 1, top + 12.0 * np.sqrt(top) + 60.0))
        terms = np.arange(threshold + 1, last + 1)
        tails = poisson.sf(terms[(None,) * y.ndim] - 1, lam[..., None]) / terms
        return np.asarray(tails.sum(axis=-1) / slot)
    if kind == "capacity":
        return np.asarray(np.maximum(y - np.asarray(capacity, np.float64), 0.0) ** 2 / (2.0 * epsilon**2))
    raise ValueError(f"price must be one of {_PRICES}")


def rate_control_supply(price: Any, routes_through: Any, kind: str = "per-route", sensitivity: float = 1.0,
                        capacity: Any = 1.0, epsilon: float = 0.1, what: str = "value") -> Arr:
    """The flow q_j(eta) through a resource that goes with the price eta there,
    for the dual algorithm; ``what`` = "derivative" or "integral" (from 0 to
    eta) gives those instead.

    * ``per-route`` (the random network of the Examples section):
      q_j(eta) = [a (eta - 1) + 1] n_j, with n_j the number of routes through
      the resource and a the ``sensitivity``; a = 1 is q_j(eta) = eta n_j.
    * ``capacity`` (text below Theorem 3): q_j(eta) = C_j eta / (eta + epsilon),
      which for small epsilon is the capacity at any positive price.
    """
    eta = np.asarray(price, np.float64)
    if kind == "per-route":
        n_j = np.asarray(routes_through, np.float64)
        if what == "derivative":
            return np.asarray(sensitivity * n_j * np.ones_like(eta))
        if what == "integral":
            return np.asarray(n_j * (sensitivity * eta**2 / 2.0 + (1.0 - sensitivity) * eta))
        return np.asarray((sensitivity * (eta - 1.0) + 1.0) * n_j)
    if kind == "capacity":
        cap = np.asarray(capacity, np.float64)
        if what == "derivative":
            return np.asarray(cap * epsilon / (eta + epsilon) ** 2)
        if what == "integral":
            return np.asarray(cap * (eta - epsilon * np.log1p(eta / epsilon)))
        return np.asarray(cap * eta / (eta + epsilon))
    raise ValueError("supply must be 'per-route' or 'capacity'")


def rate_control_equilibrium(incidence: Any, willingness: Any, guess: Any = 1.0,
                             **price: Any) -> tuple[Arr, Arr]:
    """The rates and prices at which the primal algorithm rests: the solution
    of w_r = x_r sum_{j in r} p_j(sum_{s: j in s} x_s) (Theorem 1: it is unique
    and maximises Eq. 7 when the prices increase with the load).

    Found by maximising Eq. 7 in the logarithms of the rates, in which it is
    concave when the prices increase with the load: Newton steps, each
    shortened until the function has risen, starting from ``guess``.  The
    keyword arguments are those of :func:`rate_control_price`.  Returns
    (rates, prices); raises ``ValueError`` when the search does not arrive.
    """
    a = sp.csr_array(incidence)
    n_routes = a.shape[1]
    w = np.broadcast_to(np.asarray(willingness, np.float64), (n_routes,))
    if np.any(w <= 0):
        raise ValueError("every willingness to pay must be positive")
    z = np.log(np.broadcast_to(np.asarray(guess, np.float64), (n_routes,))).copy()

    def objective(z: Arr) -> float:
        return float(w @ z - rate_control_penalty(a @ np.exp(z), **price).sum())

    def gradient(z: Arr) -> Arr:
        x = np.exp(z)
        return np.asarray(w - x * (a.T @ rate_control_price(a @ x, **price)))

    value, grad = objective(z), gradient(z)
    for _ in range(500):
        if np.max(np.abs(grad) / w) < 1e-13:
            break
        x = np.exp(z)
        load = a @ x
        mu = rate_control_price(load, **price)
        steep = np.maximum(rate_control_price(load, derivative=True, **price), 0.0)
        curve = np.diag(x * (a.T @ mu)) + x[:, None] * (a.T @ sp.diags_array(steep) @ a).toarray() * x[None, :]
        # where no price is felt yet the curvature vanishes: the added term keeps the step finite
        step = np.linalg.solve(curve + np.diag(np.abs(grad)), grad)
        size, now = 1.0, float(np.max(np.abs(grad) / w))
        while size > 1e-12:
            trial = z + size * step
            new, new_grad = objective(trial), gradient(trial)
            # close to the maximum the rise is lost in rounding: a smaller gradient is then enough
            if (new >= value + 1e-4 * size * float(grad @ step)
                    or (now < 1e-6 and float(np.max(np.abs(new_grad) / w)) < now)):
                break
            size /= 2.0
        else:
            break
        z, value, grad = trial, new, new_grad
    x = np.exp(z)
    if np.max(np.abs(grad) / w) > 1e-11:
        raise ValueError("no equilibrium found from this guess (with prices that do not increase "
                         "with the load there may be none)")
    return x, np.asarray(rate_control_price(a @ x, **price))


def rate_control_decay_matrix(incidence: Any, rates: Any, willingness: Any, price_slopes: Any) -> Arr:
    """The matrix of Eq. 15, W X^-1 + X^1/2 A^T P' A X^1/2, at an equilibrium
    with the given rates and derivatives of the prices.  Near the equilibrium
    a deviation decays like exp(-gain x eigenvalue x t) along each eigenvector
    (Eq. 16), so the slowest approach has the rate gain x smallest eigenvalue."""
    a = sp.csr_array(incidence)
    x = np.asarray(rates, np.float64)
    w = np.broadcast_to(np.asarray(willingness, np.float64), x.shape)
    root_x = np.sqrt(x)
    steep = np.broadcast_to(np.asarray(price_slopes, np.float64), (a.shape[0],))
    inner = (a.T @ sp.diags_array(steep) @ a).toarray()
    return np.asarray(np.diag(w / x) + root_x[:, None] * inner * root_x[None, :])


def rate_control_covariance(incidence: Any, rates: Any, willingness: Any, prices: Any,
                            price_slopes: Any, feedback: str = "joint") -> Arr:
    """Covariance matrix of the rates around the equilibrium when the feedback
    signals are random, divided by gain x epsilon (Eqs. 19, 22 and 24).

    ``feedback`` = "joint": a congestion signal of a resource reaches every
    route through it (Eqs. 20-22).  "individual": each signal reaches one
    route (Eqs. 23-24).  The source's matrices are for the scaled deviations
    y_r = (x_r - x*_r) / sqrt(x*_r); the result here is scaled back to the
    rates (the two agree where the rates are 1)."""
    a = sp.csr_array(incidence)
    x = np.asarray(rates, np.float64)
    mu = np.broadcast_to(np.asarray(prices, np.float64), (a.shape[0],))
    values, vectors = np.linalg.eigh(rate_control_decay_matrix(a, x, willingness, price_slopes))
    root_x = np.sqrt(x)
    if feedback == "joint":
        noise = root_x[:, None] * (a.T @ sp.diags_array(mu) @ a).toarray() * root_x[None, :]
    elif feedback == "individual":
        noise = np.diag(a.T @ mu)
    else:
        raise ValueError("feedback must be 'joint' or 'individual'")
    turned = vectors.T @ noise @ vectors / (values[:, None] + values[None, :])
    scaled = vectors @ turned @ vectors.T
    return np.asarray(root_x[:, None] * scaled * root_x[None, :])


def rate_control_dual_equilibrium(incidence: Any, willingness: Any, guess: Any = 1.0,
                                  **supply: Any) -> tuple[Arr, Arr]:
    """The prices and rates at which the dual algorithm rests: the solution of
    sum_{r: j in r} w_r / sum_{k in r} mu_k = q_j(mu_j) (Theorem 3).  The
    keyword arguments are those of :func:`rate_control_supply` except
    ``routes_through``, which is counted from the matrix.  Returns (prices,
    rates)."""
    a = sp.csr_array(incidence)
    n_res, n_routes = a.shape
    w = np.broadcast_to(np.asarray(willingness, np.float64), (n_routes,))
    through = np.asarray(a.sum(axis=1)).ravel()
    start = np.log(np.broadcast_to(np.asarray(guess, np.float64), (n_res,)))

    def gap(z: Arr) -> Arr:
        mu = np.exp(z)
        return np.asarray(a @ (w / (a.T @ mu)) - rate_control_supply(mu, through, **supply))

    found = root(gap, start, method="hybr", tol=1e-13)
    mu = np.exp(found.x)
    if not found.success or np.max(np.abs(gap(found.x))) > 1e-8 * max(1.0, float(np.max(np.abs(through)))):
        raise ValueError("no equilibrium found from this guess")
    return mu, np.asarray(w / (a.T @ mu))


def rate_control_dual_matrix(incidence: Any, rates: Any, willingness: Any, supply_slopes: Any) -> Arr:
    """The matrix of Eq. 31, A X W^-1 X A^T + Q', at an equilibrium of the dual
    algorithm.  A deviation of the prices decays like
    exp(-gain x eigenvalue x t) along each eigenvector (Eq. 32)."""
    a = sp.csr_array(incidence)
    x = np.asarray(rates, np.float64)
    w = np.broadcast_to(np.asarray(willingness, np.float64), x.shape)
    steep = np.broadcast_to(np.asarray(supply_slopes, np.float64), (a.shape[0],))
    return np.asarray((a @ sp.diags_array(x * x / w) @ a.T).toarray() + np.diag(steep))
