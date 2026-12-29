"""Closed-form and semi-analytic predictions used for checks and comparisons.

Each function states the assumption under which its result holds.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray
from scipy.special import gammaincc
from scipy.stats import poisson

from .substrates import metrics
from .substrates.static import StaticGraph


# ------------------------------------------------------------- epidemics
def sis_threshold_lower_bound(graph: StaticGraph) -> float:
    """1 / Lambda_1, with Lambda_1 the largest adjacency eigenvalue.

    For SIS this is the individual-based mean-field threshold of beta/mu and a
    rigorous lower bound on the true threshold (Pastor-Satorras et al. 2015,
    Eqs. 34 and 43).  It is not the exact threshold on sparse graphs.
    """
    return 1.0 / metrics.spectral_radius(graph)


def sir_transmissibility(beta: float, gamma: float) -> float:
    """Probability that an infected node infects a given neighbour before it is
    removed, for exponential removal: beta / (beta + gamma)
    (Pastor-Satorras et al. 2015, Eq. 61 with lambda = beta/gamma)."""
    return beta / (beta + gamma)


def sir_threshold_tree(graph: StaticGraph) -> float:
    """Critical beta/gamma on a locally tree-like, degree-uncorrelated network:
    <k> / (<k^2> - 2<k>) (Pastor-Satorras et al. 2015, Eq. 62)."""
    k1, k2 = metrics.degree_moments(graph)
    return k1 / (k2 - 2.0 * k1)


def bond_percolation_threshold(graph: StaticGraph) -> float:
    """Critical bond occupation probability on a locally tree-like,
    degree-uncorrelated network: <k> / (<k^2> - <k>)."""
    k1, k2 = metrics.degree_moments(graph)
    return k1 / (k2 - k1)


def percolation_giant_fraction(graph: StaticGraph, occupation: float) -> float:
    """Fraction of nodes in the giant bond-percolation cluster of a
    configuration-model network with this graph's degree distribution.

    Solves u = G1(1 - T + T u), S = 1 - G0(1 - T + T u) by fixed-point
    iteration (generating-function theory; assumes a locally tree-like,
    degree-uncorrelated network).  With T = beta / (beta + gamma) this is the
    final size of a large SIR outbreak; with T = p it is the size of a large
    Independent Cascade.
    """
    k, pk = metrics.degree_distribution(graph)
    kf = k.astype(np.float64)
    mean = float((kf * pk).sum())
    if mean == 0.0:
        return 0.0
    u = 0.0
    for _ in range(100_000):
        x = 1.0 - occupation + occupation * u
        new = float((kf * pk * np.power(x, np.maximum(kf - 1.0, 0.0))).sum() / mean)
        if abs(new - u) < 1e-14:
            u = new
            break
        u = new
    x = 1.0 - occupation + occupation * u
    return float(1.0 - (pk * np.power(x, kf)).sum())


def sir_final_size(graph: StaticGraph, beta: float, gamma: float) -> float:
    """Expected fraction ever infected in a large SIR outbreak (see
    :func:`percolation_giant_fraction`)."""
    return percolation_giant_fraction(graph, sir_transmissibility(beta, gamma))


def final_size_mean_field(r0: float) -> float:
    """Non-zero root of r = 1 - exp(-R0 r); zero when R0 <= 1."""
    if r0 <= 1.0:
        return 0.0
    r = 1.0
    for _ in range(100_000):
        new = 1.0 - math.exp(-r0 * r)
        if abs(new - r) < 1e-15:
            break
        r = new
    return r


def si_complete_graph_mean_time(n: int, beta: float, initial: int = 1) -> float:
    """Exact mean time for SI to infect a complete graph of ``n`` nodes:
    the sum over i of 1 / (beta i (n - i)), a pure-birth chain."""
    return sum(1.0 / (beta * i * (n - i)) for i in range(initial, n))


# ------------------------------------------------------------- cascades
def watts_cascade_condition_poisson(z: float, phi: float) -> float:
    """z * Q(K - 1, z) for a Poisson degree distribution with mean ``z`` and a
    common threshold ``phi``, with K = floor(1 / phi).  Global cascades are
    possible when this exceeds 1 (Watts 2002, condition z Q(K* - 1, z) = 1).
    """
    big_k = math.floor(1.0 / phi + 1e-12)
    if big_k < 2:
        return 0.0
    # sum_{k=2..K} k (k-1) p_k = z^2 P[Poisson(z) <= K-2] = z^2 Q(K-1, z)
    return float(z * gammaincc(big_k - 1, z))


def watts_cascade_window_poisson(phi: float, z_max: float = 60.0) -> tuple[float, float] | None:
    """Lower and upper mean degree between which global cascades are possible
    on a Poisson random graph, or ``None`` if there is no window."""
    zs = np.linspace(1e-3, z_max, 600_001)
    big_k = math.floor(1.0 / phi + 1e-12)
    if big_k < 2:
        return None
    vals = zs * poisson.cdf(big_k - 2, zs)
    inside = np.nonzero(vals > 1.0)[0]
    if inside.size == 0:
        return None
    return float(zs[inside[0]]), float(zs[inside[-1]])


# ------------------------------------------------------------- linear
def random_walk_stationary(graph: StaticGraph) -> NDArray[np.float64]:
    """Stationary density of the random walk on a connected undirected graph:
    strength / total strength (Masuda et al. 2017, Eq. 31)."""
    if graph.directed:
        raise ValueError("closed form holds for undirected graphs only")
    s = graph.out_strength
    return s / s.sum()


def restart_walk_closed_form(
    graph: StaticGraph, restart: float, start: Any, normalization: str = "random-walk"
) -> NDArray[np.float64]:
    """r = restart * (I - (1 - restart) W)^-1 e (Tong et al. 2006, Eq. 2 with c = 1 - restart)."""
    from .engines.e3_linear import build_operator

    w = build_operator(graph, {"random-walk": "T-left", "symmetric": "W-sym"}[normalization])
    e = np.asarray(start, np.float64)
    lhs = sp.eye_array(graph.n_nodes, format="csc") - (1.0 - restart) * sp.csc_array(w)
    return np.asarray(restart * spla.spsolve(lhs, e))


def friedkin_johnsen_fixed_point(
    graph: StaticGraph, alpha: float, beta: float, initial: Any
) -> NDArray[np.float64]:
    """Y_inf = (I - alpha W)^-1 beta Y_1 (Friedkin & Johnsen 1990, Eq. 6), W = D^-1 A."""
    w = metrics.transition_matrix(graph)
    lhs = sp.eye_array(graph.n_nodes, format="csc") - alpha * sp.csc_array(w)
    return np.asarray(beta * spla.spsolve(lhs, np.asarray(initial, np.float64)))


def laplacian_relaxation(graph: StaticGraph) -> dict[str, float]:
    """Algebraic connectivity lambda_2 of L = D - A for a connected undirected
    graph; under dx/dt = -D L x the slowest mode decays as exp(-D lambda_2 t)."""
    if graph.directed:
        raise ValueError("defined here for undirected graphs only")
    lap = metrics.laplacian(graph)
    if graph.n_nodes <= 400:
        vals = np.linalg.eigvalsh(lap.toarray())
    else:
        vals = np.sort(spla.eigsh(lap.astype(np.float64), k=2, sigma=-1e-6, which="LM",
                                  return_eigenvectors=False))
    return {"lambda_2": float(vals[1])}


# ------------------------------------------------- percolation on Poisson graphs
def _smallest_fixed_point(f: Any, start: float = 0.0, tol: float = 1e-14, max_iter: int = 1_000_000) -> float:
    """Iterate x <- f(x) from ``start``; for increasing f this converges to the
    smallest fixed point at or above ``start``."""
    x = start
    for _ in range(max_iter):
        nxt = float(f(x))
        if abs(nxt - x) < tol:
            return nxt
        x = nxt
    return x


def poisson_site_percolation(z: float, q: float) -> float:
    """Giant-component fraction S (of all vertices) for site percolation with
    occupation probability ``q`` on a random graph with Poisson degrees of mean
    ``z``: S = q [1 - G0(u)], u = 1 - q + q G1(u) (Callaway et al. 2000,
    Eqs. 5, 6, 14, 15 with G0(x) = G1(x) = exp(z (x - 1))).  Infinite-size limit."""
    u = _smallest_fixed_point(lambda u: 1.0 - q + q * math.exp(z * (u - 1.0)))
    return q * (1.0 - math.exp(z * (u - 1.0)))


def poisson_bond_percolation(z: float, q: float) -> float:
    """As :func:`poisson_site_percolation` for bond percolation: S = 1 - G0(u)
    with the same u (Callaway et al. 2000, Eqs. 5 and 7)."""
    u = _smallest_fixed_point(lambda u: 1.0 - q + q * math.exp(z * (u - 1.0)))
    return 1.0 - math.exp(z * (u - 1.0))


def poisson_k_core(z: float, k: int, p: float = 1.0) -> float:
    """Fraction M(k) of all vertices in the k-core of a Poisson random graph of
    mean degree ``z`` after keeping each vertex with probability ``p``
    (Dorogovtsev, Goltsev, Mendes 2006, Eqs. 4 and 11):
    R = 1 - p + p Phi_k(R), Phi_k(R) = Gamma[k-1, z(1-R)] / Gamma(k-1),
    M(k) = p {1 - Gamma[k, z(1-R)] / Gamma(k)}.  The physical solution is the
    smallest root R (the largest core).  Needs k >= 2.  Infinite-size limit."""
    if k < 2:
        raise ValueError("needs k >= 2")
    r = _smallest_fixed_point(lambda r: 1.0 - p + p * float(gammaincc(k - 1, z * (1.0 - r))))
    return p * (1.0 - float(gammaincc(k, z * (1.0 - r)))) if r < 1.0 else 0.0


def mutual_percolation_er(a: float, b: float, p: float) -> float:
    """Fraction of all nodes in the mutually connected giant component of two
    interdependent Erdős–Rényi networks with mean degrees ``a`` and ``b`` after
    keeping a fraction ``p`` of nodes (Buldyrev et al. 2010, arXiv v1 Eqs. 15-17):
    f_A = exp[-a p (1 - f_A)(1 - f_B)], f_B = exp[-b p (1 - f_A)(1 - f_B)],
    P_inf = p (1 - f_A)(1 - f_B).  The physical solution is the one with the
    smallest f (largest component).  Infinite-size limit."""
    fa = fb = 0.0
    for _ in range(1_000_000):
        s = p * (1.0 - fa) * (1.0 - fb)
        na, nb = math.exp(-a * s), math.exp(-b * s)
        if abs(na - fa) + abs(nb - fb) < 1e-14:
            break
        fa, fb = na, nb
    out = p * (1.0 - fa) * (1.0 - fb)
    return out if out > 1e-9 else 0.0


def mutual_percolation_er_threshold(mean_degree: float) -> float:
    """Critical kept fraction p_c = 2.4554 / <k> for two interdependent
    Erdős–Rényi networks of equal mean degree (Buldyrev et al. 2010, text after Eq. 22)."""
    return 2.4554 / mean_degree


# ------------------------------------------------------------ branching
def galton_watson_extinction(offspring: Any, generations: int) -> NDArray[np.float64]:
    """Probability that a line started by one individual is extinct by
    generation r = 1..``generations``: m_r = f(m_{r-1}), m_0 = 0, with f the
    offspring generating function (Watson & Galton 1875: the constant term of
    f_r(x) = f_{r-1}(f(x)))."""
    t = np.asarray(offspring, np.float64)
    out = np.empty(generations)
    m = 0.0
    for r in range(generations):
        m = float(np.polynomial.polynomial.polyval(m, t))
        out[r] = m
    return out


def galton_watson_ultimate_extinction(offspring: Any) -> float:
    """Probability of eventual extinction: the smallest non-negative root of
    x = f(x).  It is 1 when the mean number of offspring is at most 1 and less
    than 1 otherwise (unless f(x) = x).  Watson's 1875 conclusion that it is
    always 1 is wrong for mean offspring above 1; see docs/REGISTRY_ISSUES.md."""
    t = np.asarray(offspring, np.float64)
    if t.size > 1 and t[1] == 1.0:
        return 0.0  # exactly one offspring always: the line never dies
    if float(np.arange(t.size) @ t) <= 1.0:
        return 1.0  # (sub)critical: certain; fixed-point iteration converges too slowly here
    return _smallest_fixed_point(lambda x: np.polynomial.polynomial.polyval(x, t), tol=1e-15)


# ----------------------------------------------------------------- Bass
def bass_fraction(p: float, q: float, t: Any) -> NDArray[np.float64]:
    """F(T) = (1 - e^{-(p+q)T}) / (1 + (q/p) e^{-(p+q)T}) (Bass 1969, p. 218)."""
    e = np.exp(-(p + q) * np.asarray(t, np.float64))
    return np.asarray((1.0 - e) / (1.0 + (q / p) * e))


def bass_peak(p: float, q: float, m: float) -> tuple[float, float]:
    """Time and size of the sales peak, for q > p: T* = ln(q/p) / (p+q),
    S(T*) = m (p+q)^2 / (4q) (Bass 1969, p. 218)."""
    if q <= p:
        raise ValueError("an interior peak needs q > p")
    return math.log(q / p) / (p + q), m * (p + q) ** 2 / (4.0 * q)


# -------------------------------------------------------------- HawkesN
def hawkesn_pure_birth_mean(mu: float, population: int, t: Any) -> NDArray[np.float64]:
    """E[N_t] = N (1 - e^{-mu t / N}) for HawkesN with no self-excitation
    (kappa = 0) and no seed events: then N_t is a pure birth process with rate
    mu (1 - n/N), whose mean obeys dE/dt = mu (1 - E/N)."""
    return np.asarray(population * (1.0 - np.exp(-mu * np.asarray(t, np.float64) / population)))


# ------------------------------------------- echo-chamber radicalization
def power_law_activity_mean(gamma: float, epsilon: float) -> float:
    """Mean of an activity with density proportional to a^-gamma on [epsilon, 1]:
    <a> = (1-gamma)/(2-gamma) (1 - eps^(2-gamma)) / (1 - eps^(1-gamma))
    (Baumann et al. 2020, Supplemental Material, below Eq. 6).  The cases
    gamma = 1 and gamma = 2, where that expression is 0/0, are their limits."""
    g, e = float(gamma), float(epsilon)
    if g == 1.0:
        return (1.0 - e) / -math.log(e)
    if g == 2.0:
        return -math.log(e) / (1.0 / e - 1.0)
    return float((1.0 - g) / (2.0 - g) * (1.0 - e ** (2.0 - g)) / (1.0 - e ** (1.0 - g)))


def radicalization_mean_field_rate(k: float, alpha: float, m: int, r: float, mean_activity: float,
                                   n: int | None = None) -> float:
    """Growth rate of a small common opinion in the mean-field approximation
    without homophily: K alpha m (1+r) <a> - 1, the quantity whose zero is the
    source's Eq. (3) (Baumann et al. 2020).  With ``n`` it is multiplied as in
    the Supplemental Material, Eq. (9): (N-1)/N K alpha m (1+r) <a> - 1.

    The approximation replaces the network by its time average (valid when the
    network changes much faster than the opinions, i.e. for dt -> 0) and every
    activity by the mean activity, so it describes the simulation only when all
    activities are equal.  The factor (N-1)/N of Eq. (9) comes from the source's
    contact probability m/N; since the m targets are distinct *other* agents the
    probability is m/(N-1) and the factor is absent.
    """
    factor = 1.0 if n is None else (n - 1) / n
    return factor * k * alpha * m * (1.0 + r) * mean_activity - 1.0


def radicalization_alpha_c(k: float, m: int, r: float, mean_activity: float,
                           n: int | None = None) -> float:
    """Critical controversialness above which the neutral consensus is unstable,
    in the same approximation: alpha_c = 1 / ((1+r) K m <a>) (Baumann et al.
    2020, Eq. 3), times N/(N-1) when ``n`` is given (Supplemental Material, Eq. 10)."""
    ac = 1.0 / ((1.0 + r) * k * m * mean_activity)
    return ac if n is None else ac * n / (n - 1)


def radicalization_rate_from_activities(k: float, alpha: float, m: int, r: float,
                                        activity: Any) -> float:
    """Growth rate of small opinions without homophily for the given activities,
    keeping each node's own activity: K alpha lambda_max - 1, with lambda_max the
    largest eigenvalue of the time-averaged matrix <A_ij> = (m/(N-1)) (r a_i + a_j),
    i != j.

    This is our own step from the source's Eq. (5) (Supplemental Material), which
    the source then simplifies by averaging over activities (its Eq. 6); it is
    not printed there.  Two differences from Eq. (5) as printed: m/(N-1) instead
    of m/N, because the m targets are chosen among the N-1 other nodes, and no
    self-input.  The probability that both directions of a pair are drawn in the
    same step (of order (m/N)^2) is neglected, as in the source.  With equal
    activities it reduces to K alpha m (1+r) a - 1, the source's Eq. (9) without
    its factor (N-1)/N.  Like Eq. (9) it holds for a network that changes much
    faster than the opinions (dt -> 0).
    """
    a = np.asarray(activity, np.float64)
    n = a.size
    if not np.any(a > 0):
        return -1.0
    # <A> v = (m/(N-1)) [r a sum(v) + (a.v) 1 - (1+r) a v]; the matrix is non-negative,
    # so power iteration converges to its largest eigenvalue
    v = np.full(n, 1.0 / math.sqrt(n))
    lam = 0.0
    for _ in range(100_000):
        w = (m / (n - 1)) * (r * a * v.sum() + float(a @ v) - (1.0 + r) * a * v)
        new = float(np.linalg.norm(w))
        v = w / new
        if abs(new - lam) <= 1e-14 * new:
            lam = new
            break
        lam = new
    return k * alpha * lam - 1.0
# -------------------------------------------------------- majority rule
def majority_rule_map(p: Any, shares: Any, tie_in_favour: bool = False) -> NDArray[np.float64]:
    """Support after one cycle of discussions, P+(t+1), given support ``p`` now
    (Galam 2002, Eq. 4), for an infinite population.

    ``shares[k - 1]`` is the probability that a person sits in a group of size
    ``k``.  A group of size k ends up in favour when more than k/2 of its
    members were; an even group split in half goes against (the paper's rule)
    unless ``tie_in_favour``.
    """
    from scipy.stats import binom

    x = np.asarray(p, np.float64)
    out = np.zeros_like(x)
    for k, a in enumerate(np.asarray(shares, np.float64), 1):
        if a > 0:
            need = k // 2 if (k % 2 or not tie_in_favour) else k // 2 - 1  # win with more than `need`
            out = out + a * binom.sf(need, k, x)
    return np.asarray(out)


def majority_rule_faith_point(shares: Any) -> float:
    """The unstable fixed point of :func:`majority_rule_map` strictly between
    0 and 1 (Galam's "faith point"): support below it falls to 0, support
    above it grows.

    Returns 1.0 when there is no such point and the map lies below the
    diagonal, so that any support short of unanimity falls to 0 (for example
    Galam's Eq. 7 with at least half of the people in pairs).  Raises if all
    groups have one member.

    Support above the faith point grows to 1 when ``shares[0] + 2 * shares[1] < 1``
    (:func:`majority_rule_unanimity_is_stable`).  Otherwise unanimity is itself
    unstable and support settles at a second fixed point just below 1; the
    paper's statement that the stable fixed points are always 0 and 1 does not
    cover that case.
    """
    from scipy.optimize import brentq

    a = np.asarray(shares, np.float64)
    if a.size == 0 or a[1:].sum() <= 0:
        raise ValueError("with groups of one member only, every level of support is a fixed point")

    def g(x: float) -> float:
        return float(majority_rule_map(x, a)) - x

    grid = np.linspace(0.0, 1.0, 4001)[1:-1]
    vals = majority_rule_map(grid, a) - grid
    rising = np.flatnonzero((vals[:-1] < 0) & (vals[1:] >= 0))
    if rising.size > 1:
        raise ValueError("several unstable fixed points between 0 and 1")
    if rising.size == 1:
        i = int(rising[0])
        return float(grid[i + 1]) if vals[i + 1] == 0 else float(brentq(g, grid[i], grid[i + 1], xtol=1e-14))
    if np.all(vals < 0):
        return 1.0
    raise ValueError("no unstable fixed point between 0 and 1 and the map is not below the diagonal")


def majority_rule_unanimity_is_stable(shares: Any) -> bool:
    """Whether full support (P+ = 1) is a stable fixed point of
    :func:`majority_rule_map`.  The slope of the map at 1 is
    ``shares[0] + 2 * shares[1]`` (groups of three or more contribute nothing),
    so unanimity is stable when that is below 1."""
    a = np.asarray(shares, np.float64)
    return bool(a[0] + 2.0 * (a[1] if a.size > 1 else 0.0) < 1.0)
# --------------------------------------------------------------- Vicsek
def vicsek_random_headings_order(n: int) -> tuple[float, float]:
    """Order parameter v_a = |sum of N unit vectors| / N when the N headings are
    independent and uniform on the circle, which is the Vicsek model at maximal
    noise (eta = 2 pi), at every step and whatever the positions.

    Returns (root mean square, mean).  E[v_a^2] = 1/N exactly, for every N (the
    cross terms of the squared sum vanish).  The mean, sqrt(pi / (4N)), is the
    large-N value: v_a sqrt(N) then follows a Rayleigh distribution.
    """
    return 1.0 / math.sqrt(n), math.sqrt(math.pi / (4.0 * n))


def vicsek_order_upper_bound(eta: float, n: int) -> float:
    """Upper bound on the root mean square (hence on the mean) of the Vicsek
    order parameter at any step after the first: sqrt(s^2 + (1 - s^2) / N) with
    s = sin(eta/2) / (eta/2).

    Each heading is a direction phi_i fixed by the previous step plus an
    independent angle uniform on [-eta/2, eta/2], whose mean unit vector has
    length s.  Averaging over the noise, E[v_a^2] = s^2 |m|^2 + (1 - s^2)/N,
    where m is the mean of the unit vectors of the phi_i and |m| <= 1.  The
    bound is reached when all particles share one phi (perfect local agreement).
    """
    s = 1.0 if eta == 0 else math.sin(eta / 2.0) / (eta / 2.0)
    return math.sqrt(s * s + (1.0 - s * s) / n)
# ------------------------------------------------------- network solves
def uniform_lattice_conductance(rows: int, cols: int) -> float:
    """Conductance between the first and last row of a ``rows`` x ``cols``
    square lattice of unit resistors with free sides: ``cols`` independent
    chains of ``rows - 1`` resistors in series, because by symmetry no current
    flows along the rows.  Exact; this is the undiluted (p = 1) network of the
    random fuse model."""
    if rows < 2 or cols < 1:
        raise ValueError("needs at least two rows and one column")
    return cols / (rows - 1)


def auction_value_bound(n_persons: int, epsilon: float) -> float:
    """Largest amount by which the total value of the assignment found by the
    auction algorithm can fall short of the best possible: N x epsilon
    (Bertsekas 1988, Proposition 1).  For whole-number values a shortfall
    below 1 means the assignment is the best one."""
    return n_persons * epsilon
# --------------------------------------------------------------- Hawkes
def hawkes_branching_ratio(alpha: float, beta: float) -> float:
    """n = alpha / beta: the mean number of events one event triggers directly,
    for excitation alpha exp(-beta t) (Laub, Taimre, Pollett 2015, Eq. 5)."""
    return alpha / beta


def hawkes_stationary_rate(lam: float, alpha: float, beta: float) -> float:
    """Long-run mean event rate lam / (1 - n) of one stream, for n = alpha/beta < 1
    (Laub et al. 2015, Eqs. 6 and 7)."""
    n = alpha / beta
    if n >= 1.0:
        raise ValueError("the mean rate is finite only for alpha < beta")
    return lam / (1.0 - n)


def hawkes_mean_count(lam: float, alpha: float, beta: float, t: Any) -> NDArray[np.float64]:
    """E[N(t)] for one stream started at time 0 with no earlier events.

    Not printed in the source; it follows from two things that are.  The
    intensity obeys d lambda* = beta (lam - lambda*) dt + alpha dN (Sec. 3.2) and
    E[dN] = E[lambda*] dt (Sec. 3.3), so g = E[lambda*] solves
    g' = beta lam - (beta - alpha) g with g(0) = lam, and E[N(t)] is its integral.
    For alpha < beta, g tends to lam / (1 - n), the source's Eq. (6).
    """
    t = np.asarray(t, np.float64)
    rate = beta - alpha
    if rate == 0.0:
        return np.asarray(lam * t + 0.5 * beta * lam * t**2)
    g_inf = beta * lam / rate
    return np.asarray(g_inf * t + (lam - g_inf) * (1.0 - np.exp(-rate * t)) / rate)


def hawkes_network_branching_ratio(graph: StaticGraph, alpha: float, alpha_cross: float,
                                   beta: float) -> float:
    """Largest eigenvalue of the matrix of mean direct offspring between streams,
    (alpha I + alpha_cross A) / beta, with A the (weighted) adjacency matrix.

    The source states the condition n < 1 for one stream (Eq. 5 and Sec. 3.3);
    for several streams the same argument applies to this matrix (an event has
    alpha_ij / beta direct offspring in stream i on average), a step the source
    does not print.
    """
    return (alpha + alpha_cross * metrics.spectral_radius(graph)) / beta


def hawkes_network_mean_counts(graph: StaticGraph, lam: Any, alpha: float, alpha_cross: float,
                               beta: float, t: float) -> NDArray[np.float64]:
    """E[N_i(t)] for every node, started at time 0 with no earlier events.

    The several-stream form of :func:`hawkes_mean_count`: with G = (alpha I +
    alpha_cross A) / beta the mean intensities solve g' = beta (lam - (I - G) g),
    g(0) = lam.  For spectral radius below 1 they tend to (I - G)^-1 lam, which
    reduces to the source's Eq. (7) for one stream.  Not printed in the source.
    Dense linear algebra: for small graphs.
    """
    from scipy.linalg import expm, solve

    n = graph.n_nodes
    lam_v = np.broadcast_to(np.asarray(lam, np.float64), (n,))
    m = beta * (np.eye(n) - (alpha * np.eye(n) + alpha_cross * graph.to_scipy().toarray().T) / beta)
    g_inf = solve(m, beta * lam_v)
    # integral of g_inf + expm(-m s)(lam - g_inf) over [0, t]
    return np.asarray(g_inf * t + solve(m, (np.eye(n) - expm(-m * t)) @ (lam_v - g_inf)))


# ------------------------------------------------------------- Kuramoto
def kuramoto_density(frequencies: str, width: float) -> Any:
    """The density g(omega) of a named frequency distribution, centred on 0."""
    if frequencies == "lorentzian":
        return lambda w: width / (np.pi * (np.asarray(w) ** 2 + width**2))
    if frequencies == "gaussian":
        return lambda w: np.exp(-0.5 * (np.asarray(w) / width) ** 2) / (width * np.sqrt(2 * np.pi))
    if frequencies == "uniform":
        return lambda w: np.where(np.abs(w) <= width, 0.5 / width, 0.0)
    raise ValueError(f"no density for frequencies {frequencies!r}")


def kuramoto_critical_coupling(frequencies: str, width: float) -> float:
    """lambda_c = 2 / (pi g(0)) for the complete graph with coupling lambda / N,
    N -> infinity, and a symmetric one-humped g (Rodrigues et al. 2015, Eq. 9)."""
    return 2.0 / (np.pi * float(kuramoto_density(frequencies, width)(0.0)))


def kuramoto_order_parameter(coupling: float, frequencies: str, width: float) -> float:
    """The order parameter R of the partially synchronised state on the complete
    graph (coupling lambda / N, N -> infinity): the positive solution of
    1 = lambda * integral over [-pi/2, pi/2] of cos^2(x) g(lambda R sin x) dx
    (Rodrigues et al. 2015, Eq. 8), or 0 at or below the critical coupling.

    For Lorentzian frequencies of half-width D the integral can be done in closed
    form and gives R = sqrt(1 - 2 D / lambda) = sqrt(1 - lambda_c / lambda);
    that closed form is not printed in the source and is not used here.
    Meant for one-humped densities (Lorentzian, Gaussian), for which the
    solution is unique.
    """
    from scipy.integrate import quad
    from scipy.optimize import brentq

    if coupling <= kuramoto_critical_coupling(frequencies, width):
        return 0.0
    g = kuramoto_density(frequencies, width)

    def gap(r: float) -> float:
        value, _err = quad(lambda x: np.cos(x) ** 2 * float(g(coupling * r * np.sin(x))),
                           -np.pi / 2, np.pi / 2, limit=200, epsabs=1e-13, epsrel=1e-13)
        return coupling * value - 1.0

    return float(brentq(gap, 1e-12, 1.0, xtol=1e-14))


def kuramoto_network_critical_coupling(graph: StaticGraph, frequencies: str,
                                       width: float) -> dict[str, float]:
    """Two approximations of the critical coupling on a network with constant
    coupling (Rodrigues et al. 2015): ``eigenvalue`` = lambda_c^KM / (largest
    adjacency eigenvalue) (Eq. 26) and ``mean-field`` = lambda_c^KM <k> / <k^2>
    (Eq. 37), with lambda_c^KM = 2 / (pi g(0)).  Both assume a well-connected
    network without communities; neither is exact."""
    base = kuramoto_critical_coupling(frequencies, width)
    k1, k2 = metrics.degree_moments(graph)
    return {"eigenvalue": base / metrics.spectral_radius(graph), "mean-field": base * k1 / k2}


def kuramoto_pair_phase_difference(omega_1: float, omega_2: float, coupling: float) -> float:
    """Two linked oscillators lock when |omega_1 - omega_2| <= 2 lambda, with
    constant phase difference theta_1 - theta_2 = arcsin((omega_1 - omega_2) / (2 lambda))
    and common frequency (omega_1 + omega_2) / 2 (Rodrigues et al. 2015,
    Eqs. 121-124 without delay).  Then r = cos(difference / 2)."""
    x = (omega_1 - omega_2) / (2.0 * coupling)
    if abs(x) > 1.0:
        raise ValueError("the two oscillators do not lock: |omega_1 - omega_2| > 2 * coupling")
    return math.asin(x)


def hawkes_count_variance(lam: float, alpha: float, beta: float, t: float) -> float:
    """Variance of the number of events in a window of length t of one stationary
    stream (alpha < beta).

    From the covariance density of Laub et al. 2015, Theorem 2,
    R(tau) = alpha beta lam (2 beta - alpha) exp(-(beta - alpha) tau) / (2 (beta - alpha)^2),
    and the mean rate lam* of Eq. (7): Var = lam* t + 2 * integral over [0, t] of
    (t - tau) R(tau) d tau.  The integration is ours.  For large t it tends to
    lam t / (1 - n)^3, the variance in the source's Theorem 1.
    """
    gap = beta - alpha
    if gap <= 0.0:
        raise ValueError("the stream is stationary only for alpha < beta")
    c = alpha * beta * lam * (2.0 * beta - alpha) / (2.0 * gap**2)
    return beta * lam / gap * t + 2.0 * c * (t / gap - (1.0 - math.exp(-gap * t)) / gap**2)
# ------------------------------------------------------ payment clearing
def minimum_outside_assets(graph: StaticGraph) -> NDArray[np.float64]:
    """The outside assets each node needs to meet its obligations when every
    other node pays in full: max(0, owed - owing to it) (Rogers & Veraart 2013,
    Sec. 5, the vector they call xi).  A node with less is insolvent in the
    first round.  Edge u -> v of weight w: u owes v the amount w."""
    a = graph.to_scipy()
    owed = np.asarray(a.sum(axis=1), np.float64).ravel()
    due = np.asarray(a.sum(axis=0), np.float64).ravel()
    return np.asarray(np.maximum(0.0, owed - due), np.float64)


def rogers_veraart_circular(a: float, eps: float, gamma: float, alpha: float,
                            beta: float) -> tuple[tuple[float, float], bool]:
    """Greatest clearing payments of the two-bank circular system of Rogers &
    Veraart (2013, Sec. 5.1): bank 1 owes ``a`` to bank 2, bank 2 owes
    ``a + eps`` to bank 1, outside assets ``gamma (1 - eps, 1 + eps)``, valid
    for ``0 < gamma < eps / (1 + eps)`` (their condition 12: bank 2 defaults).

    Returns the payments and whether bank 1 defaults too, which by Lemma 5.2
    happens exactly when ``gamma < a (1 - beta) / (alpha (1 + eps) + 1 - eps)``.
    If it does, the payments are Eq. (15).  If not, bank 1 pays ``a`` and bank 2
    pays ``beta a + alpha gamma (1 + eps)``, as its Definition 2.6 and the proof
    of the lemma give; the working paper's Eq. (14) prints ``a`` in place of
    ``beta a``, which agrees only for beta = 1.
    """
    if not 0.0 < gamma < eps / (1.0 + eps):
        raise ValueError("the formulas hold for 0 < gamma < eps / (1 + eps)")
    contagion = gamma < a * (1.0 - beta) / (alpha * (1.0 + eps) + 1.0 - eps)
    if contagion:
        c = alpha * gamma / (1.0 - beta * beta)
        return (c * (beta * (1.0 + eps) + 1.0 - eps), c * (1.0 + eps + beta * (1.0 - eps))), True
    return (a, beta * a + alpha * gamma * (1.0 + eps)), False


def rogers_veraart_star(n_pairs: int, a: float, gamma: float, alpha: float,
                        beta: float) -> tuple[tuple[float, float, float], bool]:
    """Greatest clearing payments of the star system of Rogers & Veraart (2013,
    Sec. 5.2) with 2 ``n_pairs`` + 1 banks: the centre owes ``a`` to each of
    ``n_pairs`` banks that owe nothing, and ``n_pairs`` other banks owe ``a``
    each to the centre; outside assets are ``gamma`` times 1 (centre), 1 - a
    (creditors of the centre) and 1 + a (debtors of the centre); valid for
    ``0 < gamma < a / (1 + a)`` (their condition 16: the debtors default).

    Returns the total payments of (centre, a creditor, a debtor) and whether
    the centre defaults, which by Lemma 5.6 happens exactly when
    ``alpha < (a N - gamma) / (N gamma (1 + a))``; then the payments are
    Eq. (20).  Otherwise the centre pays all it owes, ``N a`` (Eq. 18 prints
    ``a``, the amount for the three-bank case N = 1 the lemma is written for).
    """
    if not 0.0 < gamma < a / (1.0 + a):
        raise ValueError("the formulas hold for 0 < gamma < a / (1 + a)")
    debtor = alpha * gamma * (1.0 + a)
    contagion = alpha < (a * n_pairs - gamma) / (n_pairs * gamma * (1.0 + a))
    if contagion:
        return (n_pairs * beta * debtor + alpha * gamma, 0.0, debtor), True
    return (n_pairs * a, 0.0, debtor), False
# ------------------------------------------------------------- queueing
def supermarket_tail(arrival_rate: float, choices: int, i: Any) -> NDArray[np.float64]:
    """Share of servers with at least ``i`` customers at the fixed point of the
    supermarket model in the limit of infinitely many servers:
    s_i = lambda^((d^i - 1)/(d - 1)) for d >= 2 (Mitzenmacher 2001, Lemma 2) and
    lambda^i for d = 1 (independent M/M/1 queues, exact for any number of servers)."""
    i = np.asarray(i, dtype=float)
    expo = i if choices == 1 else (float(choices) ** i - 1.0) / (choices - 1.0)
    return np.asarray(float(arrival_rate) ** expo, np.float64)


def supermarket_expected_time(arrival_rate: float, choices: int) -> float:
    """Expected time a customer spends in the supermarket system at the fixed
    point of the infinite-server limit: T_d = sum_{i>=1} lambda^((d^i - d)/(d - 1))
    (Mitzenmacher 2001, Corollary 2); for d = 1 it is 1/(1 - lambda), exact for
    any number of servers."""
    if choices == 1:
        return 1.0 / (1.0 - arrival_rate)
    total, i = 0.0, 1
    while True:
        term = float(float(arrival_rate) ** ((float(choices) ** i - choices) / (choices - 1.0)))
        total += term
        if term < 1e-17 * total:
            return total
        i += 1


def priority_list_random_wait(list_length: int, tau: Any) -> NDArray[np.float64]:
    """Probability that a task waits exactly ``tau`` steps in the priority-list
    model when the executed task is always chosen at random (p = 0): each task
    on a list of L is executed with probability 1/L per step, so the wait is
    geometric, (1/L)(1 - 1/L)^(tau - 1), with mean L.  Exact; own derivation
    (Barabasi 2005 states only that the distribution is exponential)."""
    tau = np.asarray(tau, dtype=float)
    q = 1.0 / list_length
    return np.asarray(q * (1.0 - q) ** (tau - 1.0), np.float64)


def priority_list_at_once(list_length: int, step: Any) -> NDArray[np.float64]:
    """Probability that the task added at time step ``step`` (1, 2, ...) is
    executed at the very next step when the highest priority is always executed
    (p = 1) and the list started with L fresh tasks: (step + 1)/(L + step).

    Own derivation, exact: the L - 1 tasks left on the list are the L - 1
    lowest of the L + step - 1 priorities drawn before, and the new task is
    executed next if and only if it exceeds all of them, that is, if it is not
    among the L - 1 lowest of the L + step priorities drawn so far."""
    step = np.asarray(step, dtype=float)
    return np.asarray((step + 1.0) / (list_length + step), np.float64)
# ------------------------------------------------------------- sandpile
def btw_reported_exponents() -> dict[str, float]:
    """Exponents printed by Bak, Tang and Wiesenfeld (1987, p. 383) for their
    two-dimensional array (50 x 50, 200 samples).  These are slopes read from
    log-log plots of simulation results, not derived values:

    * ``size``: D(s) ~ s^-0.98 for the number s of sites an avalanche reaches;
    * ``lifetime``: D(t) ~ t^-0.42 for the lifetime t, each avalanche weighted by s/t.

    The size slope is reproduced in ``tests/verification/test_e7_sandpile.py``;
    the lifetime slope is not (this implementation gives about 0.5).
    """
    return {"size": 0.98, "lifetime": 0.42}


# ----------------------------------------------------- swing equation
def swing_synchronous_frequency(power: Any, damping: Any) -> float:
    """The common velocity of a phase-locked state of
    d2 theta_i/dt2 = P_i - alpha_i d theta_i/dt + K sum_j a_ij sin(theta_j - theta_i)
    (Filatrella et al. 2008, Eq. 20) on an undirected network: sum(P) / sum(alpha).

    Own derivation, exact: in a locked state all velocities are equal and all
    accelerations vanish; summing the equations over the nodes cancels the
    coupling terms in pairs.  ``power`` and ``damping`` hold one value per node.
    """
    return float(np.sum(power) / np.sum(damping))


def swing_mean_frequency(t: Any, mean_power: float, damping: float,
                         mean_velocity_0: float = 0.0) -> NDArray[np.float64]:
    """The average velocity over the nodes at time t when every node has the same
    damping alpha, on any undirected network and for any coupling:
    P/alpha + (v0 - P/alpha) exp(-alpha t), with P the mean power.

    Own derivation, exact: summing Eq. 20 of Filatrella et al. (2008) over the
    nodes cancels the coupling, leaving a linear equation for the mean velocity.
    """
    level = mean_power / damping
    return np.asarray(level + (mean_velocity_0 - level) * np.exp(-damping * np.asarray(t, float)))


def swing_free_rotor(t: Any, power: float, damping: float, theta_0: float = 0.0,
                     velocity_0: float = 0.0) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Phase and velocity of one machine without lines (K = 0), the solution of
    d2 theta/dt2 = P - alpha d theta/dt:
    velocity = P/alpha + (v0 - P/alpha) e^{-alpha t},
    theta = theta0 + (P/alpha) t + (v0 - P/alpha)(1 - e^{-alpha t})/alpha."""
    t = np.asarray(t, float)
    level = power / damping
    decay = np.exp(-damping * t)
    return (np.asarray(theta_0 + level * t + (velocity_0 - level) * (1.0 - decay) / damping),
            np.asarray(level + (velocity_0 - level) * decay))


def swing_star_locked_difference(consumer_power: float, n_generators: int, coupling: float) -> float:
    """Phase of each generator minus the phase of the consumer in the locked state
    of one consumer joined to ``n_generators`` identical generators that together
    supply what it takes (the circuit of Filatrella et al. 2008, Fig. 3a and
    Eq. 21, for two generators): arcsin(-P_consumer / (n K)).

    From Eq. 21 at rest: 0 = P_consumer + n K sin(theta_generator - theta_consumer).
    Raises ``ValueError`` when the lines cannot carry the power (|P| > n K).
    """
    x = -consumer_power / (n_generators * coupling)
    if abs(x) > 1.0:
        raise ValueError("no locked state: the consumer takes more than the lines can carry")
    return math.asin(x)


# ------------------------------------------------- replicator dynamics
def _payoff_matrix(payoff: Any) -> NDArray[np.float64]:
    a = np.asarray(payoff, np.float64)
    if a.ndim == 1:
        n = math.isqrt(a.size)
        if n * n != a.size:
            raise ValueError("the payoff matrix must be square")
        a = a.reshape(n, n)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("the payoff matrix must be square")
    return a


def replicator_interior_equilibrium(payoff: Any) -> NDArray[np.float64] | None:
    """The equilibrium of the linear game with every strategy present: the state p
    with all p_i > 0 at which all fitnesses (A p)_i are equal (Taylor and Jonker
    1978, Sec. 2).  Solves A p = c 1, sum(p) = 1 for (p, c).  Returns ``None``
    when there is no such state or it is not unique."""
    a = _payoff_matrix(payoff)
    n = a.shape[0]
    m = np.zeros((n + 1, n + 1))
    m[:n, :n], m[:n, n], m[n, :n] = a, -1.0, 1.0
    rhs = np.zeros(n + 1)
    rhs[n] = 1.0
    if abs(np.linalg.det(m)) < 1e-12 * max(1.0, float(np.abs(a).max())) ** n:
        return None
    p = np.linalg.solve(m, rhs)[:n]
    return np.asarray(p) if np.all(p > 0) else None


def replicator_stability_eigenvalues(payoff: Any, p: Any) -> NDArray[np.complex128]:
    """Eigenvalues, on the subspace sum(x) = 0, of the linearisation of
    ds_i/dt = s_i [(A s)_i - s A s] about an equilibrium p with every strategy
    present: the matrix G with g_ij = p_i [a_ij - (pA)_j] (Taylor and Jonker 1978,
    Sec. 4).  p is strictly stable when all real parts are negative.

    The restriction to sum(x) = 0 is done as in the source: subtract the last
    column from every column and drop the last row and column."""
    a = _payoff_matrix(payoff)
    p = np.asarray(p, np.float64)
    g = p[:, None] * (a - (p @ a)[None, :])
    reduced = (g - g[:, [-1]])[:-1, :-1]
    return np.asarray(np.linalg.eigvals(reduced), np.complex128)


def replicator_is_regular_ess(payoff: Any, p: Any) -> bool:
    """Whether an equilibrium p with every strategy present is a regular ESS of
    the linear game: x A x < 0 for every x != 0 with sum(x) = 0 (Taylor and Jonker
    1978, Sec. 2, definition of a regular ESS, with full support).  Tested through
    the symmetric part of A restricted to that subspace being negative definite."""
    a = _payoff_matrix(payoff)
    n = a.shape[0]
    # columns: an orthonormal basis of the vectors that sum to zero
    basis = np.linalg.svd(np.ones((1, n)))[2][1:].T
    return bool(np.linalg.eigvalsh(basis.T @ (a + a.T) @ basis / 2.0).max() < 0)


def replicator_constant_advantage(t: Any, share_0: float, advantage: float) -> NDArray[np.float64]:
    """Share of strategy 1 of two when its fitness exceeds the other's by a
    constant d whatever the mix (payoff rows (a, a) and (b, b), d = a - b):
    Eq. 2 of Taylor and Jonker (1978) becomes ds/dt = d s (1 - s), whose solution
    is s(t) = s0 e^{dt} / (1 - s0 + s0 e^{dt})."""
    grow = np.exp(advantage * np.asarray(t, float))
    return np.asarray(share_0 * grow / (1.0 - share_0 + share_0 * grow))
# ------------------------------------------------------- core percolation
def _core_from_degrees(pk: NDArray[np.float64]) -> dict[str, float]:
    """Liu, Csóka, Zhou, Pósfai (2012), Eqs. (1)-(5), for the degree distribution ``pk``."""
    k = np.arange(pk.size, dtype=np.float64)
    c = float(k @ pk)
    if c == 0.0:
        return {"alpha": 1.0, "beta": 0.0, "n_core": 0.0, "l_core": 0.0}
    q = k[1:] * pk[1:] / c  # Q(k + 1) for k = 0, 1, ...

    def a(x: float) -> float:
        return float(np.polynomial.polynomial.polyval(1.0 - x, q))

    def g(x: float) -> float:
        return float(np.polynomial.polynomial.polyval(x, pk))

    alpha = _smallest_fixed_point(lambda x: a(a(x)), max_iter=200_000)
    beta = 1.0 - a(alpha)
    gap = max(1.0 - beta - alpha, 0.0)
    n_core = max(g(1.0 - alpha) - g(beta) - c * gap * alpha, 0.0)
    return {"alpha": alpha, "beta": beta, "n_core": n_core, "l_core": 0.5 * c * gap * gap}


def core_percolation(graph: StaticGraph) -> dict[str, float]:
    """Core of an uncorrelated random network with the degree distribution of
    ``graph`` (Liu, Csóka, Zhou, Pósfai 2012, Eqs. 1-5): ``alpha`` is the
    smallest fixed point of A(A(x)) with A(x) = sum_k Q(k + 1) (1 - x)^k and
    Q(k) = k P(k) / c; ``beta`` = 1 - A(alpha); ``n_core`` = G(1 - alpha) -
    G(beta) - c (1 - beta - alpha) alpha is the fraction of nodes in the core
    and ``l_core`` = (c / 2) (1 - alpha - beta)^2 the number of core edges per
    node.  Infinite-size limit; the iteration is slow close to the threshold."""
    counts = np.bincount(graph.out_degree).astype(np.float64)
    return _core_from_degrees(counts / counts.sum())


def core_percolation_poisson(c: float) -> dict[str, float]:
    """As :func:`core_percolation` for Poisson degrees of mean ``c`` (Erdős–Rényi
    graphs), where A(x) = exp(-c x) and n_core = (1 - beta - alpha)(1 - c alpha)
    (the paper's simplification of Eq. 4).  The core appears at c = e."""
    alpha = _smallest_fixed_point(lambda x: math.exp(-c * math.exp(-c * x)), max_iter=5_000_000)
    beta = 1.0 - math.exp(-c * alpha)
    gap = max(1.0 - beta - alpha, 0.0)
    return {"alpha": alpha, "beta": beta, "n_core": max(gap * (1.0 - c * alpha), 0.0),
            "l_core": 0.5 * c * gap * gap}


# --------------------------------------------------- directed percolation
def directed_percolation_critical_points() -> dict[str, float]:
    """Critical probabilities of directed percolation on the diagonal square
    lattice (one space and one time dimension), from Table 1 of Hinrichsen
    (2000): numerical estimates, 0.6447001(1) for bonds and 0.705489(4) for sites."""
    return {"bond": 0.6447001, "site": 0.705489}


def directed_percolation_exponents() -> dict[str, float]:
    """Critical exponents of directed percolation in one space dimension, from
    Table 2 of Hinrichsen (2000) (numerical estimates).  At the critical point
    a cluster grown from one site survives t steps with probability ~ t^-delta
    and has ~ t^theta active sites at step t, averaged over all runs."""
    return {"beta": 0.276486, "nu_perp": 1.096854, "nu_par": 1.733847, "z": 1.580745,
            "delta": 0.159464, "theta": 0.313686}


def domany_kinzel_probabilities(p: float, element: str = "bond") -> tuple[float, float]:
    """Probabilities (p1, p2) that a site of the diagonal square lattice becomes
    active when one or both of its two predecessors are active (Hinrichsen 2000,
    Eq. 82 and the text below Eq. 83): (p, p (2 - p)) for directed bond
    percolation, (p, p) for directed site percolation."""
    if element not in ("bond", "site"):
        raise ValueError("element must be 'bond' or 'site'")
    return (p, p * (2.0 - p)) if element == "bond" else (p, p)


# --------------------------------------------------- invasion percolation
def invasion_percolation_reported() -> dict[str, dict[str, float]]:
    """Numbers printed by Wilkinson and Willemsen (1983) for the site version.

    ``pc``: thresholds of ordinary site percolation they quote (Table 1).
    ``a``: exponent of the invader fraction at breakthrough without trapping,
    S_I ~ L^-a (Eq. 2.1, Table 2); ``a_trapping``: the same with trapping
    (Eq. 2.9, Table 2).  The exponents are fits to their simulations
    (L up to 100 in two dimensions, 30 in three); they give the error of ``a``
    as of order 0.02.
    """
    return {
        "honeycomb": {"pc": 0.6962, "a": 0.10, "a_trapping": 0.18},
        "square": {"pc": 0.5923, "a": 0.12, "a_trapping": 0.18},
        "triangular": {"pc": 0.5000, "a": 0.11, "a_trapping": 0.12},
        "simple cubic": {"pc": 0.3115, "a": 0.48, "a_trapping": 0.48},
    }
# ------------------------------------------- opinions changed pair by pair
def deffuant_variance_factor(mu: float, n: int) -> float:
    """Factor by which one meeting multiplies the expected variance of the
    opinions in the Deffuant-Weisbuch model while every pair is within the
    threshold and any two of the ``n`` agents can meet: 1 - 4 mu (1 - mu)/(n - 1).

    Own derivation, exact.  A meeting of i and j keeps x_i + x_j and lowers the
    sum of squared deviations from the mean by 2 mu (1 - mu) (x_i - x_j)^2; the
    mean of (x_i - x_j)^2 over the pairs is 2 n V/(n - 1) for variance V (with
    divisor n).  The mean opinion itself never changes.  After t meetings the
    expected variance is the starting variance times the factor to the power t.
    """
    if n < 2:
        raise ValueError("needs at least two agents")
    return 1.0 - 4.0 * mu * (1.0 - mu) / (n - 1)


def deffuant_peak_estimate(d: float) -> float:
    """The source's 'rough evaluation' of the largest number of opinion peaks
    left by the Deffuant-Weisbuch model with threshold ``d`` when opinions start
    uniform on [0, 1] and any two agents can meet: 1/(2d) (Deffuant et al. 2000,
    Sec. 2.2: peaks at least 2d apart and at least d from 0 and 1).  An estimate
    'in accordance with' the source's Fig. 4, not a derived bound."""
    return 1.0 / (2.0 * d)


def naming_game_words_invented(n: int, games: float | None = None) -> float:
    """Expected number of words invented in the first ``games`` games of the
    naming game with ``n`` agents (all games when ``games`` is None).

    Own derivation, exact.  A word is invented exactly when the speaker has
    never played before, as speaker or hearer; an agent is absent from each
    earlier game with probability 1 - 2/n, so game s + 1 brings an invention
    with probability (1 - 2/n)^s.  The sum over all games is n/2, the value the
    source gives for the average maximum of the number of different words
    (Baronchelli et al. 2006, caption of Fig. 2).
    """
    if n < 2:
        raise ValueError("needs at least two agents")
    if games is None:
        return n / 2.0
    return float((n / 2.0) * (1.0 - (1.0 - 2.0 / n) ** games))


def naming_game_early_success_rate(t: Any, n: int) -> NDArray[np.float64]:
    """S(t) = 3t/N^2: the probability that game t succeeds, before the
    transition to agreement (Baronchelli et al. 2006, Sec. 3 and inset of
    Fig. 2c).  The source reports it from simulations, without derivation."""
    return np.asarray(3.0 * np.asarray(t, dtype=float) / (n * n), np.float64)


def sznajd_half_chain_consensus(share: float) -> float:
    """Probability that one of the two interleaved halves of the chain (the
    odd-numbered sites, or the even-numbered ones) ends with all its members
    in a given opinion, in the Sznajd model with both rules: the share of that
    half holding the opinion at the start.

    Own derivation, exact.  Whether the drawn pair (i, i+1) agrees or not, site
    i-1 ends with the opinion of site i+1 and site i+2 with that of site i.
    Sites two apart therefore copy each other, each way with the same
    probability, which is a voter model on each half; the number of its members
    holding the opinion is a martingale and the half ends unanimous.
    """
    if not 0.0 <= share <= 1.0:
        raise ValueError("a share lies between 0 and 1")
    return float(share)


def sznajd_final_state_estimate(share_odd: float, share_even: float | None = None) -> dict[str, float]:
    """Estimated probabilities of the three final states of the Sznajd model
    (both rules) on a chain, from the shares of opinion B on the odd and on the
    even sites at the start: all B, all A, alternating.

    Each half ends all B with probability equal to its share
    (:func:`sznajd_half_chain_consensus`, exact).  The products returned here
    treat the two halves as independent, which they are not exactly (one
    update changes a site in each); what is exact is the difference
    P(all B) - P(all A) = share_odd + share_even - 1.  With both shares equal
    to c the estimate is c^2, (1 - c)^2 and 2c(1 - c): 0.25, 0.25, 0.5 at
    c = 0.5, the values the source reports for a random start, and close to
    its fit 1.02 c^2.12 of Fig. 5 (Sznajd-Weron and Sznajd 2000, Sec. 3).
    """
    a = float(share_odd)
    b = a if share_even is None else float(share_even)
    return {"all_B": a * b, "all_A": (1.0 - a) * (1.0 - b), "alternating": a * (1.0 - b) + b * (1.0 - a)}
# ------------------------------------------- imitation: voter-type models
def imitation_flip_probability(x: Any, q: float = 1.0, e: float = 0.0) -> NDArray[np.float64]:
    """f(x, q) = x^q + e [1 - x^q - (1 - x)^q]: the probability that a node of
    the q-voter model changes opinion when a fraction ``x`` of its neighbours
    disagree with it (Castellano, Muñoz, Pastor-Satorras 2009, Eq. 1).  For a
    whole number q it is the probability that q neighbours drawn with
    repetition all disagree, plus ``e`` times the probability that they are
    split.  q = 1 gives the voter model, f = x, whatever ``e``."""
    x = np.asarray(x, np.float64)
    return np.asarray(x ** q + e * (1.0 - x ** q - (1.0 - x) ** q), np.float64)


def q_voter_drift(x: Any, q: float, e: float) -> NDArray[np.float64]:
    """Drift v(x) = (1 - x) f(x, q) - x f(1 - x, q) of the fraction x of +1
    nodes on a fully connected network (Castellano et al. 2009, Eq. 8)."""
    x = np.asarray(x, np.float64)
    return np.asarray((1.0 - x) * imitation_flip_probability(x, q, e)
                      - x * imitation_flip_probability(1.0 - x, q, e), np.float64)


def q_voter_diffusion(x: Any, q: float, e: float, n: int) -> NDArray[np.float64]:
    """Diffusion coefficient D(x) = [(1 - x) f(x, q) + x f(1 - x, q)] / N
    (Castellano et al. 2009, Eq. 9)."""
    x = np.asarray(x, np.float64)
    return np.asarray(((1.0 - x) * imitation_flip_probability(x, q, e)
                       + x * imitation_flip_probability(1.0 - x, q, e)) / n, np.float64)


def q_voter_langevin_coefficients(q: float, e: float) -> tuple[float, float]:
    """(a, b) of the drift v(phi) = (1 - phi^2)(a phi - b phi^3) of the
    magnetisation phi = 2x - 1, to lowest order in phi (Castellano et al. 2009,
    Eqs. 15, 20, 21).  Mean field (fully connected network)."""
    a = 2.0 ** (1.0 - q) * (q - 1.0) - 2.0 * e * (1.0 - 2.0 ** (1.0 - q))
    b = (2.0 ** -q * (q - 1.0) * (q - 2.0) * (1.0 - q / 3.0)
         + 2.0 * e * (1.0 - 2.0 ** -q * (2.0 - q + q * q)))
    return float(a), float(b)


def q_voter_transition_points(q: float) -> tuple[float, float]:
    """(e1, e2) for the q-voter model on a fully connected network (Castellano
    et al. 2009, Eqs. 22-23): at e = e1 the coefficient a vanishes (the
    disordered state phi = 0 changes stability) and at e = e2 a = b (the
    consensus states phi = ±1 change stability).  For q > 1, e > max(e1, e2)
    is the disordered phase and e < min(e1, e2) the phase that orders into
    consensus.  Not defined at q = 1, where a = b = 0 for every e."""
    if q == 1.0:
        raise ValueError("at q = 1 the model is the voter model for every e: no transition")
    e1 = (q - 1.0) / (2.0 ** q - 2.0)
    e2 = ((q ** 3 / 3.0 - 2.0 * q * q + 17.0 * q / 3.0 - 4.0)
          / (2.0 ** (q + 2.0) - 2.0 * (4.0 - q + q * q)))
    return float(e1), float(e2)


def q_voter_exit_probability(x: Any, q: float, e: float, n: int, grid: int = 20001) -> NDArray[np.float64]:
    """Probability E(x) that a fully connected network of ``n`` nodes that
    starts with a fraction ``x`` of +1 nodes ends with all nodes +1, from the
    backward Fokker-Planck equation v E' + (D/2) E'' = 0 with E(0) = 0,
    E(1) = 1 (Castellano et al. 2009, Eq. 10), solved by quadrature on
    ``grid`` points.  A diffusion approximation: accurate for large ``n``."""
    y = np.linspace(0.0, 1.0, grid)[1:-1]
    rate = 2.0 * q_voter_drift(y, q, e) / q_voter_diffusion(y, q, e, n)
    h = y[1] - y[0]
    log_psi = -np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * h)])
    psi = np.exp(log_psi - log_psi.max())
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (psi[1:] + psi[:-1]) * h)])
    # the two end intervals, (0, y[0]) and (y[-1], 1), with the integrand taken constant
    total = cum[-1] + h * (psi[0] + psi[-1])
    return np.asarray(np.interp(np.asarray(x, np.float64), np.concatenate([[0.0], y, [1.0]]),
                                np.concatenate([[0.0], cum + h * psi[0], [total]]) / total), np.float64)


def q_voter_exit_probability_q4(x: Any, n: int) -> NDArray[np.float64]:
    """Castellano et al. 2009, Eq. 28, as printed: the exit probability for
    q = 4 at e = 3/14 on a fully connected network of ``n`` nodes,
    E(x) = I(x) / I(1) with
    I(x) = integral from 0 to x of exp[-(n/12)(2y - 1)^2] (24y^2 - 24y + 13)^(7n/72) dy."""
    from scipy.integrate import quad

    def integrand(y: float) -> float:
        # divided by its value at y = 1/2, which is 7^(7n/72), to stay in range
        return math.exp(-(n / 12.0) * (2.0 * y - 1.0) ** 2
                        + (7.0 * n / 72.0) * math.log((24.0 * y * y - 24.0 * y + 13.0) / 7.0))

    whole = quad(integrand, 0.0, 1.0, limit=400)[0]
    xs = np.atleast_1d(np.asarray(x, np.float64))
    out = np.array([quad(integrand, 0.0, float(v), limit=400)[0] / whole for v in xs])
    return np.asarray(out.reshape(np.shape(x)), np.float64)


def noisy_voter_mean_fraction(t: Any, x0: float, noise: float) -> NDArray[np.float64]:
    """Mean fraction of nodes holding opinion 1 at time ``t`` in the noisy
    voter model: the solution x(t) = 1/2 + (x0 - 1/2) exp(-2 noise t) of
    dx/dt = noise (1 - 2x) (Starnini et al. 2025, Eq. 19).  The source gives it
    as the infinite-population limit with all-to-all interaction; because the
    drift is linear it is also the exact mean for any finite population and on
    any network in which all nodes have the same degree (copying then leaves
    the mean unchanged, whatever the copy rate)."""
    t = np.asarray(t, np.float64)
    return np.asarray(0.5 + (x0 - 0.5) * np.exp(-2.0 * noise * t), np.float64)


def noisy_voter_stationary_density(x: Any, noise: float, n: int) -> NDArray[np.float64]:
    """Stationary density of the fraction x of agents holding opinion 1 in the
    all-to-all noisy voter model with copy rate 1,
    p(x) proportional to [2x(1 - x) + noise]^(noise n - 1)
    (Starnini et al. 2025, Eq. 18; a Fokker-Planck approximation), normalised
    on [0, 1].  Two peaks at the ends for noise * n < 1, one in the middle
    for noise * n > 1."""
    from scipy.integrate import quad

    def shape(v: float) -> float:
        return float((2.0 * v * (1.0 - v) + noise) ** (noise * n - 1.0))

    norm = quad(shape, 0.0, 1.0, limit=400)[0]
    x = np.asarray(x, np.float64)
    return np.asarray((2.0 * x * (1.0 - x) + noise) ** (noise * n - 1.0) / norm, np.float64)


def noisy_voter_stationary_counts(n: int, noise: float, copy_rate: float = 1.0) -> NDArray[np.float64]:
    """Exact stationary distribution of the number k of agents holding opinion 1
    under the all-to-all rates of Starnini et al. 2025, Sec. V.A.2.d
    (k -> k + 1 at rate (n - k)(copy_rate k / n + noise), k -> k - 1 at rate
    k (copy_rate (n - k) / n + noise)): a beta-binomial distribution with both
    shape parameters equal to noise * n / copy_rate.

    Own derivation from detailed balance of that birth-death chain; the source
    prints only the Fokker-Planck density (:func:`noisy_voter_stationary_density`).
    The distribution is flat at noise * n = copy_rate, which is the source's
    transition point noise * n = 1 exactly.  Returns the n + 1 probabilities."""
    from scipy.stats import betabinom

    alpha = noise * n / copy_rate
    return np.asarray(betabinom.pmf(np.arange(n + 1), n, alpha, alpha), np.float64)


def voter_mean_opinion(graph: StaticGraph, t: float, initial: Any, copy_rate: float = 1.0,
                       noise: float = 0.0, biased: Any = (), bias_rate: float = 0.0) -> NDArray[np.float64]:
    """Mean opinion S_i(t), on the scale -1 to +1, of every node of a voter
    model in continuous time in which each node copies a neighbour chosen
    uniformly at random at rate ``copy_rate``, changes opinion spontaneously at
    rate ``noise``, and the nodes in ``biased`` switch from -1 to +1 at rate
    ``bias_rate``.  ``initial`` is S_i(0).

    The means obey a closed linear system, exact on any finite network:
    dS_i/dt = copy_rate (mean of S over the neighbours of i - S_i) - 2 noise S_i
    + bias_rate (1 - S_i) [i biased].  On a hypercubic lattice in d dimensions
    with ``copy_rate`` = 2 d beta, noise = 0 and one biased node this is Eq. 3
    of Mobilia 2003.  Solved with the matrix exponential."""
    n = graph.n_nodes
    deg = np.diff(graph.indptr).astype(np.float64)
    inv = np.divide(1.0, deg, out=np.zeros(n), where=deg > 0)
    adj = sp.csr_array((np.ones(graph.indices.size), graph.indices, graph.indptr), shape=(n, n))
    z = np.zeros(n)
    z[np.asarray(biased, np.int64)] = 1.0
    linear = (sp.diags_array(copy_rate * inv) @ adj
              - sp.diags_array(copy_rate * (deg > 0) + 2.0 * noise + bias_rate * z))
    # one extra variable held at 1 carries the constant term bias_rate * z
    top = sp.hstack([linear, sp.csr_array((bias_rate * z).reshape(n, 1))])
    full: Any = sp.csc_array(sp.vstack([top, sp.csr_array((1, n + 1))]))
    start = np.concatenate([np.asarray(initial, np.float64) * np.ones(n), [1.0]])
    return np.asarray(spla.expm_multiply(full * float(t), start)[:n], np.float64)


def zealot_magnetization_1d(r: Any, t: Any, beta: float, gamma: float) -> NDArray[np.float64]:
    """Long-time mean opinion at distance ``r`` from a single zealot on an
    infinite chain that starts with zero mean opinion everywhere:
    S_r(t) = 1 - (r + 2 beta / gamma) / sqrt(pi beta t), for beta t >> 1 and r
    fixed (Mobilia 2003, Eq. 11; r = 0 gives Eq. 9).  ``beta`` is the rate at
    which a voter adopts the opinion of each neighbour that disagrees with it
    (a copy rate of 2 beta on the chain) and ``gamma`` the zealot's rate."""
    r = np.asarray(r, np.float64)
    t = np.asarray(t, np.float64)
    return np.asarray(1.0 - (r + 2.0 * beta / gamma) / np.sqrt(math.pi * beta * t), np.float64)


def cubic_lattice_green(r: tuple[int, int, int]) -> float:
    """G(r) = integral over the Brillouin zone of exp(-i q.r) / (3 - cos q1 -
    cos q2 - cos q3) d^3q / (2 pi)^3 for the simple cubic lattice, computed as
    the integral over u from 0 to infinity of exp(-3u) I_r1(u) I_r2(u) I_r3(u)
    (Mobilia 2003, Eqs. 5-6 at s = 0, where his I-hat_r(0, beta) = G(r) / (2 beta)).
    G(0) is the closed form g0 quoted there from Glasser and Boersma,
    (sqrt(3) - 1) Gamma(1/24)^2 Gamma(11/24)^2 / (96 pi^3) = 0.505462..."""
    from scipy.integrate import quad
    from scipy.special import ive

    a = tuple(abs(int(v)) for v in r)
    if a == (0, 0, 0):
        return (math.sqrt(3.0) - 1.0) / (96.0 * math.pi ** 3) * math.gamma(1 / 24) ** 2 * math.gamma(11 / 24) ** 2
    cut = 400.0
    body = quad(lambda u: float(ive(a[0], u) * ive(a[1], u) * ive(a[2], u)), 0.0, cut, limit=2000)[0]
    # beyond the cut: each factor is (2 pi u)^-1/2 [1 - (4 r_i^2 - 1)/(8u) + ...]
    s = sum(4.0 * v * v - 1.0 for v in a)
    return float(body + (2.0 * math.pi) ** -1.5 * (2.0 * cut ** -0.5 - s / 12.0 * cut ** -1.5))


def zealot_stationary_magnetization_3d(r: tuple[int, int, int], beta: float, gamma: float) -> float:
    """Stationary mean opinion at lattice vector ``r`` from a single zealot on
    an infinite simple cubic lattice: S_r = gamma G(r) / (2 beta + gamma g0)
    (Mobilia 2003, Eq. 7 in the limit s -> 0; Eq. 17 writes the same with
    Glasser and Boersma's rational triplets).  At r = 0: gamma g0 / (2 beta + gamma g0)."""
    return gamma * cubic_lattice_green(r) / (2.0 * beta + gamma * cubic_lattice_green((0, 0, 0)))


def zealot_stationary_magnetization_3d_continuum(distance: float, beta: float, gamma: float) -> float:
    """The continuum form of :func:`zealot_stationary_magnetization_3d`:
    S(r) = gamma / [2 pi (2 beta + gamma g0) r] (Mobilia 2003, Eq. 19)."""
    return gamma / (2.0 * math.pi * (2.0 * beta + gamma * cubic_lattice_green((0, 0, 0))) * distance)
# ------------------------------------------- competing epidemics (PM-012)
def competing_growth_ratio(t_red: float, t_blue: float, alpha: float, threshold: float) -> float:
    """Ratio of the early exponential growth rates of the red and the blue
    disease, beta = ln(T_r / phi_c) / (alpha ln(T_b / phi_c)), where phi_c is
    the epidemic threshold of the network (Karrer and Newman 2011, Eq. 9).

    Red grows faster when the ratio is above 1.  Holds for both diseases above
    the threshold on a large configuration-model network."""
    if min(t_red, t_blue) <= threshold:
        raise ValueError("both transmissibilities must be above the epidemic threshold")
    return math.log(t_red / threshold) / (alpha * math.log(t_blue / threshold))


def competing_coexistence_threshold_poisson(t_blue: float, c: float) -> float:
    """Largest transmissibility of a faster red disease that still lets blue
    spread afterwards, on a random graph with Poisson degrees of mean c:
    phi_x = T_b ln(c T_b) / (c T_b - 1) (Karrer and Newman 2011, Eq. 24)."""
    if c * t_blue <= 1:
        raise ValueError("blue must be above its epidemic threshold 1/c")
    return t_blue * math.log(c * t_blue) / (c * t_blue - 1.0)


def competing_alpha_max_poisson(t_blue: float, c: float) -> float:
    """Largest time step of the red disease for which both diseases can reach
    a finite share of a Poisson random graph of mean degree c:
    1 - [ln(c T_b - 1) - ln ln(c T_b)] / ln(c T_b) (Karrer and Newman 2011,
    Eq. 26).  It tends to 1/2 as T_b falls to 1/c."""
    x = c * t_blue
    if x <= 1:
        raise ValueError("blue must be above its epidemic threshold 1/c")
    return 1.0 - (math.log(x - 1.0) - math.log(math.log(x))) / math.log(x)


def competing_sizes_poisson(t_red: float, t_blue: float, alpha: float, c: float) -> tuple[float, float]:
    """Fractions of a very large Poisson random graph of mean degree c reached
    by the red and the blue disease, given that both take off (Karrer and
    Newman 2011, Eqs. 11-16 with F0(z) = F1(z) = exp(c (z - 1))).

    The disease with the larger growth rate (:func:`competing_growth_ratio`)
    spreads as if alone: u = 1 - T + T F1(u), size S = 1 - F0(u).  The other
    spreads on what is left: v = 1 - T' + T' G1(v), size (1 - S)(1 - G0(v)),
    with G(z) = F(u + (z - 1) F1(u)) / F(u).  The limit is approached slowly
    near equal growth rates; there the outcome of a finite run is undetermined."""
    red_first = competing_growth_ratio(t_red, t_blue, alpha, 1.0 / c) > 1.0
    first, second = (t_red, t_blue) if red_first else (t_blue, t_red)

    def f(z: float) -> float:
        return math.exp(c * (z - 1.0))

    u = _smallest_fixed_point(lambda x: 1.0 - first + first * f(x))
    size_first = 1.0 - f(u)

    def g(z: float) -> float:
        return f(u + (z - 1.0) * f(u)) / f(u)

    v = _smallest_fixed_point(lambda x: 1.0 - second + second * g(x))
    size_second = (1.0 - size_first) * (1.0 - g(v))
    return (size_first, size_second) if red_first else (size_second, size_first)


def competing_size_relation_poisson(p_red: Any, p_blue: Any, t_red: float, t_blue: float,
                                    c: float) -> NDArray[np.float64]:
    """Left side minus right side of F1(1 - T_r p_r - T_b p_b) = 1 - p_r - p_b
    for a Poisson random graph of mean degree c (Karrer and Newman 2011,
    Eq. 29): zero for the final fractions of every large run, whichever
    disease wins."""
    pr, pb = np.asarray(p_red, float), np.asarray(p_blue, float)
    return np.asarray(np.exp(-c * (t_red * pr + t_blue * pb)) - (1.0 - pr - pb), np.float64)


# ----------------------------------------- cooperative coinfection (PM-013)
def coinfection_final_size(alpha: float, cooperativity: float, epsilon: float,
                           recovery: float = 1.0) -> float:
    """R = 1 - S(infinity): the share of a well-mixed population that has had
    at least one of two cooperating diseases (Chen, Ghanbarnejad, Cai and
    Grassberger 2013, Eq. 4).

    Integrates dS/dt = -2 a S X, dP/dt = (a S - b P) X,
    dX/dt = (a S + b P) X - g X with b = cooperativity * a, from S = 1 - eps,
    P = X = eps / 2, until X has died out.  ``alpha`` is the infection rate
    of someone who has had neither disease, in units in which a carrier meets
    the whole population once per unit time; the source sets g = 1."""
    from scipy.integrate import solve_ivp

    a, b, g = float(alpha), float(alpha) * float(cooperativity), float(recovery)

    def rhs(_t: float, y: NDArray[np.float64]) -> list[float]:
        s, p, x = y
        return [-2.0 * a * s * x, (a * s - b * p) * x, (a * s + b * p) * x - g * x]

    def died(_t: float, y: NDArray[np.float64]) -> float:
        return float(y[2]) - 1e-13

    died.terminal = True  # type: ignore[attr-defined]
    died.direction = -1.0  # type: ignore[attr-defined]
    y = np.array([1.0 - epsilon, epsilon / 2.0, epsilon / 2.0])
    for _ in range(200):
        sol = solve_ivp(rhs, (0.0, 1e4), y, method="LSODA", rtol=1e-10, atol=1e-14, events=died)
        y = sol.y[:, -1]
        if sol.status == 1:
            break
    return float(1.0 - y[0])


# ------------------------------------------- excitable network (PM-122)
def excitable_response(sigma: float, r: float, mean_degree: float, n_states: int) -> float:
    """Stationary mean activity F of the Kinouchi-Copelli network in the
    paper's mean-field approximation: the largest solution of
    F = (1 - (n - 1) F) [1 - (1 - sigma F / K)^K (1 - lambda)], with
    lambda = 1 - exp(-r) (Kinouchi and Copelli 2006, Eq. 3).

    The approximation gives every element K neighbours and every link the
    probability sigma / K.  It is exact for sigma = 0."""
    n, k = int(n_states), float(mean_degree)
    lam = -math.expm1(-float(r))

    def gap(f: float) -> float:
        return float((1.0 - (n - 1) * f) * (1.0 - (1.0 - sigma * f / k) ** k * (1.0 - lam)) - f)

    from scipy.optimize import brentq

    top = 1.0 / n
    if gap(top) >= 0.0:
        return top
    low = 0.0 if lam > 0 else 1e-12
    if gap(low) <= 0.0:
        return 0.0
    return float(brentq(gap, low, top, xtol=1e-15, rtol=1e-14))


def excitable_stimulus(sigma: float, activity: float, mean_degree: float, n_states: int) -> float:
    """The stimulus rate r at which the mean-field response equals
    ``activity`` (Eq. 3 of Kinouchi and Copelli 2006 solved for r)."""
    n, k, f = int(n_states), float(mean_degree), float(activity)
    survive = (1.0 - f / (1.0 - (n - 1) * f)) / (1.0 - sigma * f / k) ** k  # = 1 - lambda
    if survive >= 1.0:
        return 0.0
    return math.inf if survive <= 0.0 else -math.log(survive)


def excitable_dynamic_range(sigma: float, mean_degree: float, n_states: int) -> float:
    """Dynamic range 10 log10(r_0.9 / r_0.1) in decibels, where r_x is the
    stimulus rate at which the response is F0 + x (Fmax - F0), F0 the
    response without stimulus and Fmax = 1/n the saturated one (Kinouchi and
    Copelli 2006, definition before Fig. 2), in the mean-field approximation
    of :func:`excitable_response`."""
    f0 = excitable_response(sigma, 0.0, mean_degree, n_states)
    fmax = 1.0 / int(n_states)
    r10 = excitable_stimulus(sigma, f0 + 0.1 * (fmax - f0), mean_degree, n_states)
    r90 = excitable_stimulus(sigma, f0 + 0.9 * (fmax - f0), mean_degree, n_states)
    return 10.0 * math.log10(r90 / r10)


def excitable_critical_constant(mean_degree: float, n_states: int) -> float:
    """C = (n - 1) + (K - 1) / (2K): near the critical point sigma = 1 the
    mean-field activity is (sigma - 1) / C without stimulus and sqrt(r / C)
    at sigma = 1 for a weak stimulus r (Kinouchi and Copelli 2006, p. 5)."""
    return (int(n_states) - 1) + (mean_degree - 1.0) / (2.0 * mean_degree)
# ------------------------------------------------- default contagion between banks
def gai_kapadia_most_debtors(buffer_ratio: float, equality_defaults: bool = False) -> int:
    """The largest number of debtors J at which the default of a single one still
    brings a bank down, for ``buffer_ratio`` = capital buffer / interbank assets:
    the largest J with 1 / J > ratio, or with 1 / J >= ratio when a loss equal
    to the buffer counts as a default.  0 if no bank can be brought down."""
    inverse = 1.0 / buffer_ratio
    if equality_defaults:
        return max(math.floor(inverse + 1e-12), 0)
    return max(math.ceil(inverse - 1e-12) - 1, 0)


def gai_kapadia_condition_poisson(z: float, buffer_ratio: float, equality_defaults: bool = False) -> float:
    """z * P[Poisson(z) <= J - 1] for a directed random graph whose in- and
    out-degrees are independent and Poisson with mean ``z``, all banks having
    the same ``buffer_ratio`` and J = :func:`gai_kapadia_most_debtors`.

    System-wide contagion is possible when the value exceeds 1.  This is Gai
    and Kapadia (2010), Eq. 18, sum_{j,k} j k v_j p_jk = z, evaluated for
    p_jk = p_j p_k Poisson and v_j = 1 for j <= J, 0 otherwise (the evaluation
    is ours; the paper prints the general condition only).
    """
    big_j = gai_kapadia_most_debtors(buffer_ratio, equality_defaults)
    if big_j < 1:
        return 0.0
    return float(z * poisson.cdf(big_j - 1, z))


def gai_kapadia_window_poisson(buffer_ratio: float, equality_defaults: bool = False,
                               z_max: float = 60.0) -> tuple[float, float] | None:
    """Lower and upper mean degree between which :func:`gai_kapadia_condition_poisson`
    exceeds 1, or ``None`` if it never does.  Exact only for infinitely large
    networks; the paper's simulations of 1,000 banks show a wider window."""
    big_j = gai_kapadia_most_debtors(buffer_ratio, equality_defaults)
    if big_j < 1:
        return None
    zs = np.linspace(1e-3, z_max, 600_001)
    inside = np.nonzero(zs * poisson.cdf(big_j - 1, zs) > 1.0)[0]
    if inside.size == 0:
        return None
    return float(zs[inside[0]]), float(zs[inside[-1]])


# ------------------------------------------------------------- fibre bundles
def _fiber_cdf(x: float, thresholds: str, scale: float, index: float) -> float:
    if thresholds == "uniform":
        return min(max(x / scale, 0.0), 1.0)
    if thresholds == "weibull":
        return float(-math.expm1(-((x / scale) ** index))) if x > 0 else 0.0
    raise ValueError(f"unknown threshold distribution {thresholds!r}")


def fiber_bundle_surviving_fraction(stress: float, thresholds: str = "uniform", scale: float = 1.0,
                                    index: float = 1.0, max_iter: int = 10_000_000) -> float:
    """Fraction of fibres left intact in an infinitely large bundle with equal
    load sharing under ``stress`` per fibre: the limit of U_{t+1} = 1 - P(stress / U_t),
    U_0 = 1 (Pradhan, Hansen, Chakrabarti 2010, Eq. 8), which is 0 above the
    critical stress.  For uniform thresholds on [0, scale] the closed form
    scale-free in x = stress / scale is U* = 1/2 + sqrt(1/4 - x) (their Eq. 14)."""
    if thresholds == "uniform":
        x = stress / scale
        return 0.5 + math.sqrt(0.25 - x) if x <= 0.25 else 0.0
    u = 1.0
    for _ in range(max_iter):
        nxt = 1.0 - _fiber_cdf(stress / u, thresholds, scale, index)
        if nxt <= 0.0:
            return 0.0
        if u - nxt < 1e-15:
            return nxt
        u = nxt
    return u


def fiber_bundle_critical_stress(thresholds: str = "uniform", scale: float = 1.0, index: float = 1.0) -> float:
    """Largest load per fibre an infinitely large bundle with equal load sharing
    can hold: the maximum of x (1 - P(x)) (Pradhan, Hansen, Chakrabarti 2010,
    Eqs. 3-4).  Uniform thresholds on [0, scale]: scale / 4 (the source's
    sigma_c = 1/4 for scale 1).  Weibull thresholds: solving their Eq. 4 gives
    x_c = scale * index^(-1/index) and the value scale * (index * e)^(-1/index)."""
    if thresholds == "uniform":
        return scale / 4.0
    if thresholds == "weibull":
        return float(scale * (index * math.e) ** (-1.0 / index))
    raise ValueError(f"unknown threshold distribution {thresholds!r}")


# ------------------------------------------------- walks on derived weights
def communicability(graph: StaticGraph, beta: float = 1.0) -> NDArray[np.float64]:
    """Communicability matrix G(beta) = exp(beta A) of an undirected graph,
    from the spectrum of A: G_pq = sum_j phi_j(p) phi_j(q) exp(beta lambda_j)
    (Estrada & Hatano 2008, Eqs. 2, 3 and 10).  Dense: O(N^3)."""
    if graph.directed:
        raise ValueError("the spectral form holds for undirected graphs only")
    vals, vecs = np.linalg.eigh(graph.to_scipy().toarray())
    return np.asarray((vecs * np.exp(beta * vals)) @ vecs.T)


def communicability_without_leading_mode(graph: StaticGraph, beta: float = 1.0) -> NDArray[np.float64]:
    """G(beta) with the term of the largest eigenvalue removed (Estrada &
    Hatano 2008, Eq. 12).  In the source a positive entry puts two nodes in the
    same community and a negative one in different communities."""
    if graph.directed:
        raise ValueError("the spectral form holds for undirected graphs only")
    vals, vecs = np.linalg.eigh(graph.to_scipy().toarray())
    return np.asarray((vecs[:, :-1] * np.exp(beta * vals[:-1])) @ vecs[:, :-1].T)


def maximal_entropy_walk_stationary(graph: StaticGraph) -> NDArray[np.float64]:
    """Stationary density of the maximal entropy random walk on a connected
    undirected unweighted graph: the squared entries of the normalised leading
    eigenvector of A (Burda et al. 2009, Eq. 9)."""
    from .engines.walk_weights import leading_eigenvector

    _, psi = leading_eigenvector(graph)
    return np.asarray(psi * psi)


def maximal_entropy_walk_entropy_rate(graph: StaticGraph) -> float:
    """Entropy produced per step by the maximal entropy random walk: ln lambda,
    with lambda the largest eigenvalue of A (Burda et al. 2009, text after
    Eq. 12 and Eq. 13).  No walk on the graph produces more."""
    from .engines.walk_weights import leading_eigenvector

    return math.log(leading_eigenvector(graph)[0])


def generic_walk_entropy_rate(graph: StaticGraph) -> float:
    """Entropy produced per step by the ordinary random walk on an undirected
    unweighted graph: sum_i k_i ln k_i / sum_i k_i (Burda et al. 2009, Eq. 12)."""
    if graph.directed or graph.weights is not None:
        raise ValueError("closed form holds for undirected unweighted graphs only")
    k = graph.out_degree.astype(np.float64)
    k = k[k > 0]
    return float((k * np.log(k)).sum() / k.sum())


def _distance_power(d: NDArray[np.float64], alpha: float) -> NDArray[np.float64]:
    """d_ij^-alpha off the diagonal and 0 on it (also for alpha = 0)."""
    out = np.zeros_like(d)
    off = ~np.eye(d.shape[0], dtype=bool)
    out[off] = np.power(d[off], -float(alpha))
    return out


def long_range_degree(graph: StaticGraph, alpha: float) -> NDArray[np.float64]:
    """D_i = sum over j != i of d_ij^-alpha, with d_ij the shortest-path
    distance (Riascos & Mateos 2012, Eq. 6).  The stationary density of the
    Levy random walk is D_i / sum_l D_l (their Eq. 5)."""
    from .engines.walk_weights import distances

    return np.asarray(_distance_power(distances(graph), alpha).sum(axis=1))


def levy_walk_stationary(graph: StaticGraph, alpha: float) -> NDArray[np.float64]:
    """Stationary density of the Levy random walk (Riascos & Mateos 2012, Eq. 5)."""
    deg = long_range_degree(graph, alpha)
    return np.asarray(deg / deg.sum())


def levy_walk_reach_times(graph: StaticGraph, alpha: float) -> NDArray[np.float64]:
    """tau_i of Riascos & Mateos 2012, Eq. 16: the mean number of steps a Levy
    walker needs to reach node i for the first time when it starts from a node
    drawn from the stationary density (a start at i itself counting as zero
    steps).  Computed from the spectrum of the transition matrix, which
    detailed balance makes similar to a symmetric matrix.  Dense: O(N^3)."""
    from .engines.walk_weights import distances

    s = _distance_power(distances(graph), alpha)
    deg = s.sum(axis=1)
    sym = s / np.sqrt(np.outer(deg, deg))
    vals, vecs = np.linalg.eigh(sym)
    lead = vecs[:, -1] ** 2
    rest = (vecs[:, :-1] ** 2 / (1.0 - vals[:-1])[None, :]).sum(axis=1)
    return np.asarray(rest / lead)


def levy_walk_uniform_global_time(n: int) -> float:
    """Average of tau_i over the nodes when alpha = 0, where every other node is
    equally likely at each step: (N - 1)^2 / N (Riascos & Mateos 2012, end of
    Sec. II)."""
    return (n - 1) ** 2 / n
# ---------------------------------------------------- local-field models
def rfim_mean_field_critical_disorder(coupling: float = 1.0) -> float:
    """Disorder below which the mean-field random-field Ising model has an
    infinite avalanche: rho(0) = 1/(2J) for Gaussian random fields of standard
    deviation R, that is R_c = sqrt(2/pi) J (Sethna et al. 1993, text below Eq. 3).
    ``coupling`` is J, the sum of the couplings of one spin to all others."""
    return math.sqrt(2.0 / math.pi) * coupling


def rfim_mean_field_magnetization(field: float, disorder: float, coupling: float = 1.0) -> float:
    """Magnetization M(H) of the mean-field random-field Ising model with
    Gaussian random fields of standard deviation ``disorder`` (Sethna et al.
    1993, Eq. 3): the solution of M = erf((J M + H) / (sqrt(2) R)).

    Valid for disorder above :func:`rfim_mean_field_critical_disorder`, where
    the solution is unique; below it the equation has several solutions near
    the jump and this function raises ``ValueError``.  Infinite system."""
    if disorder <= rfim_mean_field_critical_disorder(coupling):
        raise ValueError("below the critical disorder the mean-field magnetization is not single-valued")
    lo, hi = -1.0, 1.0
    for _ in range(200):  # M - erf(...) increases with M above the critical disorder
        mid = 0.5 * (lo + hi)
        if mid - math.erf((coupling * mid + field) / (math.sqrt(2.0) * disorder)) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def rfim_mean_field_avalanche_sizes(sizes: NDArray[np.int64], t: float) -> NDArray[np.float64]:
    """Probability that an avalanche of the mean-field random-field Ising model
    has each of the given ``sizes`` (Sethna et al. 1993, Eq. 4):
    D(s, t) = s^(s-2) / (s-1)! (t+1)^(s-1) exp(-s (t+1)),
    with t = 2 J rho(-J M - H) - 1 the distance from the infinite avalanche
    (t < 0; rho is the density of the random fields).  Infinite system."""
    s = np.asarray(sizes, np.float64)
    lam = t + 1.0
    from scipy.special import gammaln

    return np.asarray(np.exp((s - 2.0) * np.log(s) - gammaln(s) + (s - 1.0) * math.log(lam) - s * lam))


def hopfield_bit_error_probability(n_units: int, memories: int) -> float:
    """Probability that one given unit of one given stored state is unstable
    in a network of ``n_units`` units storing ``memories`` random states
    (Hopfield 1982, Eq. 10): the Gaussian tail beyond N/2 for a standard
    deviation sqrt((n - 1) N / 2).  An estimate: it treats the noise from the
    other stored states as Gaussian and takes the signal to be exactly N/2,
    ignoring its own spread from state to state.  For N = 100, n = 10 it gives
    the paper's 0.0091."""
    if memories < 2:
        return 0.0
    sigma = math.sqrt((memories - 1) * n_units / 2.0)
    return 0.5 * math.erfc((n_units / 2.0) / (sigma * math.sqrt(2.0)))
# ------------------------------------------------- particle transport (E9)
def tasep_ring_velocity(sites: int, particles: int) -> float:
    """Mean number of hops per particle per unit time in the steady state of
    the exclusion process on a ring of N sites with P particles:
    v = (N - P)/(N - 1) (Derrida 1998, Eq. 10).  Exact; it follows from all
    configurations being equally likely (his Eq. 8).  The current through a
    bond is v P/N."""
    return (sites - particles) / (sites - 1)


def tasep_ring_diffusion(sites: int, particles: int) -> float:
    """Diffusion constant of a tagged particle on a ring of N sites with P
    particles, D = lim (<Y^2> - <Y>^2)/t for the number Y of hops it has made:
    D = (2N-3)!/((2P-1)! (2N-2P-1)!) * [(P-1)! (N-P)!/(N-1)!]^2
    (Derrida 1998, Eq. 11).  Exact.  Needs 1 <= P <= N - 1."""
    n, p = sites, particles
    log_d = (math.lgamma(2 * n - 2) - math.lgamma(2 * p) - math.lgamma(2 * n - 2 * p)
             + 2.0 * (math.lgamma(p) + math.lgamma(n - p + 1) - math.lgamma(n)))
    return math.exp(log_d)


def tasep_open_normalisation(sites: int, alpha: float, beta: float) -> float:
    """<W|(D+E)^N|V>/<W|V> of the matrix form of the steady state with open
    boundaries (Derrida 1998, Eq. 30):
    sum_{p=1}^{N} p (2N-1-p)!/(N! (N-p)!) (b^(-p-1) - a^(-p-1))/(b^(-1) - a^(-1)),
    the last ratio written as sum_{k=0}^{p} b^(-k) a^(-(p-k)) so that a = b needs
    no special case.  The steady-state current is Z_{N-1}/Z_N: by his Eq. 14 it
    is alpha (1 - <tau_1>), and <W|E = <W|/alpha (Eq. 19) turns that into the
    ratio; Z_0 = 1."""
    if sites == 0:
        return 1.0
    a, b = 1.0 / alpha, 1.0 / beta
    total = 0.0
    for p in range(1, sites + 1):
        coefficient = p * math.comb(2 * sites - 1 - p, sites - 1) / sites
        total += coefficient * sum(b**k * a ** (p - k) for k in range(p + 1))
    return total


def tasep_open_profile(sites: int, alpha: float, beta: float) -> tuple[NDArray[np.float64], float]:
    """Steady-state occupation of every site of the exclusion process with open
    boundaries, and the current.  Exact for any N: Derrida (1998) Eq. 27,
    <tau_i> = <W|C^(i-1) D C^(N-i)|V>/<W|C^N|V> with C = D + E, evaluated from
    the algebra alone (Eqs. 18-20).  Every product is brought to the form
    E^p D^q, worth alpha^-p beta^-q (Eq. 29), using D^q E = D^q + ... + D + E,
    which is DE = D + E applied q times.  The current is alpha (1 - <tau_1>)
    (Eq. 14).  Work grows as N^3; the numbers grow as (4/(alpha beta))^N and
    overflow for very long chains with small rates."""
    n = sites
    size = n + 2
    a = (1.0 / alpha) ** np.arange(size)
    b = (1.0 / beta) ** np.arange(size)

    def times_c(c: NDArray[np.float64]) -> NDArray[np.float64]:
        """Coefficients of (sum c[p, q] E^p D^q)(D + E)."""
        out = np.zeros_like(c)
        out[:, 1:] += c[:, :-1]                                  # ... D
        out[:, 1:] += np.cumsum(c[:, ::-1], axis=1)[:, ::-1][:, 1:]   # ... E: D^k, 1 <= k <= q
        out[1:, 0] += c.sum(axis=1)[:-1]                         # ... E: E^(p+1)
        return out

    # left[k]: C^k in normal order; right[m][p, q] = <W|E^p D^q C^m|V>
    left = [np.zeros((size, size))]
    left[0][0, 0] = 1.0
    for _ in range(n - 1):
        left.append(times_c(left[-1]))
    right = [np.outer(a, b)]
    for _ in range(n):
        v = right[-1]
        nxt = np.zeros_like(v)
        nxt[:, :-1] += v[:, 1:]                                  # D first
        nxt[:, 1:] += np.cumsum(v[:, 1:], axis=1)                # E first: sum_{k=1}^{q} v[p, k]
        nxt[:-1, :] += v[1:, :1]                                 # E first: v[p + 1, 0]
        right.append(nxt)
    z = float(right[n][0, 0])
    profile = np.empty(n)
    for i in range(1, n + 1):
        profile[i - 1] = float(np.sum(left[i - 1][:, :-1] * right[n - i][:, 1:])) / z
    if not np.isfinite(z) or not np.all(np.isfinite(profile)):
        raise OverflowError("the matrix-product weights overflow for this chain length and these rates")
    return profile, alpha * (1.0 - float(profile[0]))


def tasep_open_bulk_density(alpha: float, beta: float) -> tuple[float, str]:
    """Density far from both ends of an infinitely long open chain, and the
    phase (Derrida 1998, Eqs. 31-33): 1/2 for alpha, beta > 1/2 (maximal
    current); alpha for alpha < 1/2 and alpha < beta (low density); 1 - beta
    for beta < 1/2 and beta < alpha (high density).  On the line alpha = beta
    < 1/2 the two last phases coexist and the density is not a single number
    (returned as nan)."""
    if alpha >= 0.5 and beta >= 0.5:
        return 0.5, "maximal current"
    if alpha < beta:
        return alpha, "low density"
    if beta < alpha:
        return 1.0 - beta, "high density"
    return float("nan"), "coexistence"


def zrp_single_site_weight(b: float, n_max: int, s: float = 1.0) -> NDArray[np.float64]:
    """Single-site weights f(0..n_max) of the zero-range process with hop rate
    u(n) = 1 + b/n at a node of random-walk weight ``s``:
    f(n) = prod_{i=1}^{n} s/u(i) = s^n n!/(b+1)_n (Evans & Hanney 2005, Eqs. 4,
    15 and 56 with beta = 1)."""
    i = np.arange(1, n_max + 1, dtype=np.float64)
    return np.concatenate([[1.0], np.cumprod(s * i / (i + b))])


def _poly_power(f: NDArray[np.float64], power: int, n: int) -> tuple[NDArray[np.float64], float]:
    """Coefficients 0..n of f(x)^power, as (array scaled to largest entry 1, log of the scale)."""
    result, log_scale = np.zeros(n + 1), 0.0
    result[0] = 1.0
    base, base_log = f[: n + 1].copy(), 0.0
    while power:
        if power & 1:
            result = np.convolve(result, base)[: n + 1]
            log_scale += base_log
            top = result.max()
            result, log_scale = result / top, log_scale + math.log(top)
        power >>= 1
        if power:
            base = np.convolve(base, base)[: n + 1]
            top = base.max()
            base, base_log = base / top, 2.0 * base_log + math.log(top)
    return result, log_scale


def _zrp_partition(b: float, n_particles: int, weights: NDArray[np.float64],
                   without: int | None = None) -> tuple[NDArray[np.float64], float]:
    """Canonical partition sums Z(0..N) of the nodes with the given random-walk
    weights (one of them left out if ``without`` is given), scaled; the nodes
    are grouped by weight and each group's generating function is raised to
    the size of the group (the recursion of Evans & Hanney, Eq. 12, done by
    repeated squaring)."""
    values, counts = np.unique(np.asarray(weights, np.float64), return_counts=True)
    counts = counts.copy()
    if without is not None:
        counts[np.searchsorted(values, weights[without])] -= 1
    total, log_scale = np.zeros(n_particles + 1), 0.0
    total[0] = 1.0
    for s, count in zip(values, counts, strict=True):
        if count == 0:
            continue
        part, part_log = _poly_power(zrp_single_site_weight(b, n_particles, float(s)), int(count),
                                     n_particles)
        total = np.convolve(total, part)[: n_particles + 1]
        top = total.max()
        total, log_scale = total / top, log_scale + part_log + math.log(top)
    return total, log_scale


def _zrp_weights(n_nodes: int, weights: Any) -> NDArray[np.float64]:
    w = np.ones(n_nodes) if weights is None else np.asarray(weights, np.float64)
    return np.asarray(w / w.max(), np.float64)  # a common factor cancels at fixed particle number


def zrp_occupation_distribution(b: float, n_nodes: int, n_particles: int, weights: Any = None,
                                node: int = 0) -> NDArray[np.float64]:
    """Steady-state probability that a node of the zero-range process holds
    n = 0..N particles, for N particles on L nodes with u(n) = 1 + b/n:
    p(n) = f(n) Z_{L-1, N-n}/Z_{L, N} (Evans & Hanney 2005, Eq. 10), exact.
    ``weights`` are the random-walk weights s_l of the nodes (their Eqs. 15-16;
    see :func:`unde.engines.e9_transport.hop_weights`); omitted, all nodes are
    alike, as on a ring or any regular network."""
    w = _zrp_weights(n_nodes, weights)
    rest, _ = _zrp_partition(b, n_particles, w, without=node)
    f = zrp_single_site_weight(b, n_particles, float(w[node]))
    p = f * rest[::-1]
    return np.asarray(p / p.sum(), np.float64)


def zrp_mean_hop_rate(b: float, n_nodes: int, n_particles: int, weights: Any = None) -> NDArray[np.float64]:
    """Steady-state mean hop rate <u(n_l)> of every node of the zero-range
    process: s_l Z_{L, N-1}/Z_{L, N} (Evans & Hanney 2005, Eq. 11, with the
    node weight s_l of Eq. 15), exact.  For equal weights this is one number,
    which on a directed ring is also the particle current."""
    w = _zrp_weights(n_nodes, weights)
    z, _ = _zrp_partition(b, n_particles, w)
    return np.asarray(w * z[n_particles - 1] / z[n_particles], np.float64)


def zrp_critical_density(b: float) -> float:
    """Critical density of the zero-range process with u(n) = 1 + b/n on
    equivalent nodes, in the limit of many nodes: rho_c = 1/(b - 2) for b > 2
    (Evans & Hanney 2005, Eq. 59); above it the excess particles gather on one
    node.  Infinite for b <= 2 (no condensation)."""
    return 1.0 / (b - 2.0) if b > 2.0 else math.inf


def erlang_b(offered: float, circuits: int) -> float:
    """Erlang's formula E(nu, C) = (nu^C/C!) / sum_{n=0}^{C} nu^n/n!: the share
    of calls lost at one link of C circuits offered Poisson traffic nu (Kelly
    1991, Eq. 1.1).  Computed by the recursion E(nu, c) = nu E(nu, c-1) /
    (c + nu E(nu, c-1)), E(nu, 0) = 1, which is the same number."""
    e = 1.0
    for c in range(1, int(circuits) + 1):
        e = offered * e / (c + offered * e)
    return e


def _loss_partition(capacity: NDArray[np.int64], routes: list[list[int]], nu: NDArray[np.float64]) -> float:
    """G(C) of Kelly (1991), Eq. 1.4, by enumeration of the feasible states."""
    free = [int(c) for c in capacity]
    if min(free, default=0) < 0:
        return 0.0

    def rest(r: int) -> float:
        if r == len(routes):
            return 1.0
        total, weight, k = 0.0, 1.0, 0
        while True:
            total += weight * rest(r + 1)
            if nu[r] <= 0 or any(free[j] == 0 for j in routes[r]):
                break
            for j in routes[r]:
                free[j] -= 1
            k += 1
            weight *= nu[r] / k
        for j in routes[r]:
            free[j] += k
        return total

    return rest(0)


def loss_network_exact(capacity: Any, routes: list[list[int]], arrival_rates: Any) -> NDArray[np.float64]:
    """Exact stationary loss probability of every route of a loss network with
    fixed routing: L_r = 1 - G(C - A e_r)/G(C), with G the sum over feasible
    states of prod_r nu_r^(n_r)/n_r! (Kelly 1991, Eqs. 1.2-1.5).  ``routes``
    lists the links of each route (each link at most once).  By enumeration,
    so for small networks only."""
    cap = np.asarray(capacity, np.int64)
    nu = np.asarray(arrival_rates, np.float64)
    g = _loss_partition(cap, routes, nu)
    out = np.empty(len(routes))
    for r, links in enumerate(routes):
        less = cap.copy()
        less[links] -= 1
        out[r] = 1.0 - _loss_partition(less, routes, nu) / g
    return out


def erlang_fixed_point(capacity: Any, routes: list[list[int]], arrival_rates: Any,
                       tol: float = 1e-13, max_iter: int = 100_000) -> tuple[NDArray[np.float64],
                                                                           NDArray[np.float64]]:
    """The Erlang fixed point of a loss network (Kelly 1991, Eqs. 1.9-1.11):
    link blocking probabilities E_j = E(rho_j, C_j) with the reduced load
    rho_j = sum_{r through j} nu_r prod_{i in r, i != j} (1 - E_i), and the
    approximate loss probability 1 - prod_{j in r} (1 - E_j) of every route.
    An approximation that treats links as blocking independently; exact for a
    single link.  Found by damped repeated substitution.  Returns (E, L)."""
    cap = np.asarray(capacity, np.int64)
    nu = np.asarray(arrival_rates, np.float64)
    e = np.zeros(cap.size)
    for _ in range(max_iter):
        load = np.zeros(cap.size)
        for r, links in enumerate(routes):
            for j in links:
                load[j] += nu[r] * math.prod(1.0 - e[i] for i in links if i != j)
        new = np.array([erlang_b(float(load[j]), int(cap[j])) for j in range(cap.size)])
        step = float(np.max(np.abs(new - e)))
        e = 0.5 * (e + new)
        if step < tol:
            break
    loss = np.array([1.0 - math.prod(1.0 - e[j] for j in links) for links in routes])
    return e, loss
# ------------------------------------------------------- minority game (PM-116)
def minority_game_random_variance(n: int) -> float:
    """Variance of the attendance at one side when each of ``n`` players picks
    a side by a fair coin: n/4 (binomial; own remark, exact).  It is the exact
    variance of the first round over independent runs, in which every player
    uses a random strategy on a random signal, and the yardstick against which
    later fluctuations are large or small."""
    return n / 4.0


def minority_game_success_bound(n: int) -> float:
    """Largest possible average success rate of ``n`` (odd) players:
    (n - 1)/(2n), reached when the minority has (n - 1)/2 members every round
    (Challet, Zhang 1997: 'the whole population gets (N-1)/2 points'; 'the
    average gain is always below 1/2')."""
    return (n - 1) / (2.0 * n)


# ---------------------------------------------------------------- CODA (PM-173)
def coda_log_odds_step(alpha: float) -> float:
    """ν = ln(α/(1 - α)): the change of an agent's log-odds per observed choice
    (Martins 2008, Eq. 3 and the line before it)."""
    return math.log(alpha / (1.0 - alpha))


def coda_probability_at(steps: float, alpha: float) -> float:
    """Probability an agent gives to the option it rejects when its log-odds
    are ``steps`` observations away from the middle: 1/(1 + exp(steps ν))
    (Martins 2008, Sec. 3: 800 steps at α = 0.7 give 4.2e-295)."""
    return float(1.0 / (1.0 + math.exp(steps * coda_log_odds_step(alpha))))


def coda_wall_drift(alpha: float, agreeing: int = 3, degree: int = 4) -> tuple[float, float]:
    """Mean and standard deviation of the change of an agent's log-odds, in the
    direction of its own choice, per update under voter interactions when
    ``agreeing`` of its ``degree`` neighbours make its choice.  With a = 2
    agreeing/degree - 1 they are a ν and ν sqrt(1 - a²); on a straight wall of
    the square lattice (3 of 4) ν/2 and (√3/2) ν (Martins 2008, Sec. 3)."""
    nu = coda_log_odds_step(alpha)
    a = 2.0 * agreeing / degree - 1.0
    return a * nu, abs(nu) * math.sqrt(1.0 - a * a)


# ---------------------------------------------------- kinetic exchange (PM-176)
def kinetic_exchange_critical_p(q: float = 0.0) -> float:
    """Fraction of negative interactions above which no majority opinion is
    left, for factors -1, 0, +1 with probabilities p, q, 1 - p - q and
    infinitely many agents: p_c = (1 - q)/4 (Biswas, Chatterjee, Sen 2012,
    Eq. 13; 1/4 without absent interactions, Sec. 3)."""
    return (1.0 - q) / 4.0


def kinetic_exchange_order_parameter(p: float) -> float:
    """Steady-state order parameter |f_1 - f_-1| for factors ±1 and infinitely
    many agents: sqrt(1 - 4p)/(1 - p) below p_c = 1/4 and 0 above.  This is
    Eq. (7) of Biswas, Chatterjee, Sen 2012 with its terms combined (the
    reduction is ours and is checked against Eq. 7 as printed in the tests)."""
    return math.sqrt(1.0 - 4.0 * p) / (1.0 - p) if p < 0.25 else 0.0


def kinetic_exchange_neutral_share(p: float, q: float = 0.0) -> float:
    """Steady-state share of agents with opinion 0 for factors -1, 0, +1 and
    infinitely many agents: p/(1 - p - q) in the ordered phase (Biswas,
    Chatterjee, Sen 2012, Eqs. 4 and 11) and 1/3 in the disordered phase
    (after Eqs. 5 and 12).  The share at ±1 is one minus this."""
    return p / (1.0 - p - q) if p < kinetic_exchange_critical_p(q) else 1.0 / 3.0


def kinetic_exchange_binder_cumulant(second_moment: float, fourth_moment: float) -> float:
    """U = 1 - <O⁴>/(3 <O²>²) (Biswas, Chatterjee, Sen 2012, Sec. 3, item ii)."""
    return 1.0 - fourth_moment / (3.0 * second_moment * second_moment)
# ------------------------------------------- neural differential equations
def _sign_changes(f: Any, grid: NDArray[np.float64]) -> list[float]:
    """Zeros of ``f`` located by its changes of sign on ``grid`` and refined by
    bisection.  Two zeros closer together than one grid step are missed."""
    from scipy.optimize import brentq

    values = np.array([f(float(x)) for x in grid])
    roots = [float(grid[k]) for k in np.flatnonzero(values == 0.0)]
    for k in np.flatnonzero(values[:-1] * values[1:] < 0):
        roots.append(float(brentq(f, grid[k], grid[k + 1], xtol=1e-14, rtol=1e-14)))
    return sorted(roots)


def wilson_cowan_steady_states(
    c1: float, c2: float, c3: float, c4: float, a_e: float, theta_e: float, a_i: float, theta_i: float,
    P: float = 0.0, Q: float = 0.0, r_e: float = 1.0, r_i: float = 1.0, tau_e: float = 1.0,
    tau_i: float = 1.0,
) -> list[dict[str, Any]]:
    """Steady states of Wilson and Cowan (1972), Eqs. 11-12 with the response
    function of Eq. 15: the intersections of the isoclines of Eqs. 13-14, each
    with whether it is stable (both eigenvalues of the linearised equations have
    negative real part).  Sorted by E.

    The inhibitory isocline is followed by the input x the inhibitory cells
    receive: I = k_i S_i(x) / (1 + r_i S_i(x)) and E = (x + c4 I - Q) / c3, which
    needs c3 > 0.  Zeros of dE/dt along it are found on a grid of 40 001 values
    of x; two steady states closer than one grid step would be missed.
    """
    from .engines.e4_neural import wilson_cowan_response as resp

    if c3 <= 0:
        raise ValueError("the steady states are found along the inhibitory isocline, which needs c3 > 0")
    k_e = 1.0 - 1.0 / (1.0 + math.exp(a_e * theta_e))
    k_i = 1.0 - 1.0 / (1.0 + math.exp(a_i * theta_i))

    def point(x: float) -> tuple[float, float]:
        s = float(resp(x, a_i, theta_i))
        i = k_i * s / (1.0 + r_i * s)
        return (x + c4 * i - Q) / c3, i

    def de(x: float) -> float:
        e, i = point(x)
        return -e + (k_e - r_e * e) * float(resp(c1 * e - c2 * i + P, a_e, theta_e))

    reach = c3 + c4 + abs(Q) + 1.0  # E and I lie between -1 and 1
    out = []
    for x in _sign_changes(de, np.linspace(-reach, reach, 40001)):
        e, i = point(x)
        xe = c1 * e - c2 * i + P
        se, si = float(resp(xe, a_e, theta_e)), float(resp(x, a_i, theta_i))
        # slopes of the two response functions at their present inputs
        le, li = 1.0 / (1.0 + math.exp(-a_e * (xe - theta_e))), 1.0 / (1.0 + math.exp(-a_i * (x - theta_i)))
        dse, dsi = a_e * le * (1.0 - le), a_i * li * (1.0 - li)
        jac = np.array([
            [(-1.0 - r_e * se + (k_e - r_e * e) * dse * c1) / tau_e, -(k_e - r_e * e) * dse * c2 / tau_e],
            [(k_i - r_i * i) * dsi * c3 / tau_i, (-1.0 - r_i * si - (k_i - r_i * i) * dsi * c4) / tau_i]])
        out.append({"E": e, "I": i, "stable": bool(np.linalg.eigvals(jac).real.max() < 0)})
    return sorted(out, key=lambda s: s["E"])


def wilson_cowan_conditions(c1: float, c2: float, c3: float, c4: float, a_e: float,
                            a_i: float) -> dict[str, bool]:
    """The conditions of Wilson and Cowan (1972) on the connection strengths, for
    r_e = r_i = 1 and the response function of Eq. 15:

    * ``eq17``  c1 > 9/a_e: for some inputs there are at least three steady
      states (Theorem 1), hence simple hysteresis;
    * ``eq18``  a_e c2 / (a_e c1 - 9) > (a_i c4 + 9) / (a_i c3), with
      a_e c1 > 9: five steady states exist for some inputs (Theorem 2; the same
      as requirement 21);
    * ``eq20``  c1 a_e > c4 a_i + 18: sufficient, not necessary, for a single
      steady state near the thresholds to be unstable;
    * ``eq22``  (a_e c1 - 9) / (a_e c2) < 1: one steady state rather than five.

    Theorem 3: with eq18, multiple hysteresis occurs for some inputs if eq20
    fails, and a limit cycle for some inputs if eq20 and eq22 hold.
    """
    strong = a_e * c1 > 9.0
    return {
        "eq17": c1 > 9.0 / a_e,
        "eq18": strong and a_e * c2 / (a_e * c1 - 9.0) > (a_i * c4 + 9.0) / (a_i * c3),
        "eq20": c1 * a_e > c4 * a_i + 18.0,
        "eq22": (a_e * c1 - 9.0) / (a_e * c2) < 1.0,
    }


def morris_lecar_voltage_bounds(current: float, g_L: float, g_Ca: float, g_K: float, V_L: float,
                                V_Ca: float, V_K: float) -> tuple[float, float]:
    """(V_min, V_max) of Morris and Lecar (1981), Eq. 10: the potential stays
    between (g_L V_L + g_K V_K + I) / (g_L + g_K) and
    (g_L V_L + g_Ca V_Ca + I) / (g_L + g_Ca), once it is between them."""
    return ((g_L * V_L + g_K * V_K + current) / (g_L + g_K),
            (g_L * V_L + g_Ca * V_Ca + current) / (g_L + g_Ca))


def morris_lecar_singular_points(
    current: float, g_L: float, g_Ca: float, g_K: float, V_L: float, V_Ca: float, V_K: float,
    lambda_N: float, V1: float, V2: float, V3: float, V4: float, C: float,
) -> list[dict[str, Any]]:
    """Singular points of the V, N-reduced system of Morris and Lecar (1981),
    Eq. 9: the potentials V_s at which the steady current
    I - g_L (V - V_L) - g_Ca M_inf(V) (V - V_Ca) - g_K N_inf(V) (V - V_K) is zero
    (Eq. 11), with N_s = N_inf(V_s) and the two eigenvalues p of the linearised
    equations (Eq. 13).  Both real parts negative: stable; a positive real part
    at the only singular point: a limit cycle (their Eqs. 14-16).  Sorted by V.

    The potentials are looked for between -500 and 500 mV on a grid of 0.02 mV.
    The same points are the resting states of the full system (Eq. 1), whose
    stability also depends on lambda_M and is not given here.
    """
    def m_inf(v: float) -> float:
        return 0.5 * (1.0 + math.tanh((v - V1) / V2))

    def n_inf(v: float) -> float:
        return 0.5 * (1.0 + math.tanh((v - V3) / V4))

    def steady_current(v: float) -> float:
        return (current - g_L * (v - V_L) - g_Ca * m_inf(v) * (v - V_Ca)
                - g_K * n_inf(v) * (v - V_K))

    out = []
    for v in _sign_changes(steady_current, np.linspace(-500.0, 500.0, 50001)):
        n = n_inf(v)
        dm = 0.5 / (V2 * math.cosh((v - V1) / V2) ** 2)
        dn = 0.5 / (V4 * math.cosh((v - V3) / V4) ** 2)
        rate = lambda_N * math.cosh((v - V3) / (2.0 * V4))
        jac = np.array([
            [(-g_L - g_Ca * m_inf(v) - g_Ca * dm * (v - V_Ca) - g_K * n) / C, -g_K * (v - V_K) / C],
            [rate * dn, -rate]])
        out.append({"V": v, "N": n, "eigenvalues": np.linalg.eigvals(jac)})
    return out


def hodgkin_huxley_steady_gates(v: float = 0.0) -> dict[str, float]:
    """Steady values of m, h and n at the potential v (mV from rest,
    depolarisation negative): alpha / (alpha + beta) with the rate constants of
    Hodgkin and Huxley (1952), Eqs. 12, 13, 20, 21, 23, 24 (their Eqs. 9, 22, 25).
    They do not depend on temperature."""
    from .engines.e4_neural import hodgkin_huxley_rates

    an, bn, am, bm, ah, bh = (float(x) for x in hodgkin_huxley_rates(v))
    return {"m": am / (am + bm), "h": ah / (ah + bh), "n": an / (an + bn)}


def hodgkin_huxley_leak_potential(g_Na: float = 120.0, g_K: float = 36.0, g_l: float = 0.3,
                                  V_Na: float = -115.0, V_K: float = 12.0) -> float:
    """The leak potential V_l at which the total ionic current of Hodgkin and
    Huxley (1952), Eq. 26, is zero at the resting potential V = 0 with m, h, n at
    their resting values: the rule by which Table 3 fixes V_l (its footnote).
    With the constants of Table 3 this gives -10.599 mV; the table prints -10.613."""
    g = hodgkin_huxley_steady_gates(0.0)
    return float((g_K * g["n"] ** 4 * V_K + g_Na * g["m"] ** 3 * g["h"] * V_Na) / -g_l)


# ------------------------------------------------- Gompertz's law of mortality
def gompertz_living(age: Any, log_d: float = 3.9265, loglog_g: float = -0.88444,
                    log_q: float = 0.011213) -> NDArray[np.float64]:
    """Number living at an age, L_x = d g^(q^x), in the form Gompertz computes it:
    log10 L_x = λ(d) - 10^(λ²(g) + x λ(q)) (Gompertz 1825, Arts. 5 and 12).
    The defaults are his constants for the Northampton table."""
    from .engines.e4_growth import gompertz_living as living

    return living(age, log_d, loglog_g, log_q)


def gompertz_mortality(age: Any, loglog_g: float = -0.88444, log_q: float = 0.011213) -> NDArray[np.float64]:
    """Deaths per person per unit of age, a q^x with a = (-ln g)(ln q): the
    'intensity of mortality' of Gompertz (1825), Art. 5, for L_x = d g^(q^x)."""
    ln10 = math.log(10.0)
    x = np.asarray(age, np.float64)
    return np.asarray(10.0 ** loglog_g * ln10 * log_q * ln10 * 10.0 ** (x * log_q))


def gompertz_log_differences(age: float, interval: float, count: int, loglog_g: float = -0.88444,
                             log_q: float = 0.011213) -> NDArray[np.float64]:
    """log10 L_a - log10 L_(a+r), log10 L_(a+r) - log10 L_(a+2r), ...: ``count``
    successive differences at the interval r.  They form the geometric
    progression m, m p, m p², ... with p = q^r and m = 10^(λ²(g) + a λ(q)) (p - 1)
    (Gompertz 1825, Art. 6)."""
    first = 10.0 ** (loglog_g + age * log_q) * (10.0 ** (interval * log_q) - 1.0)
    return np.asarray(first * 10.0 ** (interval * log_q * np.arange(count)))


# ------------------------------------------- Bouchaud-Mezard wealth model
def wealth_tail_exponent(J: float, sigma: float) -> float:
    """Pareto exponent of the stationary wealth shares when every pair of
    agents exchanges at rate J/N: μ = 1 + J/σ² (Bouchaud and Mézard 2000, Eq. 7)."""
    if sigma <= 0:
        raise ValueError("the tail exponent needs sigma > 0")
    return 1.0 + J / (sigma * sigma)


def wealth_share_density(w: Any, mu: float) -> NDArray[np.float64]:
    """Stationary density of the normalised wealth w = W / (average W) when all
    pairs exchange: P(w) = Z exp(-(μ - 1)/w) / w^(1 + μ), Z = (μ - 1)^μ / Γ(μ)
    (Bouchaud and Mézard 2000, Eq. 7): an inverse-gamma law with mean 1."""
    x = np.asarray(w, np.float64)
    log_z = mu * math.log(mu - 1.0) - math.lgamma(mu)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.exp(log_z - (mu - 1.0) / x - (1.0 + mu) * np.log(x))
    return np.asarray(np.where(x > 0, out, 0.0))


def wealth_growth_rate(m: float, sigma: float) -> float:
    """Growth rate of the average wealth, m + σ²: W(t) = W(0) exp((m + σ²) t)
    (Bouchaud and Mézard 2000, Eq. 4).  The σ² comes from reading the equation
    in the Stratonovich sense."""
    return m + sigma * sigma


def wealth_relaxation_time(J: float, sigma: float) -> float:
    """Time over which the wealth shares forget their past when all pairs
    exchange: 1/((μ - 1) σ²) for μ > 2 and 4/(μ² σ²) for μ < 2, the decay
    times of the correlations in Eqs. (14) and (15) of Bouchaud and Mézard (2000)."""
    mu = wealth_tail_exponent(J, sigma)
    s2 = sigma * sigma
    return 1.0 / ((mu - 1.0) * s2) if mu > 2.0 else 4.0 / (mu * mu * s2)
# ------------------------------------------- structural models of batch 8
def limited_path_threshold(branching: float, stretch: float) -> float:
    """Share of links that must be kept for limited path percolation to reach a
    finite fraction of a random network: (κ_o - 1)^((1 - a) / a), with
    ``branching`` = κ_o - 1 = <k²>/<k> - 1 of the intact network (the mean degree
    for Erdős–Rényi graphs) and ``stretch`` = a (López et al. 2007, Eqs. 2 and 5).
    Tree approximation, very large networks with distances of order log N."""
    if branching <= 1.0 or stretch < 1.0:
        raise ValueError("needs a branching factor above 1 and a length factor of at least 1")
    return float(branching ** ((1.0 - stretch) / stretch))


def limited_path_exponent(branching: float, occupation: float, stretch: float) -> float:
    """Exponent δ of S_a ~ N^δ, the number of nodes reached within the length
    limit: δ = a (1 - |log p| / log(κ_o - 1)), at most 1 (López et al. 2007,
    Eqs. 1 and 4, random removal of links).  Same assumptions as
    :func:`limited_path_threshold`; meaningful above the ordinary percolation
    threshold p = 1 / (κ_o - 1)."""
    if branching <= 1.0 or stretch < 1.0 or not 0.0 < occupation <= 1.0:
        raise ValueError("needs a branching factor above 1, a length factor of at least 1 and 0 < p <= 1")
    return float(min(1.0, stretch * (1.0 - abs(math.log(occupation)) / math.log(branching))))


def herding_moments(coordination: float, orders: float) -> dict[str, float]:
    """Moments of the one-period excess demand D in the Cont–Bouchaud model for
    c < 1, in the limit of many agents N with the order flow N_order = 2aN fixed.

    ``clusters_per_agent`` = 1 - c/2 (Appendix 3).  The cluster a random agent
    belongs to has a size s with generating function Φ(z) = exp(z + c (Φ(z) - 1))
    (Appendix 2), which gives E[s] = 1/(1 - c) and E[s³] = (1 + 2c)/(1 - c)^5.
    With them Eq. (13) becomes ``variance`` = N_order / (1 - c) and Eq. (15),
    with A(c) = 1/(1 - c/2) as Appendix 2 defines it, ``excess_kurtosis`` =
    (2c + 1) / (N_order (1 - c)³).  For finite N the largest clusters are
    missing and the kurtosis is smaller, markedly so for c close to 1."""
    if not 0.0 <= coordination < 1.0 or orders <= 0.0:
        raise ValueError("needs 0 <= c < 1 and a positive order flow")
    c = coordination
    return {"clusters_per_agent": 1.0 - c / 2.0, "mean_cluster_of_an_agent": 1.0 / (1.0 - c),
            "variance": orders / (1.0 - c),
            "excess_kurtosis": (2.0 * c + 1.0) / (orders * (1.0 - c) ** 3)}


def food_web_robustness_fit(connectance: float, order: str = "most-connected") -> float:
    """Robustness read off the logarithmic fits that Dunne, Williams and Martinez
    (2002, Fig. 2 caption) made to their 16 food webs: y = 0.162 ln C + 0.651
    (most connected species removed first), 0.148 ln C + 0.691 (the same with
    basal species protected), 0.067 ln C + 0.571 (random removal), C = links /
    species².  A description of those 16 webs (C from 0.026 to 0.315), not a law;
    the paper gives no fit for the removal of the least connected species."""
    fits = {"most-connected": (0.162, 0.651), "most-connected-basal-protected": (0.148, 0.691),
            "random": (0.067, 0.571)}
    if order not in fits:
        raise ValueError(f"the paper gives fits for {sorted(fits)} only")
    if connectance <= 0.0:
        raise ValueError("connectance must be positive")
    slope, const = fits[order]
    return slope * math.log(connectance) + const
# ------------------------------------------- cross-holdings and fire sales
def cross_holdings_dependency(graph: StaticGraph, holdings: str = "edge-weights",
                              integration: float = 0.5) -> NDArray[np.float64]:
    """The dependency matrix A = C^ (I - C)^-1 of Elliott, Golub & Jackson
    (2014, Eq. 3): A[i, j] is the share of organisation j's asset that
    ultimately belongs to the outside owners of i.  Every column adds up to 1.

    C[i, j] is the share of j held by i and C^ is the diagonal matrix of the
    shares left to outside owners, 1 minus the column sums of C.  The edge
    u -> v of weight w means that v holds the share w of u.  With
    ``holdings="equal-shares"`` the weights are ignored and a share
    ``integration`` of every organisation that has holders is split evenly
    among them (their Sec. III.A)."""
    a = np.asarray(graph.to_scipy().todense(), np.float64)
    if holdings == "equal-shares":
        pattern = (a != 0).astype(np.float64)
        holders = pattern.sum(axis=1)
        share = np.divide(integration, holders, out=np.zeros_like(holders), where=holders > 0)
        c = (pattern * share[:, None]).T
    elif holdings == "edge-weights":
        c = a.T
    else:
        raise ValueError("holdings must be 'equal-shares' or 'edge-weights'")
    held = c.sum(axis=0)
    if np.any(c < 0) or np.any(held >= 1.0):
        raise ValueError("the shares of an organisation held by others must be non-negative and add up to less than 1")
    return np.asarray(np.diag(1.0 - held) @ np.linalg.inv(np.eye(graph.n_nodes) - c), np.float64)


def fire_sale_price(graph: StaticGraph, illiquid: Any, liquid: Any, capital_ratio: float,
                    price_impact: float, price: Any) -> NDArray[np.float64]:
    """The map Phi(p) = exp(-alpha s(p)) of Cifuentes, Ferrucci & Shin (2005,
    Sec. 2.3): the market price of the illiquid asset that results when all
    balance sheets are valued at the price p.  An equilibrium price is a
    fixed point, Phi(p) = p; where Phi(p) < p the price spirals down, and if
    Phi(p) >= p for every p the only equilibrium is p = 1 (their
    Propositions 2 and 3).  ``price`` may be an array of prices in (0, 1].
    Edge u -> v of weight w: u owes v the amount w."""
    from .engines.e11_clearing import forced_sales, relative_liabilities

    n = graph.n_nodes
    owed, pi_t = relative_liabilities(graph)
    e = np.broadcast_to(np.asarray(illiquid, np.float64), (n,)).copy()
    c = np.broadcast_to(np.asarray(liquid, np.float64), (n,)).copy()
    prices = np.atleast_1d(np.asarray(price, np.float64))
    if np.any(prices <= 0.0) or np.any(prices > 1.0):
        raise ValueError("prices must be above 0 and at most 1")
    sold = [float(forced_sales(owed, pi_t, e, c, capital_ratio, float(p))["sold"].sum()) for p in prices]
    return np.asarray(np.exp(-price_impact * np.asarray(sold)), np.float64)


def fire_sale_measures(graph: StaticGraph, leverage: Any, price_impact: Any,
                       shock: Any) -> dict[str, Any]:
    """The first-round measures of Greenwood, Landier & Thesmar ('Vulnerable
    Banks', 2011 draft, Sec. 3.2) for a holdings network: an edge from bank i
    to asset k with weight h means that i holds h of k.

    ``leverage`` (debt over equity, read at bank nodes), ``price_impact``
    (price change per unit sold, read at asset nodes) and ``shock`` (the return
    of each asset, read at asset nodes; entries of bank nodes are shocks to
    that bank alone) are one number or one number per node.  With a_i the
    total holdings of bank i, m_ik = h_ik / a_i, equity e_i = a_i / (1 + b_i)
    and R1 = M S the banks' direct returns, the round of sales gives the
    returns R2 = M L M' B A R1 (their Eq. 6), and

    * ``aggregate_vulnerability``  1' A R2 / sum(e)                     (Eq. 7)
    * ``systemicness``             per bank, 1' A M L M' B A e_i e_i' R1 / sum(e)  (Eq. 9)
    * ``vulnerability``            per bank, a_i R2_i / e_i = (1 + b_i) R2_i  (Eqs. 12-13)
    * ``direct_exposure``          per bank, a_i R1_i / e_i  (the paper's V0, Sec. 4.2)
    * ``direct_return``, ``fire_sale_return``  R1 and R2 per bank
    * ``price_change``             per asset, L M' B A R1  (Eq. 5)

    Per-node results are NaN at nodes of the other kind.  The measures are
    linear in the shock: a shock of -0.5 on an asset is a 50% write-down."""
    n = graph.n_nodes
    if not graph.directed:
        raise ValueError("a holdings network needs directed links, from each bank to the assets it holds")
    h = np.asarray(graph.to_scipy().todense(), np.float64)
    a = h.sum(axis=1)
    banks = a > 0
    assets = h.sum(axis=0) > 0
    if np.any(banks & assets):
        raise ValueError("a node either holds assets (a bank) or is held (an asset), not both")
    b = np.where(banks, np.broadcast_to(np.asarray(leverage, np.float64), (n,)), 0.0)
    liq = np.where(assets, np.broadcast_to(np.asarray(price_impact, np.float64), (n,)), 0.0)
    s = np.broadcast_to(np.asarray(shock, np.float64), (n,))
    m = np.divide(h, a[:, None], out=np.zeros_like(h), where=a[:, None] > 0)
    r1 = np.where(banks, s, 0.0) + m @ np.where(assets, s, 0.0)
    spill = m @ np.diag(liq) @ m.T @ np.diag(b * a)       # M L M' B A
    r2 = spill @ r1
    equity = np.divide(a, 1.0 + b, out=np.zeros_like(a), where=banks)
    total = float(equity.sum())

    def only(mask: NDArray[np.bool_], values: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.where(mask, values, np.nan)

    return {
        "aggregate_vulnerability": float(a @ r2) / total,
        "systemicness": only(banks, (a @ spill) * r1 / total),
        "vulnerability": only(banks, (1.0 + b) * r2),
        "direct_exposure": only(banks, (1.0 + b) * r1),
        "direct_return": only(banks, r1),
        "fire_sale_return": only(banks, r2),
        "price_change": only(assets, liq * (m.T @ (b * a * r1))),
        "total_equity": total,
    }
# ------------------------------------------------- urns and exchange (E1)
def polya_complete_red_probability(red: NDArray[np.float64] | list[float],
                                   black: NDArray[np.float64] | list[float]) -> float:
    """Probability that any node of a complete network draws red at any step,
    when equal numbers of red and black balls are added (Hayhoe, Alajaji and
    Gharesifard 2018, Lemma 4.1): ρ = (all red balls) / (all balls) at the
    start.  Exact, and the same at every step."""
    r, b = float(np.sum(red)), float(np.sum(black))
    return r / (r + b)


def polya_complete_pair_probability(red: NDArray[np.float64] | list[float],
                                    black: NDArray[np.float64] | list[float], added: float) -> float:
    """Probability that, on a complete network of N nodes with Δ_r = Δ_b = Δ,
    a node drew red at step 1 and the same or any other node draws red at a
    later step n >= 2 (Hayhoe, Alajaji and Gharesifard 2018, Lemma 4.3):
    ρ (ρ + (1 + (N - 1) ρ) δ / N) / (1 + δ), with ρ the starting share of red
    among all balls and δ = N Δ / (all balls).  Exact, and the same for every n."""
    n = len(red)
    total = float(np.sum(red)) + float(np.sum(black))
    rho = float(np.sum(red)) / total
    delta = n * added / total
    return rho * (rho + (1.0 + (n - 1) * rho) * delta / n) / (1.0 + delta)


def polya_two_node_consecutive_probability(rho: float, delta: float) -> dict[str, float]:
    """Probability that node 1 of a two-node complete network draws red at two
    consecutive steps (Hayhoe, Alajaji and Gharesifard 2018, Remark 4.2), for
    steps (1, 2) and steps (2, 3); ρ is the starting share of red among all
    balls and δ = 2 Δ / (all balls), Δ_r = Δ_b = Δ.  The two differ, which is
    the source's proof that the process is not stationary.  Exact."""
    first = rho * (rho + (1.0 + rho) * delta / 2.0) / (1.0 + delta)
    second = rho * (4.0 * rho + delta * (2.0 + 14.0 * rho) + delta ** 2 * (6.0 + 14.0 * rho)
                    + delta ** 3 * (5.0 + 3.0 * rho)) / (4.0 * (1.0 + delta) ** 2 * (1.0 + 2.0 * delta))
    return {"steps 1 and 2": first, "steps 2 and 3": second}


def polya_limit_beta(graph: Any, red: Any, black: Any, added: float,
                     model: str = "II(a)") -> list[tuple[float, float]]:
    """For every node, the parameters (a, b) of the Beta distribution that the
    source's analytical approximations give for the long-run share of steps at
    which the node is infected (Hayhoe, Alajaji and Gharesifard 2018, Sec. V.B).

    Each node's draws are approximated by a classical Polya process with
    ρ_i = (red balls in the node's super urn) / (all balls in it) and a
    correlation parameter built from δ_i = N Δ / (balls in the super urn),
    N being the number of nodes of the network:
    ``"II(a)"`` (large networks) δ'_i = δ_i / (N + (N - 1) δ_i);
    ``"II(b)"`` (small networks) δ*_i = δ_i / (N² + (N - 1) δ_i).
    The limit is Beta(ρ_i / δ, (1 - ρ_i) / δ).  An approximation: exact only
    under the assumptions of the source's Lemma 5.1; Δ_r = Δ_b = Δ."""
    n = graph.n_nodes
    adjacency = graph.to_scipy()
    r = np.broadcast_to(np.asarray(red, np.float64), (n,))
    total = r + np.broadcast_to(np.asarray(black, np.float64), (n,))
    pooled = total + adjacency @ total
    rho = (r + adjacency @ r) / pooled
    delta = n * added / pooled
    if model == "II(a)":
        corr = delta / (n + (n - 1) * delta)
    elif model == "II(b)":
        corr = delta / (n * n + (n - 1) * delta)
    else:
        raise ValueError("model must be 'II(a)' or 'II(b)'")
    return [(float(p / c), float((1.0 - p) / c)) for p, c in zip(rho, corr, strict=True)]


def wealth_stationary_variance(saving: float, agents: int) -> float:
    """Stationary variance of one agent's money, in units of the squared mean
    money per agent, for random pair exchange with saving fraction λ among N
    agents: (N - 1)(1 - λ) / (N (1 + 2λ) + 1 - λ).

    Exact for every N >= 2 (our derivation, not in the source): in the
    stationary state a trade leaves the expected sum of squares of the pair
    unchanged, which gives E[m_i m_j] = E[m²] (1 + 2λ)/(2 + λ) for two different
    agents, and the conserved total fixes the rest.  For λ = 0 it is
    (N - 1)/(N + 1), the value for money spread uniformly over all ways of
    sharing the total, whose large-N limit 1 is the exponential distribution of
    Dragulescu and Yakovenko (2000).  For N = 2 it is (1 - λ)/(3 (1 + λ))."""
    return (agents - 1) * (1.0 - saving) / (agents * (1.0 + 2.0 * saving) + 1.0 - saving)


def wealth_exponential_share_below(fraction: float = 0.5) -> float:
    """Share of agents holding less than ``fraction`` times the mean in the
    exponential (Boltzmann-Gibbs) distribution P(m) = exp(-m/T)/T of Dragulescu
    and Yakovenko (2000), Sec. II: 1 - exp(-fraction).  The distribution of a
    large population trading without saving."""
    return 1.0 - math.exp(-fraction)
# ------------------------------------------------------------- road traffic
def traffic_deterministic_flow(density: float, max_speed: int = 1) -> float:
    """Flow (vehicles passing a point per time step) that a one-lane ring of
    cells settles into when vehicles never slow down at random:
    min(density x max_speed, 1 - density).

    For max_speed 1 this is the one-dimensional analog in Biham, Middleton and
    Levine (1992): speed 1 below density 1/2 and (1 - p)/p above.  For larger
    maximum speeds (the Nagel-Schreckenberg rule without randomization) it is
    a standard result that their source paper does not state: below density
    1/(max_speed + 1) every vehicle drives at full speed, above it every empty
    cell is passed by one vehicle per time step.
    """
    if not 0.0 <= density <= 1.0:
        raise ValueError("density must lie between 0 and 1")
    return float(min(density * max_speed, 1.0 - density))


def idm_equilibrium_gap(speed: float, desired_speed: float = 120.0 / 3.6, time_headway: float = 1.6,
                        acceleration_exponent: float = 4.0, jam_distance: float = 2.0,
                        jam_distance_1: float = 0.0) -> float:
    """Gap (m) at which identical vehicles of the intelligent driver model all
    keep the speed ``speed`` (m/s): Treiber, Hennecke and Helbing (2000), Eq. 8,
    (s0 + s1 sqrt(v/v0) + v T) / sqrt(1 - (v/v0)^delta).  Defaults: their Table I."""
    from .engines.e4_traffic import idm_equilibrium_gap as gap

    return float(gap(speed, desired_speed=desired_speed, time_headway=time_headway,
                     acceleration_exponent=acceleration_exponent, jam_distance=jam_distance,
                     jam_distance_1=jam_distance_1))


def idm_equilibrium_speed(gap: float, desired_speed: float = 120.0 / 3.6, time_headway: float = 1.6,
                          acceleration_exponent: float = 4.0, jam_distance: float = 2.0,
                          jam_distance_1: float = 0.0) -> float:
    """Speed (m/s) at which the gap ``gap`` (m) is kept: Eq. 8 of Treiber,
    Hennecke and Helbing (2000) solved numerically for the speed.  Their Eqs.
    9-11 are the cases delta = 1, 2 (with s0 = 0) and delta -> infinity."""
    from .engines.e4_traffic import idm_equilibrium_speed as speed

    return speed(gap, desired_speed=desired_speed, time_headway=time_headway,
                 acceleration_exponent=acceleration_exponent, jam_distance=jam_distance,
                 jam_distance_1=jam_distance_1)


def idm_equilibrium_flow(density: float, vehicle_length: float = 5.0, **model: float) -> float:
    """Flow (vehicles per second) of homogeneous traffic of the intelligent
    driver model at ``density`` vehicles per metre: density x equilibrium speed
    at the gap 1/density - vehicle length (Treiber, Hennecke and Helbing 2000,
    Eq. 12 with Eq. 8).  Further keywords as for :func:`idm_equilibrium_speed`."""
    if not density > 0:
        raise ValueError("density must be positive")
    gap = 1.0 / density - vehicle_length
    return density * idm_equilibrium_speed(gap, **model) if gap > 0 else 0.0
# ------------------------------------------------- information cascade (PM-052)
def cascade_probabilities(p: float, n: int) -> tuple[float, float, float]:
    """Probabilities of an UP cascade, no cascade and a DOWN cascade after an
    even number ``n`` of individuals, before the value is known (Bikhchandani,
    Hirshleifer, Welch 1992, Eq. 1): (1 - (p - p²)^(n/2))/2, (p - p²)^(n/2),
    (1 - (p - p²)^(n/2))/2, with p the probability that a signal is right."""
    if n < 0 or n % 2:
        raise ValueError("the formula holds after an even number of individuals")
    none = (p - p * p) ** (n // 2)
    return (1.0 - none) / 2.0, none, (1.0 - none) / 2.0


def cascade_probabilities_given_value(p: float, n: int) -> tuple[float, float, float]:
    """Probabilities of the correct cascade, no cascade and the wrong cascade
    after an even number ``n`` of individuals, given the true value
    (Bikhchandani, Hirshleifer, Welch 1992, Eq. 3, written there for the value
    1, where UP is correct): p(p + 1)(1 - (p - p²)^(n/2)) / (2(1 - p + p²)),
    (p - p²)^(n/2), (p - 2)(p - 1)(1 - (p - p²)^(n/2)) / (2(1 - p + p²))."""
    if n < 0 or n % 2:
        raise ValueError("the formula holds after an even number of individuals")
    none = (p - p * p) ** (n // 2)
    scale = (1.0 - none) / (2.0 * (1.0 - p + p * p))
    return p * (p + 1.0) * scale, none, (p - 2.0) * (p - 1.0) * scale


# ---------------------------------------------------- meme competition (PM-104)
def meme_reposts_per_post(graph: StaticGraph, p_n: float, p_r: float, t_w: float = 1.0) -> float:
    """Largest eigenvalue of the matrix that takes the agents' posting rates to
    the rates of the reposts they cause, (1 - p_n) p_r (W/N) A, where A[i, j] = 1
    when i follows j and W = floor(t_w N) is the number of selections a post
    stays on a screen (own remark).  Below 1 the number of posts per time unit
    settles; at 1 or above every post causes at least one further post on
    average and, without memory (p_m = 0), the number of posts grows without
    bound."""
    n = graph.n_nodes
    if graph.n_edges == 0:
        return 0.0
    follows = _follow_matrix(graph).astype(np.float64)
    if n <= 3:
        top = float(np.max(np.abs(np.linalg.eigvals(follows.toarray()))))
    else:
        top = float(np.max(np.abs(spla.eigs(follows, k=1, which="LM", return_eigenvectors=False))))
    return (1.0 - p_n) * p_r * (math.floor(t_w * n) / n) * top


def _follow_matrix(graph: StaticGraph) -> sp.csr_array:
    """A[i, j] = number of links from j to i: the posts of j appear on the screen of i."""
    n = graph.n_nodes
    data = np.ones(graph.in_indices.size, np.float64)
    return sp.csr_array((data, graph.in_indices, graph.in_indptr), shape=(n, n))


def meme_posting_rates(graph: StaticGraph, p_n: float, p_r: float, t_w: float = 1.0) -> NDArray[np.float64]:
    """Expected posts of every agent per time unit in the steady state when
    nothing is posted from memory (p_m = 0); own remark, exact.

    An agent is selected once per time unit on average.  When selected it
    posts a new meme with probability p_n and otherwise reposts each post on
    its screen with probability p_r.  Its screen holds what the agents it
    follows posted in the last W = floor(t_w N) selections, on average W/N
    times their rate.  So the rates a solve a = p_n + (1 - p_n) p_r (W/N) A a,
    with A[i, j] = 1 when i follows j.  Raises when every post causes one further
    post or more on average (reposting then feeds on itself and there is no
    steady state)."""
    n = graph.n_nodes
    top = meme_reposts_per_post(graph, p_n, p_r, t_w)
    if top >= 1.0:
        raise ValueError("no steady state: every post causes one further post or more on average")
    follows = (1.0 - p_n) * p_r * (math.floor(t_w * n) / n) * _follow_matrix(graph)
    rates = np.full(n, p_n)
    # a = p_n + G a by repeated substitution; the error shrinks by the factor `top` each time
    for _ in range(100_000):
        new = p_n + follows @ rates
        change = float(np.max(np.abs(new - rates)))
        rates = new
        if change <= 1e-14 * float(np.max(rates)):
            break
    return rates


# ----------------------------- awareness and epidemic on two layers (PM-014)
def _two_layers(graph: Any) -> tuple[sp.csr_array, sp.csr_array]:
    if getattr(graph, "kind", "") != "multilayer" or len(graph.layers) != 2:
        raise ValueError("needs a multilayer graph with exactly two layers")
    return graph.layers[0].to_scipy(), graph.layers[1].to_scipy()


def _largest_eigenvalue(matrix: sp.csr_array) -> float:
    """Largest eigenvalue of a symmetric matrix with non-negative entries."""
    n = matrix.shape[0]
    if n <= 3 or matrix.nnz == 0:
        return float(np.max(np.linalg.eigvalsh(matrix.toarray()))) if n else 0.0
    vals = spla.eigsh(matrix, k=1, which="LA", v0=np.ones(n) / np.sqrt(n), return_eigenvectors=False)
    return float(vals[0])


def awareness_epidemic_markov_chain(graph: Any, inform: float, forget: float, infect: float, recover: float,
                                    attenuation: float = 0.0, initial_infected: float = 0.2,
                                    steps: int = 5000, tol: float = 1e-12) -> dict[str, Any]:
    """Stationary state of the microscopic Markov chain equations of the
    awareness-epidemic model (Granell, Gomez, Arenas 2013, Eqs. 1 and 2).

    The equations follow, for every node i, the probabilities of the three
    states, assuming that the states of neighbours are independent.  They are
    iterated from every node infected with probability ``initial_infected``
    (and otherwise unaware) until no probability changes by more than ``tol``
    or for ``steps`` time steps.  Returns the mean probability of being aware
    (``aware``) and infected (``infected``), the per-node probabilities
    (``p_aware``, ``p_infected``) and the number of iterations.  An
    approximation: the source reports errors of about 2% against simulation.
    """
    a, b = _two_layers(graph)
    n = a.shape[0]
    p_ai = np.full(n, float(initial_infected))
    p_as = np.zeros(n)
    p_us = 1.0 - p_ai
    done = 0
    for done in range(1, steps + 1):  # noqa: B007
        with np.errstate(divide="ignore"):
            r = np.exp(a @ np.log1p(-inform * (p_ai + p_as)))
            q_a = np.exp(b @ np.log1p(-attenuation * infect * p_ai))
            q_u = np.exp(b @ np.log1p(-infect * p_ai))
        new_us = p_ai * forget * recover + p_us * r * q_u + p_as * forget * q_u
        new_as = p_ai * (1 - forget) * recover + p_us * (1 - r) * q_a + p_as * (1 - forget) * q_a
        new_ai = (p_ai * (1 - recover) + p_us * ((1 - r) * (1 - q_a) + r * (1 - q_u))
                  + p_as * (forget * (1 - q_u) + (1 - forget) * (1 - q_a)))
        change = float(max(np.max(np.abs(new_us - p_us)), np.max(np.abs(new_as - p_as)),
                           np.max(np.abs(new_ai - p_ai))))
        p_us, p_as, p_ai = new_us, new_as, new_ai
        if change <= tol:
            break
    return {"aware": float(np.mean(p_as + p_ai)), "infected": float(np.mean(p_ai)),
            "p_aware": p_as + p_ai, "p_infected": p_ai, "iterations": done}


def awareness_alone_stationary(graph: Any, inform: float, forget: float, steps: int = 100_000,
                               tol: float = 1e-13) -> NDArray[np.float64]:
    """Per-node probability of being aware when nobody is infected: the fixed
    point of p_i = (1 - forget) p_i + (1 - p_i)(1 - r_i), r_i the product over
    neighbours j of the first layer of (1 - inform p_j) (Granell, Gomez, Arenas
    2013, Eq. 3 and the text after Eq. 5).  The largest fixed point is returned
    (the iteration starts from everybody aware); it is 0 below the onset of
    awareness."""
    a, _ = _two_layers(graph)
    p = np.ones(a.shape[0])
    for _ in range(steps):
        with np.errstate(divide="ignore"):
            r = np.exp(a @ np.log1p(-inform * p))
        new = (1 - forget) * p + (1 - p) * (1 - r)
        change = float(np.max(np.abs(new - p)))
        p = new
        if change <= tol:
            break
    return p


def awareness_onset(graph: Any, forget: float) -> float:
    """Informing probability above which awareness sustains itself without any
    infection: λ_c = δ / Λ_max(A), A the adjacency matrix of the first layer
    (Granell, Gomez, Arenas 2013, text after Eq. 5).  First order in the
    probabilities, within the Markov chain approximation."""
    a, _ = _two_layers(graph)
    return float(forget) / _largest_eigenvalue(a)


def awareness_epidemic_threshold(graph: Any, inform: float, forget: float, recover: float,
                                 attenuation: float = 0.0) -> float:
    """Onset of the epidemic β_c = μ / Λ_max(H), with H_ji = (1 - (1 - γ) p_i^A) b_ji,
    b the adjacency matrix of the second layer and p_i^A the stationary
    probability that node i is aware in the absence of infection (Granell,
    Gomez, Arenas 2013, Eqs. 4 and 5).  Below the onset of awareness p^A = 0
    and this is μ / Λ_max(B).  Within the Markov chain approximation; infinite
    when Λ_max(H) = 0."""
    _, b = _two_layers(graph)
    p_aware = awareness_alone_stationary(graph, inform, forget)
    # H = B D with D = diag(1 - (1 - γ) p^A) has the eigenvalues of the symmetric D^1/2 B D^1/2
    root = sp.diags_array(np.sqrt(np.clip(1.0 - (1.0 - attenuation) * p_aware, 0.0, None)))
    top = _largest_eigenvalue(sp.csr_array(root @ b @ root))
    return float(recover) / top if top > 0 else math.inf


# ------------------------------------------- spontaneous recovery (PM-191)
def spontaneous_recovery_internal_share(internal: float, recovery: float) -> float:
    """Average fraction of internally failed nodes, p* = 1 - exp(-p τ), for a
    probability p of internal failure per time step and recovery time τ
    (Majdandzic et al. 2014, main text and Supplementary Information B; the
    exact value for whole time steps is 1 - (1 - p)^τ, which this approaches
    for small p)."""
    return float(-math.expm1(-internal * recovery))


def spontaneous_recovery_internal_probability(share: float, recovery: float) -> float:
    """The probability p of internal failure per time step that gives the
    average internally failed fraction p* = ``share``: p = -ln(1 - p*) / τ
    (inverse of :func:`spontaneous_recovery_internal_share`)."""
    if not 0.0 <= share < 1.0:
        raise ValueError("the share must be at least 0 and below 1")
    return float(-math.log1p(-share) / recovery)


def spontaneous_recovery_mean_field(external: float, share: float, degrees: Any, threshold: int,
                                    grid: int = 20_001) -> list[float]:
    """Fractions of failed nodes a = 1 - <z> that solve the mean-field equation
    a = p* + r (1 - p*) Σ_k f_k Σ_{j=0..m} C(k, j) a^(k-j) (1 - a)^j
    (Majdandzic et al. 2014, Eq. 1), in increasing order.

    ``degrees`` is the degree of every node (or one number when all nodes have
    the same degree), ``share`` is p*, ``external`` is r and ``threshold`` is m.
    One solution means a single phase; three mean two stable phases (the
    smallest and the largest) and an unstable one between them.  An
    approximation that neglects correlations between neighbours.
    """
    from scipy.optimize import brentq
    from scipy.stats import binom

    ks, counts = np.unique(np.atleast_1d(np.asarray(degrees, np.int64)), return_counts=True)
    weights = counts / counts.sum()

    def excess(a: Any) -> Any:
        # a neighbourhood is critically damaged when at most m of the k neighbours are active
        damaged = weights @ binom.cdf(threshold, ks[:, None], 1.0 - np.atleast_1d(a)[None, :])
        return share + external * (1.0 - share) * damaged - a

    xs = np.linspace(0.0, 1.0, grid)
    values = excess(xs)
    roots = [float(x) for x, v in zip(xs, values, strict=True) if v == 0.0]
    for i in np.flatnonzero(values[:-1] * values[1:] < 0):
        roots.append(float(brentq(lambda a: float(excess(a)[0]), xs[i], xs[i + 1], xtol=1e-14)))
    return sorted(roots)
from .analytic_adsorption import *  # noqa: E402, F403  (results for PM-375)
from .analytic_bargaining import *  # noqa: E402, F403  (results for PM-404)
from .analytic_blocking import *  # noqa: E402, F403  (steady state for PM-441)
from .analytic_chains import *  # noqa: E402, F403  (closed forms and static states for PM-171)
from .analytic_colliding import *  # noqa: E402, F403  (results for PM-568)
from .analytic_coloravoid import *  # noqa: E402, F403  (results for PM-548)
from .analytic_coulomb import *  # noqa: E402, F403  (results for PM-342)
from .analytic_doom_loop import *  # noqa: E402, F403  (results for PM-517)
from .analytic_dtn import *  # noqa: E402, F403  (bounds for PM-482)
from .analytic_elastoplastic import *  # noqa: E402, F403  (results for PM-351)
from .analytic_entanglement import *  # noqa: E402, F403  (results for PM-435)
from .analytic_ghs import *  # noqa: E402, F403  (results for PM-561)
from .analytic_graph_mfg import *  # noqa: E402, F403  (results for PM-438)
from .analytic_hughes import *  # noqa: E402, F403  (results for PM-324)
from .analytic_inclusion import *  # noqa: E402, F403  (canonical marginals for PM-566)
from .analytic_intermittent import *  # noqa: E402, F403  (results for PM-462)
from .analytic_jigsaw import *  # noqa: E402, F403  (results for PM-509)
from .analytic_liquid import *  # noqa: E402, F403  (results for PM-540)
from .analytic_meme import *  # noqa: E402, F403  (results for PM-348)
from .analytic_neurons2 import *  # noqa: E402, F403  (results for PM-062, PM-071 and PM-219)
from .analytic_observability import *  # noqa: E402, F403  (results for PM-549)
from .analytic_oscillators import *  # noqa: E402, F403  (closed forms for PM-184, PM-185, PM-206)
from .analytic_oscillators3 import *  # noqa: E402, F403  (results for PM-061)
from .analytic_pebbling import *  # noqa: E402, F403  (results for PM-502)
from .analytic_push_relabel import *  # noqa: E402, F403  (bounds for PM-536)
from .analytic_recruitment import *  # noqa: E402, F403  (results for PM-416)
from .analytic_risk_sharing import *  # noqa: E402, F403  (results for PM-425)
from .analytic_skill import *  # noqa: E402, F403  (results for PM-334)
from .analytic_spp import *  # noqa: E402, F403  (results for PM-393)
from .analytic_ssr import *  # noqa: E402, F403  (results for PM-565)
from .analytic_threads import *  # noqa: E402, F403  (results for PM-388)
from .analytic_transients import *  # noqa: E402, F403  (closed forms for PM-241)
from .analytic_urn import *  # noqa: E402, F403  (results for PM-400)
from .analytic_vertex import *  # noqa: E402, F403  (results for PM-370)
from .analytic_wave import *  # noqa: E402, F403  (results for PM-461)
from .analytic_wom_election import *  # noqa: E402, F403  (results for PM-447)


def random_links_largest_share(links_per_node: float) -> float:
    """Share S of the nodes in the largest cluster when r n links have been
    placed uniformly at random on n nodes, for very large n (Erdős and Rényi):
    the largest solution of S = 1 - exp(-2 r S), which is 0 up to r = 1/2.
    Just above 1/2 it is S ≈ 4r - 2, the form quoted by Achlioptas, D'Souza and
    Spencer (2009); S = 1/2 is reached at r = ln 2, so that their window from a
    vanishing share to one half is (ln 2 - 1/2) n = 0.193 n links."""
    r = float(links_per_node)
    if r <= 0.5:
        return 0.0
    s = 1.0
    for _ in range(100_000):
        new = 1.0 - math.exp(-2.0 * r * s)
        if abs(new - s) < 1e-15:
            break
        s = new
    return s


def explosive_percolation_reported() -> dict[str, float]:
    """Numbers Achlioptas, D'Souza and Spencer (2009) report from simulations
    of the product rule, not derived: the links per node at which the giant
    cluster appears (``threshold``, 0.888...), the bound Δ < ``window_bound`` x
    n^(2/3) on the number of links between a largest cluster below n^(1/2) and
    one above n/2 (with Δ / n^(2/3) expected to tend to 1), and for links
    placed at random the corresponding Δ > ``random_window_per_node`` x n."""
    return {"threshold": 0.888, "window_bound": 2.0, "window_exponent": 2.0 / 3.0,
            "random_window_per_node": 0.193}


def routing_sending_shares(graph: StaticGraph) -> NDArray[np.float64]:
    """Share of all created packets that each node has to send, as creator or
    as relay, when packets are routed by distance alone (h = 1 in the model of
    Echenique, Gómez-Gardeñes and Moreno 2005) between uniformly random pairs
    of different nodes; a packet with several next hops on shortest paths takes
    each with the same probability.  Exact for a connected undirected network;
    own remark, not in the source."""
    from .engines.e9_routing import hop_distances, sending_load

    indptr = np.asarray(graph.indptr, np.int64)
    indices = np.asarray(graph.indices, np.int64)
    dist = hop_distances(indptr, indices)
    if int(dist.max()) == 255:
        raise ValueError("the network must be connected")
    n = graph.n_nodes
    return np.asarray(sending_load(indptr, indices, dist), np.float64) / (n * (n - 1.0))


def routing_distance_only_threshold(graph: StaticGraph) -> float:
    """Packets per time step above which routing by distance alone (h = 1)
    congests: a node sends one packet per step, so its queue grows without
    bound once it has to send more than one per step, p x (its sending share)
    > 1.  The threshold is 1 / (largest sending share).  Own remark (a queueing
    argument), not in the source; on the source's network it gives 3.07 where
    the source reports p_c = 3."""
    return float(1.0 / routing_sending_shares(graph).max())


def routing_distance_only_order_parameter(graph: StaticGraph, rate: float) -> float:
    """The order parameter ρ of Echenique et al. (2005, Eq. 2) for routing by
    distance alone (h = 1) while only the busiest node is congested: packets
    pile up there at the rate p b - 1 (b its sending share), so ρ = b - 1/p,
    and 0 below the threshold.  Returns NaN when a second node would be
    congested as well (the formula then no longer holds).  Own remark."""
    shares = np.sort(routing_sending_shares(graph))
    p = float(rate)
    if p * shares[-1] <= 1.0:
        return 0.0
    if shares.size > 1 and p * shares[-2] > 1.0:
        return float("nan")
    return float(shares[-1] - 1.0 / p)


def overload_star_load(links_per_node: float) -> float:
    """Load (betweenness over ordered pairs) of a new node that has linked to m
    nodes with no other links: m (m - 1).  Holme and Kim (2002, Sec. III): if the
    load limit is about this value, a new node breaks when it attaches its last
    link (their Fig. 4, m = 27 for a limit of 700)."""
    m = float(links_per_node)
    return m * (m - 1.0)


def overload_minimum_largest_load(n_nodes: float, mean_distance: float) -> float:
    """Lower bound on the largest load in a connected network of N nodes with
    mean distance l: the loads add up to N (N - 1)(l - 1), so their mean, and
    hence the largest, is at least (N - 1)(l - 1) (Holme and Kim 2002, Eqs. 8
    and 9)."""
    return (float(n_nodes) - 1.0) * (float(mean_distance) - 1.0)
# ------------------------------------------- Ross-Macdonald (mosquito-borne)
def ross_macdonald_r0(m: float, a: float, b: float, c: float, g: float, v: float, r: float,
                      form: str = "smith-mckenzie") -> float:
    """Basic reproductive number R0 = m a^2 b c e^(-g v) / (g r) (Macdonald's
    formula as given by Smith et al. 2012).  For the forms 'aron-may' and
    'anderson-may' of the mosquito equation: the threshold quantity of those
    equations, without e^(-g v) and, for 'aron-may', without c (own remark)."""
    from .engines.e4_biology import ross_macdonald_r0 as r0

    return r0(m, a, b, c, g, v, r, form)


def ross_macdonald_vectorial_capacity(m: float, a: float, g: float, v: float) -> float:
    """Vectorial capacity V = m a^2 e^(-g v) / g: infectious bites that eventually
    arise from all the mosquitoes that bite one fully infectious person on one
    day (Smith et al. 2012)."""
    return m * a * a * math.exp(-g * v) / g


def ross_macdonald_critical_density(a: float, b: float, c: float, g: float, v: float, r: float) -> float:
    """Mosquitoes per human above which transmission sustains itself,
    g r / (a^2 b c e^(-g v)): the density at which R0 = 1 (Smith et al. 2012)."""
    return g * r / (a * a * b * c * math.exp(-g * v))


def ross_macdonald_endemic(m: float, a: float, b: float, c: float, g: float, v: float, r: float,
                           form: str = "smith-mckenzie") -> tuple[float, float]:
    """Steady shares (infected humans, infectious mosquitoes) with the infection
    present, (0, 0) when R0 <= 1; own derivation from the equations of Box 7 of
    Smith et al. (2012) set to zero: x = (R0 - 1) / (R0 + u / g) with u = a c
    (u = a for 'aron-may')."""
    from .engines.e4_biology import ross_macdonald_endemic as endemic

    return endemic(m, a, b, c, g, v, r, form)


# ------------------------------------------------------- vaccination game
def vaccination_critical_coverage(R0: float) -> float:
    """Vaccine coverage that eliminates the disease: 1 - 1/R0 for R0 > 1, else 0
    (Bauch and Earn 2004, Eq. 12)."""
    from .engines.e4_biology import vaccination_critical_coverage as critical

    return critical(R0)


def vaccination_infection_probability(p: Any, R0: float) -> Any:
    """Probability that an unvaccinated individual is eventually infected at
    coverage p: 1 - 1/(R0 (1 - p)) below the critical coverage, 0 from there on
    (Bauch and Earn 2004, Eq. 15 and Appendix)."""
    from .engines.e4_biology import vaccination_infection_probability as risk

    return risk(p, R0)


def vaccination_equilibrium_uptake(r: float, R0: float) -> float:
    """The convergently stable Nash equilibrium of the vaccination game for the
    relative risk r: P* = 1 - 1/(R0 (1 - r)) when R0 (1 - r) > 1, else 0
    (Bauch and Earn 2004, Eqs. 16-17)."""
    from .engines.e4_biology import vaccination_equilibrium_uptake as uptake

    return uptake(r, R0)


def vaccination_endemic_state(p: float, R0: float, f: float) -> tuple[float, float]:
    """Steady susceptible and infectious shares at coverage p: S = 1/R0 and
    I = f (p_crit - p) / (1 + f) below the critical coverage, (1 - p, 0) from
    there on (Bauch and Earn 2004, Eqs. 13-14)."""
    from .engines.e4_biology import vaccination_endemic_state as state

    return state(p, R0, f)


def vaccination_payoff_gain(P: float, Q: float, epsilon: float, r: float, R0: float) -> float:
    """Payoff gain of an individual who vaccinates with probability P over one
    who vaccinates with probability Q, when a share epsilon of the population
    plays P and the rest Q: [pi_p - r] (P - Q) with p = epsilon P + (1 - epsilon) Q
    (Bauch and Earn 2004, Eqs. 3 and 6)."""
    cover = epsilon * P + (1.0 - epsilon) * Q
    return (float(vaccination_infection_probability(cover, R0)) - r) * (P - Q)


def vaccination_risk_change(r: float, r_new: float, R0: float, epsilon: float = 0.0) -> tuple[float, float]:
    """(payoff gain, change of uptake) after the perceived relative risk moves
    from r to r_new: the closed forms of Table 1 of Bauch and Earn (2004).

    The payoff gain is that of adopting the new equilibrium P' when a share
    epsilon of the population already has and the rest still play the old
    equilibrium P; the change of uptake is P' - P."""
    risk_0 = 1.0 - 1.0 / R0  # probability of infection when nobody is vaccinated
    old, new = r < risk_0, r_new < risk_0
    if old and new:
        gain = (1.0 - epsilon) * (r_new - r) ** 2 / (R0 * (1.0 - r) * (1.0 - ((1.0 - epsilon) * r_new + epsilon * r)))
        return gain, (r - r_new) / (R0 * (1.0 - r) * (1.0 - r_new))
    if old:
        excess = R0 * (1.0 - r) - 1.0
        uptake = 1.0 - 1.0 / (R0 * (1.0 - r))
        return uptake * (r_new - risk_0 + (1.0 - epsilon) / R0 * excess / (1.0 + epsilon * excess)), -uptake
    if new:
        scaled = R0 * (1.0 - r_new)
        return ((1.0 - epsilon) / R0 * (scaled - 1.0) ** 2 / (epsilon + (1.0 - epsilon) * scaled),
                1.0 - 1.0 / scaled)
    return 0.0, 0.0


# --------------------------------------------------------- kinase cascade
_KINASE_TOTALS = {"KKK_tot": 3.0, "KK_tot": 1200.0, "K_tot": 1200.0, "E2_tot": 0.3, "KKPase_tot": 0.3,
                  "KPase_tot": 120.0}


def kinase_cascade_response(E1_tot: float, Km: Any = 300.0, kcat: Any = 1.0,
                            **totals: float) -> tuple[float, float, float]:
    """Steady-state free active share of the three kinases (MAPKKK, MAPKK, MAPK)
    of the cascade of Huang and Ferrell (1996) for the input E1_tot, by
    numerical solution of their rate equations.  Concentrations in nM; totals
    not given (KKK_tot, KK_tot, K_tot, E2_tot, KKPase_tot, KPase_tot) are the
    source's."""
    from .engines.e4_biology import kinase_response

    return kinase_response(E1_tot, {**_KINASE_TOTALS, **totals}, Km, kcat)


def kinase_cascade_hill(Km: Any = 300.0, kcat: Any = 1.0, **totals: float) -> list[dict[str, float]]:
    """For MAPKKK, MAPKK and MAPK in turn: the inputs giving 10%, 50% and 90% of
    the maximal steady-state response (EC10, EC50, EC90, in nM), the effective
    Hill coefficient n_H = log 81 / log(EC90 / EC10) of Huang and Ferrell (1996)
    and the maximal response.  Takes a few seconds: every point is a numerical
    solution of the rate equations."""
    from .engines.e4_biology import kinase_hill

    return kinase_hill({**_KINASE_TOTALS, **totals}, Km, kcat)
# ------------------------------------------- attraction-repulsion (PM-313)
def attraction_repulsion_interaction_probability(distance: float, exposure: float) -> float:
    """Probability (1/2)^(distance/exposure) that two agents whose positions
    are ``distance`` apart interact when one picks the other (Axelrod, Daymude,
    Forrest 2021, Interaction Rule): 1/2 at distance E, 1/4 at 2E."""
    return float(0.5 ** (distance / exposure))


def attraction_repulsion_polarization_of_split(share_at_one: float) -> float:
    """Variance of positions when a share s of the agents sits at 1 and the
    rest at 0: s(1 - s), at most 1/4 for two equal camps (the source's
    measure of polarization; 0.21 for its 30%/70% example)."""
    return float(share_at_one * (1.0 - share_at_one))


# ------------------------------------------------ weighted median (PM-314)
def weighted_median_dissonance(z: float, opinions: Any, weights: Any) -> float:
    """Sum of w_j |z - x_j|: the dissonance an agent feels at opinion ``z``
    (Mei et al. 2022, Eq. 2 with α = 1).  A weighted median of the opinions
    minimises it (Supplement, Proposition 1)."""
    x, w = np.asarray(opinions, np.float64), np.asarray(weights, np.float64)
    return float(np.sum(w * np.abs(z - x)))


def weighted_median_is_equilibrium(graph: StaticGraph, opinions: Any, self_weight: float = 1.0) -> bool:
    """Whether every node already holds the weighted median of the opinions it
    listens to, so that no update changes anything (exact)."""
    from .engines.e1_opinion import median_updates

    x = np.asarray(opinions, np.float64)
    weights = np.ones(graph.indices.size) if graph.weights is None else graph.weights.astype(np.float64)
    new = median_updates(x, graph, weights, np.full(x.size, float(self_weight)))
    return bool(np.array_equal(new, x))


# ---------------------------------------------- argument exchange (PM-236)
def argument_exchange_similarity(opinion_a: float, opinion_b: float) -> float:
    """Similarity (2 - |o_a - o_b|)/2 of two opinions in [-1, 1] (Mäs, Flache 2013, Eq. 2)."""
    return 0.5 * (2.0 - abs(opinion_a - opinion_b))


def argument_exchange_partner_probabilities(opinions: Any, agent: int, h: float) -> NDArray[np.float64]:
    """Probability that ``agent`` picks each agent as its partner: similarity^h
    divided by its sum over the other agents (Mäs, Flache 2013, Eq. 3)."""
    from .engines.e12_argument import partner_probabilities

    return partner_probabilities(np.asarray(opinions, np.float64), int(agent), float(h))
from .analytic_activity import *  # noqa: E402, F403  (results for PM-195, PM-228 and PM-242)
from .analytic_adaptive import *  # noqa: E402, F403  (results for PM-446)
from .analytic_adaptivedyn import *  # noqa: E402, F403  (results for PM-332)
from .analytic_adaptosc import *  # noqa: E402, F403  (results for PM-575)
from .analytic_ageing import *  # noqa: E402, F403  (results for PM-485)
from .analytic_aggregates import *  # noqa: E402, F403  (results for PM-259)
from .analytic_argumentation import *  # noqa: E402, F403  (results for PM-563)
from .analytic_assimilation import *  # noqa: E402, F403  (results for PM-358)
from .analytic_automata import *  # noqa: E402, F403  (results for PM-180)
from .analytic_auxin import *  # noqa: E402, F403  (results for PM-546)
from .analytic_backgammon import *  # noqa: E402, F403  (results for PM-473)
from .analytic_backprop import *  # noqa: E402, F403  (results for PM-495)
from .analytic_balance import *  # noqa: E402, F403  (results for PM-352)
from .analytic_banking import *  # noqa: E402, F403  (results for PM-254 and PM-252)
from .analytic_biology2 import *  # noqa: E402, F403  (results for PM-221 and PM-323)
from .analytic_bistable import *  # noqa: E402, F403  (results for PM-316, PM-278 and PM-291)
from .analytic_bittorrent import *  # noqa: E402, F403  (results for PM-406)
from .analytic_boxes import *  # noqa: E402, F403  (results for PM-275 and PM-292)
from .analytic_broadcast import *  # noqa: E402, F403  (results for PM-456)
from .analytic_bubbles import *  # noqa: E402, F403  (results for PM-518)
from .analytic_budworm import *  # noqa: E402, F403  (results for PM-343)
from .analytic_burning import *  # noqa: E402, F403  (results for PM-499)
from .analytic_bursts import *  # noqa: E402, F403  (results for PM-121 and PM-165)
from .analytic_cascades3 import *  # noqa: E402, F403  (results for PM-129 and PM-016)
from .analytic_cfi import *  # noqa: E402, F403  (results for PM-496)
from .analytic_chase import *  # noqa: E402, F403  (results for PM-534)
from .analytic_chemotaxis import *  # noqa: E402, F403  (results for PM-331)
from .analytic_circuits import *  # noqa: E402, F403  (results for PM-068 and PM-240)
from .analytic_cliquepercolation import *  # noqa: E402, F403  (results for PM-547)
from .analytic_clocks import *  # noqa: E402, F403  (results for PM-530)
from .analytic_coherent import *  # noqa: E402, F403  (results for PM-379)
from .analytic_collapse import *  # noqa: E402, F403  (results for PM-364)
from .analytic_consensus import *  # noqa: E402, F403  (results for PM-235, PM-290 and PM-268)
from .analytic_consistency import *  # noqa: E402, F403  (results for PM-430)
from .analytic_control import *  # noqa: E402, F403  (results for PM-300)
from .analytic_cooperation import *  # noqa: E402, F403  (results for PM-102, PM-305 and PM-273)
from .analytic_core_periphery import *  # noqa: E402, F403  (results for PM-422)
from .analytic_coverage import *  # noqa: E402, F403  (results for PM-464)
from .analytic_credit_cycles import *  # noqa: E402, F403  (results for PM-452)
from .analytic_crossdiff import *  # noqa: E402, F403  (results for PM-574)
from .analytic_crowd import *  # noqa: E402, F403  (closed forms for PM-320)
from .analytic_culture import *  # noqa: E402, F403  (closed forms for PM-021 and PM-050)
from .analytic_daisyworld import *  # noqa: E402, F403  (results for PM-525)
from .analytic_diffusion import *  # noqa: E402, F403  (results for PM-427)
from .analytic_dragonking import *  # noqa: E402, F403  (results for PM-579)
from .analytic_dynsyn import *  # noqa: E402, F403  (results for PM-433)
from .analytic_ecology import *  # noqa: E402, F403  (results for PM-175, PM-267 and PM-201)
from .analytic_ecology2 import *  # noqa: E402, F403  (results for PM-160 and PM-309)
from .analytic_economy import *  # noqa: E402, F403  (results for PM-140)
from .analytic_editwar import *  # noqa: E402, F403  (exact results for PM-315)
from .analytic_election import *  # noqa: E402, F403  (results for PM-528)
from .analytic_enforcement import *  # noqa: E402, F403  (results for PM-417)
from .analytic_epidemic2 import *  # noqa: E402, F403  (results for PM-010 and PM-266)
from .analytic_evolution import *  # noqa: E402, F403  (results for PM-286, PM-210 and PM-209)
from .analytic_evolution2 import *  # noqa: E402, F403  (results for PM-057, PM-274 and PM-054)
from .analytic_finance2 import *  # noqa: E402, F403  (results for PM-253)
from .analytic_flows2 import *  # noqa: E402, F403  (results for PM-150)
from .analytic_foodwebs import *  # noqa: E402, F403  (results for PM-161)
from .analytic_fronts import *  # noqa: E402, F403  (results for PM-322, PM-041 and PM-043)
from .analytic_furfine import *  # noqa: E402, F403  (results for PM-419)
from .analytic_games2 import *  # noqa: E402, F403  (results for PM-301, PM-304 and PM-234)
from .analytic_giuh import *  # noqa: E402, F403  (results for PM-380)
from .analytic_gossip import *  # noqa: E402, F403  (results for PM-415)
from .analytic_grid import *  # noqa: E402, F403  (results for PM-081)
from .analytic_growthflow import *  # noqa: E402, F403  (results for PM-245 and PM-249)
from .analytic_hedging import *  # noqa: E402, F403  (results for PM-552)
from .analytic_herding import *  # noqa: E402, F403  (results for PM-339)
from .analytic_hipster import *  # noqa: E402, F403  (results for PM-448)
from .analytic_hitchhiking import *  # noqa: E402, F403  (results for PM-542)
from .analytic_hits import *  # noqa: E402, F403  (results for PM-526)
from .analytic_idiotypic import *  # noqa: E402, F403  (results for PM-484)
from .analytic_imitation_limited import *  # noqa: E402, F403  (results for PM-386)
from .analytic_inertialspin import *  # noqa: E402, F403  (results for PM-544)
from .analytic_influence import *  # noqa: E402, F403  (results for PM-017 and PM-018)
from .analytic_insects import *  # noqa: E402, F403  (results for PM-237 and PM-066)
from .analytic_intensity import *  # noqa: E402, F403  (results for PM-143 and PM-145)
from .analytic_lattices import *  # noqa: E402, F403  (results for PM-032)
from .analytic_lca import *  # noqa: E402, F403  (results for PM-327)
from .analytic_learning import *  # noqa: E402, F403  (results for PM-114, PM-272 and PM-303)
from .analytic_llob import *  # noqa: E402, F403  (results for PM-569)
from .analytic_lmsr import *  # noqa: E402, F403  (results for PM-347)
from .analytic_majority import *  # noqa: E402, F403  (results for PM-429)
from .analytic_markets import *  # noqa: E402, F403  (results for PM-136, PM-226 and PM-192)
from .analytic_markets2 import *  # noqa: E402, F403  (results for PM-271, PM-317 and PM-200)
from .analytic_markets3 import *  # noqa: E402, F403  (results for PM-056 and PM-138)
from .analytic_matching import *  # noqa: E402, F403  (results for PM-405)
from .analytic_memory import *  # noqa: E402, F403  (results for PM-359)
from .analytic_memorywalk import *  # noqa: E402, F403  (results for PM-389 and PM-390)
from .analytic_metapopulation import *  # noqa: E402, F403  (results for PM-399)
from .analytic_mips import *  # noqa: E402, F403  (results for PM-514)
from .analytic_mobility import *  # noqa: E402, F403  (results for PM-250, PM-255 and PM-211)
from .analytic_momentum import *  # noqa: E402, F403  (results for PM-479)
from .analytic_multilevel import *  # noqa: E402, F403  (results for PM-516)
from .analytic_navigation import *  # noqa: E402, F403  (results for PM-158, PM-279 and PM-147)
from .analytic_nca import *  # noqa: E402, F403  (results for PM-374)
from .analytic_onoff import *  # noqa: E402, F403  (results for PM-457)
from .analytic_operator import *  # noqa: E402, F403  (results for PM-489)
from .analytic_organisations import *  # noqa: E402, F403  (results for PM-262)
from .analytic_otc import *  # noqa: E402, F403  (results for PM-478)
from .analytic_ou_network import *  # noqa: E402, F403  (results for PM-407)
from .analytic_pcp import *  # noqa: E402, F403  (results for PM-459)
from .analytic_points import *  # noqa: E402, F403  (results for PM-264, PM-096 and PM-103)
from .analytic_points2 import *  # noqa: E402, F403  (results for PM-098 and PM-293)
from .analytic_ponzi import *  # noqa: E402, F403  (results for PM-426)
from .analytic_popularity import *  # noqa: E402, F403  (results for PM-164, PM-144 and PM-196)
from .analytic_power_control import *  # noqa: E402, F403  (results for PM-558)
from .analytic_predcode import *  # noqa: E402, F403  (results for PM-434)
from .analytic_proofread import *  # noqa: E402, F403  (results for PM-545)
from .analytic_propagator import *  # noqa: E402, F403  (results for PM-420)
from .analytic_protocols import *  # noqa: E402, F403  (results for PM-294, PM-295 and PM-299)
from .analytic_qsw import *  # noqa: E402, F403  (results for PM-436)
from .analytic_queues import *  # noqa: E402, F403  (results for PM-223)
from .analytic_quorum import *  # noqa: E402, F403  (results for PM-330)
from .analytic_radiation import *  # noqa: E402, F403  (results for PM-577)
from .analytic_repeater import *  # noqa: E402, F403  (results for PM-557)
from .analytic_resilient import *  # noqa: E402, F403  (results for PM-493)
from .analytic_roadflow import *  # noqa: E402, F403  (results for PM-280)
from .analytic_rumours import *  # noqa: E402, F403  (results for PM-100)
from .analytic_schumpeter import *  # noqa: E402, F403  (results for PM-571)
from .analytic_searchwalk import *  # noqa: E402, F403  (results for PM-391)
from .analytic_second_order import *  # noqa: E402, F403  (results for PM-431)
from .analytic_seismicity import *  # noqa: E402, F403  (results for PM-378)
from .analytic_selfhealing import *  # noqa: E402, F403  (results for PM-394)
from .analytic_selfish import *  # noqa: E402, F403  (results for PM-428)
from .analytic_shells import *  # noqa: E402, F403  (results for PM-368)
from .analytic_social2 import *  # noqa: E402, F403  (exact results for PM-270)
from .analytic_som import *  # noqa: E402, F403  (results for PM-346)
from .analytic_spatial import *  # noqa: E402, F403  (results for PM-159 and PM-311)
from .analytic_spatialgames import *  # noqa: E402, F403  (results for PM-115)
from .analytic_spinmarket import *  # noqa: E402, F403  (results for PM-451)
from .analytic_spins import *  # noqa: E402, F403  (results for PM-108)
from .analytic_stdp import *  # noqa: E402, F403  (results for PM-328)
from .analytic_stefan import *  # noqa: E402, F403  (results for PM-538)
from .analytic_stop_loss import *  # noqa: E402, F403  (results for PM-480)
from .analytic_streams import *  # noqa: E402, F403  (results for PM-011)
from .analytic_supply import *  # noqa: E402, F403  (results for PM-141 and PM-207)
from .analytic_swarms import *  # noqa: E402, F403  (results for PM-118 and PM-261)
from .analytic_synergy import *  # noqa: E402, F403  (results for PM-384)
from .analytic_take_grant import *  # noqa: E402, F403  (results for PM-562)
from .analytic_tiles import *  # noqa: E402, F403  (results for PM-523)
from .analytic_tokenring import *  # noqa: E402, F403  (results for PM-371)
from .analytic_traffic_gkt import *  # noqa: E402, F403  (results for PM-471)
from .analytic_transport2 import *  # noqa: E402, F403  (results for PM-034)
from .analytic_triadic import *  # noqa: E402, F403  (results for PM-567)
from .analytic_trust import *  # noqa: E402, F403  (results for PM-510)
from .analytic_value_iteration import *  # noqa: E402, F403  (results for PM-494)
from .analytic_vegetation import *  # noqa: E402, F403  (results for PM-377)
from .analytic_viral import *  # noqa: E402, F403  (results for PM-504)
from .analytic_walks2 import *  # noqa: E402, F403  (results for PM-204, PM-033 and PM-168)
from .analytic_walks3 import *  # noqa: E402, F403  (results for PM-148, PM-167 and PM-321)
from .analytic_wireless import *  # noqa: E402, F403  (results for PM-157, PM-281 and PM-289)
