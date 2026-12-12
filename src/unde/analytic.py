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
