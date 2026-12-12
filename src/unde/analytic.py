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
