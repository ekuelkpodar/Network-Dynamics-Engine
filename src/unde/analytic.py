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
