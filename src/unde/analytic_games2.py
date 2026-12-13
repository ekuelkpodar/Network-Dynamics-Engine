"""Exact results for experience-weighted attraction learning (PM-301), the
network game with strategic complements (PM-304) and non-Bayesian social
learning (PM-234).  The functions are re-exported by :mod:`unde.analytic`.

Sources: Camerer and Ho, 'Experience-weighted Attraction Learning in Normal
Form Games' (Caltech Social Science Working Paper 1003, December 1997; the
working paper of Econometrica 67, 827 (1999)); Ballester, Calvo-Armengol and
Zenou, 'Who's Who in Networks. Wanted: The Key Player' (Barcelona Economics
Working Paper 178, March 2005; the working paper of Econometrica 74, 1403
(2006)); Jadbabaie, Sandroni and Tahbaz-Salehi, 'Non-Bayesian Social Learning'
(PIER Working Paper 10-005, February 2010; the working paper of Games and
Economic Behavior 76, 210 (2012)).  Each function names the equation it
implements and the condition under which it holds.  All work on dense arrays
and are meant for small cases.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]

__all__ = [
    "attraction_choice_probabilities", "attraction_steady_state", "attraction_update",
    "bayes_two_signal_posterior", "bonacich_centrality", "complements_decay_bound",
    "complements_game_equilibrium", "intercentrality", "social_learning_update",
    "social_learning_without_signals",
]


# ------------------------------------------------------------- PM-301
def attraction_update(attractions: Any, weight: float, played: int, payoffs: Any, phi: float,
                      rho: float, delta: float) -> tuple[Floats, float]:
    """One period of experience-weighted attraction learning for one player
    (Camerer and Ho, Eqs. 1 and 2).

    ``attractions`` and ``weight`` are A(t-1) and N(t-1); ``payoffs[j]`` is
    what strategy j earned or would have earned against the others' play of
    period t and ``played`` the strategy used.  Returns A(t) and
    N(t) = rho N(t-1) + 1, with
    A_j(t) = (phi N(t-1) A_j(t-1) + [delta + (1 - delta) I(j = played)] payoff_j) / N(t).
    Exact."""
    old = np.asarray(attractions, np.float64)
    pay = np.asarray(payoffs, np.float64)
    if old.shape != pay.shape or old.ndim != 1:
        raise ValueError("one attraction and one payoff per strategy are needed")
    new_weight = rho * weight + 1.0
    share = np.full(old.size, delta)
    share[played] = 1.0
    out: Floats = (phi * weight * old + share * pay) / new_weight
    return out, new_weight


def attraction_choice_probabilities(attractions: Any, sensitivity: float) -> Floats:
    """The logit choice rule (Camerer and Ho, Eq. 10): strategy j is played
    with probability exp(lambda A_j) / sum_k exp(lambda A_k).  Exact."""
    a = sensitivity * np.asarray(attractions, np.float64)
    w = np.exp(a - a.max())
    out: Floats = w / w.sum()
    return out


def attraction_steady_state(payoff: float, phi: float, rho: float) -> float:
    """The level at which the attraction of a strategy settles when it earns
    the same weighted payoff in every period: payoff x (1 - rho) / (1 - phi)
    (Camerer and Ho, Sec. 3.2: 'steady-state attraction levels equal the ratio
    (1 - rho) / (1 - phi) times the steady-state average payoff').  Needs
    phi < 1 and rho < 1; exact as a limit."""
    if not (0.0 <= phi < 1.0 and 0.0 <= rho < 1.0):
        raise ValueError("a steady state needs both decay rates below 1")
    return payoff * (1.0 - rho) / (1.0 - phi)


# ------------------------------------------------------------- PM-304
def _adjacency(adjacency: Any) -> Floats:
    g = np.asarray(adjacency.toarray() if hasattr(adjacency, "toarray") else adjacency, np.float64)
    if g.ndim != 2 or g.shape[0] != g.shape[1]:
        raise ValueError("the adjacency matrix must be square")
    return g


def _walk_matrix(adjacency: Any, decay: float) -> Floats:
    g = _adjacency(adjacency)
    radius = float(np.abs(np.linalg.eigvals(g)).max()) if g.size else 0.0
    if decay < 0.0 or decay * radius >= 1.0:
        raise ValueError("the decay must be non-negative and below 1 / (largest eigenvalue)")
    out: Floats = np.linalg.inv(np.eye(g.shape[0]) - decay * g)
    return out


def complements_decay_bound(adjacency: Any) -> float:
    """The value the decay lambda / beta must stay below: 1 / mu_1(G), mu_1
    being the largest eigenvalue of the adjacency matrix (Ballester et al.,
    Theorem 1).  Infinite for a network without links.  Exact (dense
    eigenvalues)."""
    g = _adjacency(adjacency)
    radius = float(np.abs(np.linalg.eigvals(g)).max()) if g.size else 0.0
    return float("inf") if radius == 0.0 else 1.0 / radius


def bonacich_centrality(adjacency: Any, decay: float) -> Floats:
    """b(g, a) = (I - a G)^-1 1 (Ballester et al., Definition 1): for every
    node the number of walks that leave it, a walk of k links counted a^k
    times.  Needs a < 1 / mu_1(G).  Exact."""
    out: Floats = _walk_matrix(adjacency, decay).sum(axis=1)
    return out


def intercentrality(adjacency: Any, decay: float) -> Floats:
    """c_i = b_i (sum_j m_ji) / m_ii with M = (I - a G)^-1 (Ballester et al.,
    Definition 2 and, for a network that is not symmetric, Remark 4; on a
    symmetric network this is b_i^2 / m_ii).  c_i is the fall of the total
    centrality sum(b) when node i and its links are removed (the proof of
    Theorem 3).  Exact."""
    m = _walk_matrix(adjacency, decay)
    out: Floats = m.sum(axis=1) * m.sum(axis=0) / np.diag(m)
    return out


def complements_game_equilibrium(adjacency: Any, benefit: float, concavity: float, substitution: float,
                                 complementarity: float) -> Floats:
    """The only Nash equilibrium of the linear-quadratic game (Ballester et
    al., Theorem 1, Eq. 4): x = alpha b / (beta + gamma sum(b)) with
    b = b(g, lambda / beta).  Needs beta > lambda mu_1(G).  Exact."""
    b = bonacich_centrality(adjacency, complementarity / concavity)
    out: Floats = benefit * b / (concavity + substitution * float(b.sum()))
    return out


# ------------------------------------------------------------- PM-234
def social_learning_update(beliefs: Any, weights: Any, likelihoods: Any) -> Floats:
    """One period of the belief update of Jadbabaie et al. (Eq. 3):
    mu_i(t+1)(s) = a_ii mu_i(t)(s) l_i(signal_i | s) / m_i + sum_{j != i} a_ij mu_j(t)(s),
    m_i = sum_s mu_i(t)(s) l_i(signal_i | s).

    ``beliefs`` has one row per agent and one column per state; ``weights`` is
    the matrix A (rows sum to 1, a_ii on the diagonal); ``likelihoods[i, s]``
    is the probability, in state s, of the signal agent i saw.  Exact."""
    mu = np.asarray(beliefs, np.float64)
    a = np.asarray(weights, np.float64)
    like = np.asarray(likelihoods, np.float64)
    if mu.ndim != 2 or like.shape != mu.shape or a.shape != (mu.shape[0], mu.shape[0]):
        raise ValueError("beliefs and likelihoods are agents x states, weights agents x agents")
    if not np.allclose(a.sum(axis=1), 1.0):
        raise ValueError("every row of the weights must sum to 1")
    posterior = mu * like
    posterior /= posterior.sum(axis=1, keepdims=True)
    own = np.diag(a)
    out: Floats = own[:, None] * posterior + (a - np.diag(own)) @ mu
    return out


def social_learning_without_signals(beliefs: Any, weights: Any, periods: int) -> Floats:
    """Beliefs after ``periods`` periods when no agent's signal carries
    information: mu(t) = A^t mu(0), the model of DeGroot to which the update
    reduces (Jadbabaie et al., Sec. 3.3).  Exact."""
    mu = np.asarray(beliefs, np.float64)
    a = np.asarray(weights, np.float64)
    out: Floats = np.linalg.matrix_power(a, int(periods)) @ mu
    return out


def bayes_two_signal_posterior(prior: Any, first_probability: Any, n_first: int, n_signals: int) -> Floats:
    """The belief of an agent that relies on itself alone (a_ii = 1, the
    'standard Bayesian case' of Jadbabaie et al., Sec. 3.3) after
    ``n_signals`` signals of which ``n_first`` were the first of two:
    proportional to prior(s) p_s^n_first (1 - p_s)^(n_signals - n_first),
    p_s = ``first_probability[s]`` being the chance of the first signal in
    state s.  Exact."""
    mu = np.asarray(prior, np.float64)
    p = np.asarray(first_probability, np.float64)
    if mu.shape != p.shape or mu.ndim != 1:
        raise ValueError("one prior probability and one signal probability per state are needed")
    log_like = n_first * np.log(p) + (n_signals - n_first) * np.log1p(-p)
    w = np.where(mu > 0.0, mu * np.exp(log_like - log_like.max()), 0.0)
    out: Floats = w / w.sum()
    return out
