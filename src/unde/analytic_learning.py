"""Exact results for three models of learning: log-linear strategy revision
(PM-114), regret matching (PM-303) and learning from neighbours (PM-272).
The functions are re-exported by :mod:`unde.analytic`.

Sources: Blume, Games and Economic Behavior 5, 387 (1993); Hart and
Mas-Colell, Econometrica 68, 1127 (2000); Bala and Goyal, 'Learning from
Neighbors' (July 1996 version of Review of Economic Studies 65, 595 (1998)).
Each function names the equation it implements and the condition under which
it holds.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

Floats = NDArray[np.float64]

__all__ = [
    "learning_abandon_probability", "learning_observations_needed", "learning_ruin_probability",
    "logit_choice_probabilities", "logit_ring_shares", "logit_stationary_distribution",
    "matrix_game_potential", "regret_matching_inertia_bound", "risk_dominant_strategy",
    "two_player_regrets",
]


def _matrix(payoffs: Any) -> Floats:
    flat = np.asarray(payoffs, np.float64)
    if flat.ndim == 2 and flat.shape[0] == flat.shape[1] and flat.shape[0] >= 2:
        return flat
    k = round(math.sqrt(flat.size))
    if flat.ndim != 1 or k * k != flat.size or k < 2:
        raise ValueError("payoffs must be a square matrix, or its rows one after another")
    return flat.reshape(k, k)


# ------------------------------------------------------------- PM-114
def logit_choice_probabilities(payoffs: Any, neighbour_counts: Any, beta: float) -> Floats:
    """Probabilities with which a revising player picks each strategy under
    the log-linear rule (Blume 1993, Eq. 2.3): proportional to
    exp(beta x sum over neighbours of G[v, strategy of the neighbour]).
    ``neighbour_counts[w]`` is the number of neighbours on strategy w.  Exact."""
    g = _matrix(payoffs)
    counts = np.asarray(neighbour_counts, np.float64)
    if counts.shape != (g.shape[0],):
        raise ValueError("one neighbour count per strategy is needed")
    u = beta * (g @ counts)
    w = np.exp(u - u.max())
    out: Floats = w / w.sum()
    return out


def matrix_game_potential(payoffs: Any, tol: float = 1e-9) -> tuple[Floats, Floats] | None:
    """The decomposition of Blume 1993, Definition 6.3, or ``None`` if the
    game has no potential.

    A number is added to every column of G so that the column sums are 0
    (this changes no choice probability); the result is written as B + A with
    all elements of row i of A equal to ``a[i]``, the row average.  The game
    has a potential if and only if B is symmetric.  Returns ``(a, B)``.  Every
    two-strategy game has a potential."""
    g = _matrix(payoffs)
    g_hat = g - g.mean(axis=0, keepdims=True)
    a = g_hat.mean(axis=1)
    b = g_hat - a[:, None]
    scale = max(1.0, float(np.abs(g).max()))
    if not np.allclose(b, b.T, atol=tol * scale, rtol=0.0):
        return None
    return a, b


def _potential_or_raise(payoffs: Any) -> tuple[Floats, Floats]:
    parts = matrix_game_potential(payoffs)
    if parts is None:
        raise ValueError("this payoff matrix has no potential (Blume 1993, Definition 6.3), so the "
                         "stationary distribution has no closed form")
    return parts


def logit_stationary_distribution(graph: Any, payoffs: Any, beta: float) -> Floats:
    """Stationary distribution of log-linear revision on a small network, for
    a payoff matrix with a potential: the probability of a configuration is
    proportional to exp(beta x [sum over links of B(strategies at its two
    ends) + sum over nodes of (number of neighbours) x a(strategy)]), with a
    and B from :func:`matrix_game_potential`.

    This is the Gibbs distribution of Blume 1993 (Eqs. 6.1 and 6.3) written
    for a finite network, where it is the only stationary distribution (the
    process satisfies detailed balance with respect to it and can reach every
    configuration).  Exact.  The result has K^N entries; configuration number
    c has node i on strategy (c // K^i) % K.  Refused above 2^20 entries."""
    a, b = _potential_or_raise(payoffs)
    k, n = a.size, int(graph.n_nodes)
    if graph.directed:
        raise ValueError("needs an undirected network")
    if n * math.log(k) > 20 * math.log(2) + 1e-9:
        raise ValueError("too many configurations to list (more than 2^20)")
    conf = (np.arange(k ** n)[:, None] // k ** np.arange(n)[None, :]) % k
    degree = np.diff(graph.indptr)
    score = (a[conf] * degree[None, :]).sum(axis=1)
    src = np.repeat(np.arange(n), degree)
    dst = np.asarray(graph.indices)
    keep = src < dst
    score = score + b[conf[:, src[keep]], conf[:, dst[keep]]].sum(axis=1)
    w = np.exp(beta * (score - score.max()))
    out: Floats = w / w.sum()
    return out


def logit_ring_shares(n: int, payoffs: Any, beta: float) -> Floats:
    """Stationary probability that a given node of a ring of ``n`` nodes plays
    each strategy under log-linear revision, for a payoff matrix with a
    potential.  Computed with the transfer matrix
    T[v, w] = exp(beta (B[v, w] + a[v] + a[w])) of the Gibbs distribution of
    :func:`logit_stationary_distribution`: the probability of strategy v is
    (T^n)[v, v] / trace(T^n).  Exact for any n >= 3."""
    if n < 3:
        raise ValueError("a ring needs at least 3 nodes")
    a, b = _potential_or_raise(payoffs)
    t = np.exp(beta * (b + a[:, None] + a[None, :]))
    t = t / t.max()
    power = np.eye(a.size)
    for _ in range(int(n)):  # renormalise as we go: only ratios matter
        power = power @ t
        power = power / power.max()
    out: Floats = np.diag(power) / np.trace(power)
    return out


def risk_dominant_strategy(payoffs: Any) -> int | None:
    """For a two-strategy coordination game [[w, x], [y, z]] (w > y and
    z > x): the risk-dominant strategy, 0 if w - y > z - x and 1 if
    z - x > w - y; ``None`` if the game is not a coordination game or neither
    dominates.  By Blume 1993, Theorem 5.3, log-linear revision puts every
    player on this strategy with a probability that tends to 1 as beta grows
    (on the lattices of the source)."""
    g = _matrix(payoffs)
    if g.shape != (2, 2):
        raise ValueError("defined for two strategies")
    first, second = g[0, 0] - g[1, 0], g[1, 1] - g[0, 1]
    if first <= 0 or second <= 0 or first == second:
        return None
    return 0 if first > second else 1


# ------------------------------------------------------------- PM-303
def regret_matching_inertia_bound(payoffs: Any, largest_degree: int) -> float:
    """The value the constant mu of regret matching must exceed on a network
    game: (K - 1) x (largest number of neighbours) x (largest payoff
    difference between two strategies against the same strategy of one
    neighbour).  This is the condition of Hart and Mas-Colell 2000, footnote 5
    ('mu > (m - 1) |u(k, s) - u(j, s)| for all j, k and s'), which keeps the
    probability of repeating the last strategy above 0."""
    g = _matrix(payoffs)
    gain = float((g.max(axis=0) - g.min(axis=0)).max())
    return float((g.shape[0] - 1) * float(largest_degree) * gain)


def two_player_regrets(joint: Any, payoffs: Any) -> Floats:
    """Conditional regrets of the two players of a symmetric matrix game for a
    joint distribution of play ``joint[v, w]`` (probability that the first
    player uses v and the second w): an array ``D[player, j, k]`` equal to the
    sum over the profiles in which the player uses j of
    probability x (payoff with k instead of j - payoff with j).

    ``joint`` is a correlated equilibrium exactly when no entry is positive
    (the definition in Sec. 2 of Hart and Mas-Colell 2000), and for the
    frequencies of play up to period t the entries are the D_t(j, k) of their
    Eq. 2.1b (the identity in the proof of the Proposition of Sec. 3)."""
    g = _matrix(payoffs)
    z = np.asarray(joint, np.float64)
    if z.shape != g.shape:
        raise ValueError("joint must be a K x K table")
    k = g.shape[0]
    out = np.zeros((2, k, k))
    for j in range(k):
        for alt in range(k):
            out[0, j, alt] = float(z[j, :] @ (g[alt, :] - g[j, :]))
            out[1, j, alt] = float(z[:, j] @ (g[alt, :] - g[j, :]))
    return out


# ------------------------------------------------------------- PM-272
def learning_observations_needed(prior: float, theta: float) -> int:
    """The smallest value of (successes - failures seen) at which an agent
    with starting belief ``prior`` believes with probability at least 1/2
    that the new action is good, and so takes it: the smallest whole number L
    with prior / (1 - prior) x (theta / (1 - theta))^L >= 1 (Bayes' rule,
    Bala and Goyal, Eq. 2.10, for the two states of their Example 2.1).  0 or
    less means the agent takes the new action at the start."""
    if not 0.0 < prior < 1.0 or not 0.5 < theta < 1.0:
        raise ValueError("need 0 < prior < 1 and 1/2 < theta < 1")
    step = math.log(theta / (1.0 - theta))
    return int(math.ceil(-(math.log(prior) - math.log1p(-prior)) / step - 1e-9))


def learning_ruin_probability(prior: float, theta: float) -> float:
    """Probability that a single agent who observes nobody else ever gives up
    a new action that is in fact good: ((1 - theta) / theta)^m, m being the
    number of failures in excess of successes that brings its belief below
    1/2.  This is the probability that a random walk with steps +1 (probability
    theta) and -1 ever reaches -m (the argument of Bala and Goyal's footnote
    24 and of the remark after their Lemma 4.1).  Exact; 1 if the agent does
    not take the new action at the start."""
    need = learning_observations_needed(prior, theta)
    if need > 0:
        return 1.0
    return ((1.0 - theta) / theta) ** (1 - need)


def learning_abandon_probability(prior: float, theta: float, group: int, periods: int,
                                 truth: str = "better") -> float:
    """Probability that a group of ``group`` agents who all observe each
    other and share the starting belief ``prior`` has given up the new action
    within ``periods`` periods of trials.

    All members see the same outcomes, so they act alike: in every period in
    which they still take the new action the common count (successes -
    failures) moves by 2 X - group, X binomial(group, q), with q = theta if
    the new action is good (``truth`` 'better') and 1 - theta if not; they
    give up for good when the count falls below
    :func:`learning_observations_needed`.  The distribution of the count is
    followed exactly."""
    if group < 1 or periods < 0:
        raise ValueError("need at least one agent and a non-negative number of periods")
    if truth not in ("better", "worse"):
        raise ValueError("truth must be 'better' or 'worse'")
    need = learning_observations_needed(prior, theta)
    if need > 0:
        return 1.0
    q = theta if truth == "better" else 1.0 - theta
    jump = stats.binom.pmf(np.arange(group + 1), group, q)  # X successes: count moves 2X - group
    alive = {0: 1.0}
    gone = 0.0
    for _ in range(int(periods)):
        nxt: dict[int, float] = {}
        for count, p in alive.items():
            for x in range(group + 1):
                c = count + 2 * x - group
                if c < need:
                    gone += p * float(jump[x])
                else:
                    nxt[c] = nxt.get(c, 0.0) + p * float(jump[x])
        alive = nxt
    return gone
