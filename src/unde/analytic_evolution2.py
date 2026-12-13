"""Exact results for selection on graphs (PM-057), indirect reciprocity by
image scoring (PM-274) and the dynamics of grammar learning, a
replicator-mutator equation (PM-054).  The functions are re-exported by
:mod:`unde.analytic`.

Sources: Lieberman, Hauert and Nowak, 'Evolutionary dynamics on graphs',
Nature 433, 312 (2005), read as the authors' manuscript with its
supplementary notes; Nowak and Sigmund, 'Evolution of indirect reciprocity by
image scoring', Nature 393, 573 (1998), read as the first part of IIASA
Interim Report IR-98-040; Nowak, Komarova and Niyogi, 'Evolution of universal
grammar', Science 291, 114 (2001).  Each function names the equation it
implements and the condition under which it holds; a function that is not in
its source says so.  All work on dense arrays and are meant for small cases.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

Floats = NDArray[np.float64]

__all__ = [
    "amplification_factor", "amplified_fixation_probability", "batch_learner_accuracy",
    "coherence_thresholds", "grammar_learning_rate", "graph_fixation_probability",
    "graph_root_count", "graph_temperatures", "image_discriminator_advantage",
    "image_minimum_rounds", "image_score_cooperation_limit", "image_score_round",
    "memoryless_learner_accuracy", "memoryless_learning_matrix", "moran_fixation_probability",
    "one_grammar_equilibria", "one_grammar_share", "sentences_for_coherence",
    "star_fixation_probability", "symmetric_stability_accuracy", "uniform_learning_matrix",
]

#: most vertices for which the full chain over all arrangements is solved
MOST_VERTICES_EXACT = 14


# ------------------------------------------------------------- PM-057
def moran_fixation_probability(fitness: float, size: int, start: int = 1) -> float:
    """Probability that ``start`` mutants of relative fitness r take over a
    population of ``size`` individuals in the Moran process:
    (1 - r^-start) / (1 - r^-size) (Lieberman et al., Eq. 1 for start = 1 and
    Definition 1 of the supplementary notes in general); start / size when
    r = 1.  Exact for the well-mixed population and, by the circulation
    theorem, for every graph whose vertices all have equal weight going out
    and coming in."""
    if not fitness > 0.0 or size < 1 or not 0 <= start <= size:
        raise ValueError("needs fitness > 0 and 0 <= start <= size")
    if start == 0:
        return 0.0
    if abs(fitness - 1.0) < 1e-12:
        return start / size
    log_r = math.log(fitness)
    return float(math.expm1(-start * log_r) / math.expm1(-size * log_r))


def amplified_fixation_probability(fitness: float, size: int, factor: float) -> float:
    """(1 - r^-K) / (1 - r^-(K N)) (Lieberman et al., Eq. 2): the fixation
    probability of one mutant when the structure turns the fitness r into
    r^K.  The source states it for the star (K = 2) and for the super-star of
    parameter K, both in the limit of a large population."""
    if not fitness > 0.0 or size < 1 or not factor > 0.0:
        raise ValueError("needs fitness > 0, size >= 1 and factor > 0")
    if abs(fitness - 1.0) < 1e-12:
        return 1.0 / size
    log_r = math.log(fitness)
    return float(math.expm1(-factor * log_r) / math.expm1(-factor * size * log_r))


def amplification_factor(probability: float, fitness: float, size: int) -> float:
    """The K for which ``probability`` = (1 - r^-K) / (1 - r^-(K N)): the
    amplification factor of a graph (supplementary notes, after Theorem 3).
    Needs r different from 1 and a probability strictly between 0 and 1; found
    by bisection."""
    if not 0.0 < probability < 1.0 or not fitness > 0.0 or abs(fitness - 1.0) < 1e-12 or size < 2:
        raise ValueError("needs 0 < probability < 1, fitness > 0 and not 1, size >= 2")
    # the fixation probability rises with K when r > 1 and falls with K when r < 1
    rising = fitness > 1.0
    lo, hi = 1e-9, 1.0
    while (amplified_fixation_probability(fitness, size, hi) < probability) == rising:
        hi *= 2.0
        if hi > 1e9:
            raise ValueError("no finite amplification factor gives this probability")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if (amplified_fixation_probability(fitness, size, mid) < probability) == rising:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _weights(weights: Any) -> Floats:
    w = np.array(weights, np.float64)
    if w.ndim != 2 or w.shape[0] != w.shape[1] or w.shape[0] < 1:
        raise ValueError("needs a square matrix of weights")
    if np.any(w < 0.0) or not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite and not negative")
    np.fill_diagonal(w, 0.0)
    return w


def _placement(w: Floats, update: str) -> tuple[Floats, Floats]:
    """How often a vertex is chosen (relative, before fitness) and where its
    offspring goes: (selection weight per vertex, row-stochastic matrix)."""
    if update not in ("vertex", "edge"):
        raise ValueError("update must be 'vertex' or 'edge'")
    out = w.sum(axis=1)
    share = np.divide(w, out[:, None], out=np.zeros_like(w), where=out[:, None] > 0.0)
    chosen = np.ones(w.shape[0]) if update == "vertex" else out
    return chosen, share


def graph_temperatures(weights: Any, update: str = "vertex") -> Floats:
    """The temperature of every vertex: the sum of the weights of the edges
    that enter it, T_j = sum_i w_ij (Lieberman et al., main text).  With
    ``update='vertex'`` every row of weights is first scaled to add up to 1
    (the source's stochastic matrix W); with ``'edge'`` the weights are used
    as given.  All temperatures equal (and, for ``'edge'``, equal to the
    weight leaving each vertex) is the condition of the isothermal and
    circulation theorems."""
    w = _weights(weights)
    if update == "edge":
        return np.asarray(w.sum(axis=0))
    _, share = _placement(w, "vertex")
    return np.asarray(share.sum(axis=0))


def graph_root_count(weights: Any) -> int:
    """Number of groups of vertices that nothing outside them can replace:
    strongly connected parts of the graph without an edge coming in from
    another part.  A single vertex without incoming edges is the source's
    'root'.  With two or more, a single mutant can never take over the whole
    graph (Lieberman et al., main text: 'If a graph has more than one root,
    then the probability of fixation is always zero')."""
    w = _weights(weights)
    n = w.shape[0]
    n_parts, label = connected_components((w > 0.0).astype(np.int8), directed=True, connection="strong")
    fed = np.zeros(n_parts, bool)
    src, dst = np.nonzero(w > 0.0)
    crossing = label[src] != label[dst]
    fed[label[dst[crossing]]] = True
    return int(n_parts - np.count_nonzero(fed)) if n else 0


def graph_fixation_probability(weights: Any, fitness: float, update: str = "vertex",
                               per_vertex: bool = False) -> Any:
    """Exact probability that one mutant of relative fitness r, placed on a
    vertex chosen uniformly at random, takes over the graph (Lieberman et
    al.), from the Markov chain over all 2^N arrangements of mutants
    (supplementary notes, 'Evolution on graphs is a Markov process').

    ``weights[i][j]`` is the weight of the edge from i to j.  ``update``:
    ``'vertex'``, an individual is chosen with probability proportional to
    its fitness and its offspring replaces an out-neighbour chosen in
    proportion to the edge weights; ``'edge'``, an edge is chosen with
    probability proportional to its weight times the fitness of the
    individual at its tail.  With ``per_vertex`` the probabilities for each
    starting vertex are returned instead of their mean.  At most
    ``MOST_VERTICES_EXACT`` vertices."""
    w = _weights(weights)
    n = w.shape[0]
    if n > MOST_VERTICES_EXACT:
        raise ValueError(f"the exact chain is solved for at most {MOST_VERTICES_EXACT} vertices")
    if not fitness > 0.0:
        raise ValueError("fitness must be greater than 0")
    if n == 1:
        return np.ones(1) if per_vertex else 1.0
    if graph_root_count(w) > 1:
        return np.zeros(n) if per_vertex else 0.0
    chosen, share = _placement(w, update)
    flow = chosen[:, None] * share  # rate at which i replaces j, before fitness
    n_states = 1 << n
    states = np.arange(n_states)
    member = ((states[:, None] >> np.arange(n)[None, :]) & 1).astype(np.float64)
    into = member @ flow            # into[s, j]: flow into j from the mutants of s
    from_rest = (1.0 - member) @ flow
    total = member @ chosen * fitness + (1.0 - member) @ chosen
    rows: list[NDArray[np.int64]] = []
    cols: list[NDArray[np.int64]] = []
    vals: list[NDArray[np.float64]] = []
    rhs = np.zeros(n_states)
    leaving = np.zeros(n_states)
    for j in range(n):
        bit = 1 << j
        has = member[:, j] > 0.0
        gain = np.where(~has, fitness * into[:, j], 0.0) / total
        loss = np.where(has, from_rest[:, j], 0.0) / total
        rows.extend((states, states))
        cols.extend((states | bit, states & ~bit))
        vals.extend((gain, loss))
        leaving += gain + loss
    matrix = sp.csr_array((-np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n_states, n_states))
    system = (matrix + sp.diags_array(leaving)).tolil()
    for fixed, value in ((0, 0.0), (n_states - 1, 1.0)):
        system.rows[fixed], system.data[fixed] = [fixed], [1.0]
        rhs[fixed] = value
    solution = np.asarray(spsolve(sp.csc_array(system), rhs), np.float64)
    single = solution[1 << np.arange(n)]
    return single if per_vertex else float(single.mean())


def star_fixation_probability(fitness: float, size: int) -> float:
    """Exact probability that one mutant of fitness r placed uniformly at
    random takes over a star of ``size`` vertices (one centre joined to
    size - 1 leaves, vertex update): the chain over (type of the centre,
    number of mutant leaves) solved numerically.  Not in the source, which
    gives the large-population limit (1 - r^-2) / (1 - r^-(2N)) only."""
    if size < 3 or not fitness > 0.0:
        raise ValueError("needs at least three vertices and fitness > 0")
    leaves = size - 1
    r = fitness

    def index(centre: int, mutants: int) -> int:
        return centre * (leaves + 1) + mutants

    n_states = 2 * (leaves + 1)
    matrix = sp.lil_array((n_states, n_states))
    rhs = np.zeros(n_states)
    for centre in (0, 1):
        for i in range(leaves + 1):
            row = index(centre, i)
            if (centre, i) == (0, 0):
                matrix[row, row] = 1.0
                continue
            if (centre, i) == (1, leaves):
                matrix[row, row], rhs[row] = 1.0, 1.0
                continue
            total = r * (i + centre) + (leaves - i) + (1 - centre)
            # the centre reproduces onto a leaf chosen uniformly; a leaf reproduces onto the centre
            if centre == 1:
                up = r / total * (leaves - i) / leaves         # a resident leaf becomes a mutant
                flip = (leaves - i) / total                    # a resident leaf replaces the centre
                matrix[row, index(1, i + 1)] = -up
                matrix[row, index(0, i)] = -flip
            else:
                down = 1.0 / total * i / leaves                # a mutant leaf becomes a resident
                flip = r * i / total                           # a mutant leaf replaces the centre
                matrix[row, index(0, i - 1)] = -down
                matrix[row, index(1, i)] = -flip
                up = down
            matrix[row, row] = up + flip
    solution = np.asarray(spsolve(sp.csc_array(matrix), rhs), np.float64)
    return float((solution[index(1, 0)] + leaves * solution[index(0, 1)]) / size)


# ------------------------------------------------------------- PM-274
def image_discriminator_advantage(discriminators: float, known: float, another_round: float,
                                  benefit: float, cost: float) -> float:
    """Payoff of a discriminator minus that of a defector, D_i - D_e, in the
    two-score model of the Methods (Nowak and Sigmund 1998, 'Defectors and
    discriminators'): a share x of discriminators, who help a recipient whose
    last act as a donor was to help (or whose score they do not know) and
    know a recipient's score with probability q; a further round follows with
    probability w.

    2 (D_i - D_e) = (1 - q) (b q x - c) / [(1 - w)(1 - q x)]
                    + 2 q [(b - c)(1 - x) / ((1 - q x)(2 - w - w q x)) - b / (2 - w)].
    """
    x, q, w = discriminators, known, another_round
    if not (0.0 <= x <= 1.0 and 0.0 <= q <= 1.0 and 0.0 <= w < 1.0):
        raise ValueError("needs 0 <= x <= 1, 0 <= q <= 1 and 0 <= w < 1")
    if q * x >= 1.0:
        # the limit q x -> 1 of the expression above
        return 0.5 * (benefit - cost) / (1.0 - w) - benefit / (2.0 - w)
    first = (1.0 - q) * (benefit * q * x - cost) / ((1.0 - w) * (1.0 - q * x))
    second = 2.0 * q * ((benefit - cost) * (1.0 - x) / ((1.0 - q * x) * (2.0 - w - w * q * x))
                        - benefit / (2.0 - w))
    return 0.5 * (first + second)


def image_minimum_rounds(benefit: float, cost: float, known: float = 1.0) -> float:
    """Fewest rounds per generation, on average, for which a population of
    discriminators resists defectors: 1 / (1 - w) > (b q + c) / (b q - c)
    (Nowak and Sigmund 1998, Methods).  Infinite unless q > c / b, the
    source's condition that the probability of knowing a co-player's image
    exceeds the cost-to-benefit ratio."""
    if not (benefit > 0.0 and cost >= 0.0 and 0.0 <= known <= 1.0):
        raise ValueError("needs benefit > 0, cost >= 0 and 0 <= known <= 1")
    if benefit * known <= cost:
        return math.inf
    return (benefit * known + cost) / (benefit * known - cost)


def image_score_round(shares: Any, lowest: int) -> Floats:
    """One round of the model in which everybody uses k = 0 (Nowak and
    Sigmund 1998, Methods, 'A universal constant of nature'): half the
    players are donors; a donor meets a recipient of score >= 0 with
    probability phi and then gains a point, otherwise loses one.

    x'_i = [x_i + x_(i-1) phi + x_(i+1) (1 - phi)] / 2,  phi = sum_(i >= 0) x_i.

    ``shares[j]`` is the share of players with score ``lowest + j``; the
    result has one more entry at each end (scores lowest - 1 to highest + 1)."""
    x = np.asarray(shares, np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("needs the shares of consecutive scores")
    scores = lowest + np.arange(x.size)
    phi = float(x[scores >= 0].sum())
    new = np.zeros(x.size + 2)
    new[1:-1] = 0.5 * x
    new[2:] += 0.5 * phi * x
    new[:-2] += 0.5 * (1.0 - phi) * x
    return new


def _all_help(share_below: float, high: int, rounds: int, reach: int) -> bool:
    """Whether a population with ``share_below`` at score -1 and the rest at
    score ``high`` ends with everybody helping (scores followed from -reach
    to reach)."""
    x = np.zeros(2 * reach + 1)
    x[reach - 1] = share_below
    x[reach + high] = 1.0 - share_below
    for _ in range(rounds):
        phi = float(x[reach:].sum())
        if phi > 1.0 - 1e-13:
            return True
        if phi < 1e-13:
            return False
        new = 0.5 * x
        new[1:] += 0.5 * phi * x[:-1]
        new[:-1] += 0.5 * (1.0 - phi) * x[1:]
        x = new
    raise ValueError("undecided within the given number of rounds")


def image_score_cooperation_limit(high: int = 200, rounds: int = 200_000, reach: int = 4000) -> float:
    """The largest share of players that can start with a score below 0 when
    everybody uses k = 0 and the population is still to end with everybody
    helping (Nowak and Sigmund 1998, Methods: 'Numerical simulations show
    that this number is 0.7380294688360...').

    The source does not give the initial scores.  Its number is reproduced
    here with that share starting at score -1 and all others at the score
    ``high``, far above 0 (other starts give other numbers: 1/2 when the
    others start at 0).  Found by bisection on the iteration of
    :func:`image_score_round`."""
    if high < 0 or high >= reach:
        raise ValueError("needs 0 <= high < reach")
    lo, hi = 0.5, 1.0
    for _ in range(46):
        mid = 0.5 * (lo + hi)
        if _all_help(mid, high, rounds, reach):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ------------------------------------------------------------- PM-054
def _compatibility(a: Any) -> Floats:
    m = np.asarray(a, np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] < 2:
        raise ValueError("needs the square matrix a_ij of at least two grammars")
    return m


def grammar_learning_rate(shares: Any, compatibility: Any, learning: Any) -> Floats:
    """The right-hand side of the equation of grammar learning (Nowak,
    Komarova and Niyogi 2001, Eq. 1):

    dx_i/dt = sum_j x_j f_j Q_ji - phi x_i,  f_i = sum_j x_j F_ij,
    F_ij = (a_ij + a_ji) / 2,  phi = sum_i x_i f_i.

    ``compatibility`` is the matrix a and ``learning`` the matrix Q
    (Q[i][j]: probability that a child of a parent with grammar i ends up
    with grammar j)."""
    a = _compatibility(compatibility)
    q = np.asarray(learning, np.float64)
    x = np.asarray(shares, np.float64)
    if q.shape != a.shape or x.shape != (a.shape[0],):
        raise ValueError("shares, compatibility and learning do not fit together")
    f = 0.5 * (a + a.T) @ x
    out: Floats = (x * f) @ q - float(x @ f) * x
    return out


def uniform_learning_matrix(grammars: int, accuracy: float) -> Floats:
    """Q_ii = q and Q_ij = (1 - q) / (n - 1) (Nowak et al. 2001, the case in
    which all grammars are equally far from each other)."""
    if grammars < 2 or not 0.0 <= accuracy <= 1.0:
        raise ValueError("needs at least two grammars and an accuracy in [0, 1]")
    q = np.full((grammars, grammars), (1.0 - accuracy) / (grammars - 1))
    np.fill_diagonal(q, accuracy)
    return q


def memoryless_learning_matrix(compatibility: Any, sentences: int) -> Floats:
    """The matrix Q of the memoryless learner (Nowak et al. 2001): the learner
    starts with a hypothesis chosen uniformly among the n grammars; the
    teacher, who uses G_k, says ``sentences`` sentences; a sentence is
    consistent with the learner's hypothesis G_i with probability a_ki, and
    when it is not the learner 'picks at random a different hypothesis'.
    Q[k][j] is the probability of ending with G_j.  Exact for this chain."""
    a = _compatibility(compatibility)
    n = a.shape[0]
    if sentences < 0 or sentences != int(sentences):
        raise ValueError("the number of sentences must be a whole number that is not negative")
    jump = (1.0 - a) / (n - 1)  # jump[k, i]: from hypothesis i to each other one, teacher k
    q = np.full((n, n), 1.0 / n)
    if sentences <= 50 * n:
        # one sentence at a time: a jump from any hypothesis lands on every other one alike
        for _ in range(int(sentences)):
            leaving = q * jump
            q = q * a - leaving + leaving.sum(axis=1)[:, None]
        return q
    for k in range(n):
        step = np.repeat(jump[k][:, None], n, axis=1)
        np.fill_diagonal(step, a[k])
        q[k] = np.full(n, 1.0 / n) @ np.linalg.matrix_power(step, int(sentences))
    return q


def memoryless_learner_accuracy(a: float, grammars: int, sentences: float) -> float:
    """q = 1 - [1 - (1 - a)/n]^b: the probability that a memoryless learner
    ends with the teacher's grammar after b sentences when a_ij = a for all
    i != j (Nowak et al. 2001, stated for n >> 1).  The exact value for any n
    is the diagonal of :func:`memoryless_learning_matrix`."""
    if grammars < 2 or not 0.0 <= a <= 1.0 or sentences < 0:
        raise ValueError("needs at least two grammars, 0 <= a <= 1 and sentences >= 0")
    return float(1.0 - (1.0 - (1.0 - a) / grammars) ** sentences)


def batch_learner_accuracy(a: float, grammars: int, sentences: float) -> float:
    """q = [1 - (1 - a^b)^n] / (n a^b): the probability that a batch learner,
    who memorises b sentences and picks the grammar most consistent with all
    of them, ends with the teacher's grammar when a_ij = a for all i != j
    (Nowak et al. 2001, 'in a generic case')."""
    if grammars < 2 or not 0.0 <= a <= 1.0 or sentences < 0:
        raise ValueError("needs at least two grammars, 0 <= a <= 1 and sentences >= 0")
    e = a ** sentences  # chance that one wrong grammar fits all sentences
    if e <= 0.0:
        return 1.0
    if e >= 1.0:
        return 1.0 / grammars
    return float(-math.expm1(grammars * math.log1p(-e)) / (grammars * e))


def coherence_thresholds(a: float, grammars: int) -> tuple[float, float]:
    """(q1, q2) of Nowak et al. 2001 for a_ij = a (i != j) and Q_ii = q:
    solutions with one dominant grammar exist and are stable for q > q1, and
    the solution with all grammars equally frequent loses its stability at
    q2.  For n >> 1/a the source gives q1 = 2 sqrt(a) / (1 + sqrt(a)) and
    q2 = 1 - (1 - a)/(n a); 'if instead 1/a > n >> 1', q1 = 2/sqrt(n) and
    q2 = 1/2.  The first pair is returned when n a >= 1, the second
    otherwise.  Both are limits of large n: see
    :func:`one_grammar_equilibria` and :func:`symmetric_stability_accuracy`
    for a given n."""
    if grammars < 2 or not 0.0 <= a < 1.0:
        raise ValueError("needs at least two grammars and 0 <= a < 1")
    if grammars * a >= 1.0:
        root = math.sqrt(a)
        return 2.0 * root / (1.0 + root), 1.0 - (1.0 - a) / (grammars * a)
    return 2.0 / math.sqrt(grammars), 0.5


def one_grammar_share(accuracy: float, a: float) -> tuple[float, float] | None:
    """X = (q/2)(1 -+ sqrt(D)), D = 1 - 4 [(1 - q)/q^2] [a/(1 - a)]: the share
    of the dominant grammar on the unstable and on the stable branch of the
    one-grammar solutions, for n >> 1 (Nowak et al. 2001, caption of Fig. 1).
    ``None`` when D < 0: no such solution."""
    if not 0.0 < accuracy <= 1.0 or not 0.0 <= a < 1.0:
        raise ValueError("needs 0 < accuracy <= 1 and 0 <= a < 1")
    d = 1.0 - 4.0 * (1.0 - accuracy) / accuracy ** 2 * a / (1.0 - a)
    if d < 0.0:
        return None
    root = math.sqrt(d)
    return 0.5 * accuracy * (1.0 - root), 0.5 * accuracy * (1.0 + root)


def one_grammar_equilibria(accuracy: float, a: float, grammars: int) -> list[float]:
    """Every share X in (0, 1], other than 1/n, at which x_1 = X and
    x_j = (1 - X)/(n - 1) for the others is an equilibrium of Eq. 1 of Nowak
    et al. 2001 with a_ij = a and Q_ii = q, for the given finite n, in rising
    order.  Not in the source (which gives the limit of large n, see
    :func:`one_grammar_share`): the roots of the cubic that Eq. 1 becomes on
    such states."""
    n = grammars
    if n < 2 or not 0.0 <= accuracy <= 1.0 or not 0.0 <= a <= 1.0:
        raise ValueError("needs at least two grammars, 0 <= accuracy <= 1 and 0 <= a <= 1")
    poly = np.polynomial.Polynomial
    big = poly([0.0, 1.0])                         # X
    small = poly([1.0, -1.0]) / (n - 1)            # (1 - X) / (n - 1)
    f_big = a + (1.0 - a) * big
    f_small = a + (1.0 - a) * small
    phi = big * f_big + (n - 1) * small * f_small
    u = (1.0 - accuracy) / (n - 1)
    rate = accuracy * big * f_big + u * (n - 1) * small * f_small - phi * big
    roots = rate.roots()
    real = roots[np.abs(roots.imag) < 1e-9].real
    keep = [float(x) for x in real if 1e-12 < x <= 1.0 + 1e-12 and abs(x - 1.0 / n) > 1e-9]
    return sorted(min(x, 1.0) for x in keep)


def symmetric_stability_accuracy(a: float, grammars: int) -> float:
    """The accuracy q above which the state with all n grammars equally
    frequent is unstable, for a_ij = a and Q_ii = q, at the given finite n:
    q = [1 + (n - 1) R] / n with R = (a + (1 - a)/n) / (a + 2 (1 - a)/n).
    Not in the source, which gives its limit for n >> 1/a, 1 - (1 - a)/(n a):
    obtained by linearising Eq. 1 at x_i = 1/n."""
    n = grammars
    if n < 2 or not 0.0 <= a <= 1.0:
        raise ValueError("needs at least two grammars and 0 <= a <= 1")
    ratio = (a + (1.0 - a) / n) / (a + 2.0 * (1.0 - a) / n)
    return (1.0 + (n - 1) * ratio) / n


def sentences_for_coherence(a: float, grammars: int, learner: str) -> float:
    """Fewest sample sentences b for a coherent grammar (Nowak et al. 2001):
    for the memoryless learner b > C1 n with
    C1 = [1/(1 - a)] log[(1 + sqrt(a))/(1 - sqrt(a))] (Eq. 2); for the batch
    learner b > C2 log n with C2 = 1/log(1/a) (Eq. 3).  Both for n >> 1/a."""
    if grammars < 2 or not 0.0 < a < 1.0:
        raise ValueError("needs at least two grammars and 0 < a < 1")
    if learner == "memoryless":
        root = math.sqrt(a)
        return grammars / (1.0 - a) * math.log((1.0 + root) / (1.0 - root))
    if learner == "batch":
        return math.log(grammars) / math.log(1.0 / a)
    raise ValueError("learner must be 'memoryless' or 'batch'")
