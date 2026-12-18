"""Value iteration for a Markovian decision process (R. Bellman, 'A
Markovian decision process', J. Math. Mech. 6 (1957); results for PM-494).

States i = 1..M; in state i decision q earns b_i(q) and moves to state j with
probability a_ij(q).  Eq. (1.1): f_N(i) = max_q [b_i(q) + sum_j a_ij(q)
f_(N-1)(j)], f_0(i) = c_i.  The Theorem of Sec. 2: f_N(i) ~ N r, with r the
largest long-run average reward of a fixed choice of decisions (Eq. 2.4);
Sec. 4: r + x_i = max_q [b_i(q) + sum_j a_ij(q) x_j]; Sec. 5: |f_N(i) - N r
- x_i| stays bounded.

Here ``b`` has shape (M, K) and ``a`` shape (K, M, M): a[q, i, :] is row i
of A(q).  A policy picks one decision per state.
"""

from __future__ import annotations

import itertools

import numpy as np
from numpy.typing import NDArray

__all__ = ["vi_best_gain", "vi_iterate", "vi_policy_gain", "vi_step"]

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


def vi_step(b: Floats, a: Floats, f: Floats) -> tuple[Floats, Ints]:
    """One step of Eq. (1.1): the new values and the maximising decisions."""
    cand = b + np.einsum("qij,j->iq", a, f)
    best = np.argmax(cand, axis=1)
    out: Floats = cand[np.arange(len(f)), best]
    return out, best.astype(np.int64)


def vi_iterate(b: Floats, a: Floats, c: Floats, n: int) -> list[Floats]:
    """f_0 = c, f_1, ..., f_n."""
    out = [np.asarray(c, np.float64)]
    for _ in range(n):
        out.append(vi_step(b, a, out[-1])[0])
    return out


def vi_policy_gain(b: Floats, a: Floats, policy: Ints) -> tuple[float, Floats]:
    """(r, x) of a fixed choice of decisions: r = lim (b + A b + ... +
    A^(N-1) b) / N (one value for an interlinked chain, Sec. 3) and x with
    r 1 + x = b + A x (Eq. 3.3), fixed by x_1 = 0."""
    m = len(policy)
    idx = np.arange(m)
    p = a[policy, idx, :]
    bb = b[idx, policy]
    # unknowns (r, x_2..x_M): r + x_i - sum_j p_ij x_j = b_i, with x_1 = 0
    lhs = np.zeros((m, m))
    lhs[:, 0] = 1.0
    lhs[:, 1:] = np.eye(m)[:, 1:] - p[:, 1:]
    sol = np.linalg.solve(lhs, bb)
    x = np.concatenate([[0.0], sol[1:]])
    return float(sol[0]), x


def vi_best_gain(b: Floats, a: Floats) -> tuple[float, Floats, Ints]:
    """Eq. (2.4): the largest gain over all fixed choices of decisions (all
    K^M of them, so for small problems), with its x and its decisions."""
    m, k = b.shape
    best: tuple[float, Floats, Ints] | None = None
    for choice in itertools.product(range(k), repeat=m):
        pol = np.asarray(choice, np.int64)
        r, x = vi_policy_gain(b, a, pol)
        if best is None or r > best[0] + 1e-12:
            best = (r, x, pol)
    assert best is not None
    return best
