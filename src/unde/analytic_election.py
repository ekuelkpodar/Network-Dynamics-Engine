"""Results of Chang and Roberts, 'An improved algorithm for decentralized
extrema-finding in circular configurations of processes', CACM 22(5),
281-283 (1979), for PM-528 (chang-roberts rule)."""

from __future__ import annotations

from math import comb

__all__ = ["cr_best_passes", "cr_expected_passes", "cr_pass_probability", "cr_worst_passes"]


def cr_pass_probability(i: int, k: int, n: int) -> float:
    """P(i, k): chance that message i (of 1..n, i < n) is passed exactly k
    times on a random ring: its k - 1 clockwise neighbours are below i and
    the k-th is above."""
    if not 1 <= i < n or not 1 <= k <= n - 1:
        return 0.0
    return comb(i - 1, k - 1) / comb(n - 1, k - 1) * (n - i) / (n - k)


def cr_expected_passes(n: int) -> float:
    """E(k) = n + sum_{k=1}^{n-1} n / (k + 1) = n H_n: mean number of message
    passes when every process starts (O(n log n))."""
    return n + sum(n / (k + 1) for k in range(1, n))


def cr_best_passes(n: int) -> int:
    """Processes increasing clockwise: 2n - 1 passes."""
    return 2 * n - 1


def cr_worst_passes(n: int) -> int:
    """Processes decreasing clockwise: n (n + 1) / 2 passes."""
    return n * (n + 1) // 2
