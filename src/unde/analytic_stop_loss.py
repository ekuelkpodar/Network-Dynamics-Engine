"""Results for stop-loss price cascades (C. L. Osler, 'Stop-loss orders and
price cascades in currency markets', Federal Reserve Bank of New York Staff
Report No. 150 (June 2002); J. Int. Money Finance 24, 219-241 (2005);
PM-480).

Prices are counted in points (the last quoted digit); ``kl`` is the two-digit
ending of a price, 0 to 99.  Sec. I.A gives the clustering of orders by
ending: almost 10% at 00, about 3% at each other ending in 0 and about 2% at
each ending in 5; executed stop-loss buy orders cluster just above round
numbers (14.3% at endings 01-10 against 6.9% at 90-99) and less at 00
(3.8%, against 9.9% for take-profit orders); stop-loss sells mirror them.
The Appendix gives the expected net price-contingent order flow at an
ending kl, E[SL_b(kl) - TP_s(kl)] = (s_b(kl) rho - t_s(kl)) V, with rho the
value of executed stop-loss buys over that of take-profit sells (72%).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["osler_crossing_moves", "osler_kurtosis", "osler_net_flow", "osler_shares"]

_KL = np.arange(100)


def _base() -> NDArray[np.float64]:
    w = np.full(100, 0.43 / 80)
    w[_KL % 10 == 0] = 0.03
    w[0] = 0.10
    w[_KL % 10 == 5] = 0.02
    return w


def osler_shares(kind: str = "take-profit", clustering: str = "source") -> NDArray[np.float64]:
    """Share of orders at each ending kl = 0..99 for ``take-profit`` (either
    side), ``stop-loss-buy`` or ``stop-loss-sell`` orders; ``uniform``
    clustering spreads every kind evenly."""
    if clustering == "uniform":
        return np.full(100, 0.01)
    if clustering != "source":
        raise ValueError("clustering is 'source' or 'uniform'")
    base = _base()
    if kind == "take-profit":
        return base / base.sum()
    if kind not in ("stop-loss-buy", "stop-loss-sell"):
        raise ValueError("kind is take-profit, stop-loss-buy or stop-loss-sell")
    above = (_KL >= 1) & (_KL <= 10)
    below = _KL >= 90
    rest = ~above & ~below & (_KL != 0)
    s = np.zeros(100)
    s[0] = 0.038
    s[above] = 0.143 * base[above] / base[above].sum()
    s[below] = 0.069 * base[below] / base[below].sum()
    s[rest] = (1 - 0.038 - 0.143 - 0.069) * base[rest] / base[rest].sum()
    if kind == "stop-loss-sell":
        s = s[(-_KL) % 100]  # an ending kl below a round number mirrors 100 - kl above it
    return s


def osler_net_flow(rho: float = 0.72, value: float = 1.0, clustering: str = "source") -> NDArray[np.float64]:
    """The Appendix: expected net price-contingent buying (stop-loss buys less
    take-profit sells) set off when a rising rate reaches each ending kl."""
    return (osler_shares("stop-loss-buy", clustering) * rho - osler_shares("take-profit", clustering)) * value


def osler_crossing_moves(price: ArrayLike, levels: Sequence[int] | NDArray[np.int64],
                         horizon: int = 15) -> tuple[float, float, int, int]:
    """Sec. II on a price path (one value per minute): every minute t at which
    the rate reaches one of ``levels`` (it lies between the prices of t-1 and
    t, and differs from the price of t-1) is an episode.  The rate crosses the
    level if it is beyond it ``horizon`` minutes later, otherwise it reverses.
    Returns the mean signed move from minute t to t + horizon over crossing
    episodes (positive: onward in the direction of approach), the reversal
    frequency, and the numbers of crossing and reversing episodes."""
    p = np.asarray(price, np.float64)
    lv = np.sort(np.asarray(levels, np.float64))
    moves: list[float] = []
    reversed_ = 0
    for t in range(1, len(p) - horizon):
        a, b = p[t - 1], p[t]
        if a == b:
            continue
        d = 1.0 if b > a else -1.0
        lo, hi = (a, b) if d > 0 else (b, a)
        lo_i = np.searchsorted(lv, lo, side="right" if d > 0 else "left")
        hi_i = np.searchsorted(lv, hi, side="right" if d > 0 else "left")
        for level in lv[lo_i:hi_i]:
            later = p[t + horizon]
            if (later - level) * d > 0:
                moves.append(float((later - b) * d))
            else:
                reversed_ += 1
    n_cross = len(moves)
    total = n_cross + reversed_
    return (float(np.mean(moves)) if moves else float("nan"),
            reversed_ / total if total else float("nan"), n_cross, reversed_)


def osler_kurtosis(price: ArrayLike, lag: int = 1) -> float:
    """Kurtosis of price changes over ``lag`` minutes (3 for a normal law)."""
    r = np.diff(np.asarray(price, np.float64)[::lag])
    r = r - r.mean()
    v = float((r**2).mean())
    return float((r**4).mean() / v**2) if v > 0 else float("nan")
