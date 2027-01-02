"""C5 spatial event data: region and time hold-out, independent against clustered counts.

Events are rows (x, y, t) in a table. :func:`count_table` bins them by grid region and time
block. The two candidate count models are fitted on the *training* cells only - every region
except the held-out one, in every time block except the held-out one - and scored by the
log-likelihood of the held-out cell counts:

* ``poisson``: independent events, counts Poisson with a mean per region (from training
  blocks) times a per-block factor (from training regions);
* ``negbin``: the same means with a negative binomial dispersion estimated by moments on
  the training cells, the simplest clustered alternative.

A map of events alone cannot establish excitation or contagion; this comparison only says
whether counts are over-dispersed relative to independence on data not used for fitting.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import stats

Arr = NDArray[np.float64]


def count_table(events: Arr, nx: int, ny: int, n_blocks: int, extent: tuple[float, float, float]) -> NDArray[np.int64]:
    """Counts with shape (n_regions, n_blocks); ``extent`` = (width, height, duration)."""
    e = np.asarray(events, dtype=np.float64)
    if e.ndim != 2 or e.shape[1] != 3:
        raise ValueError("events must be an (n, 3) table of x, y, t")
    w, h, T = extent
    if np.any(~np.isfinite(e)):
        raise ValueError("events have missing coordinates or times")
    ix = np.clip((e[:, 0] / w * nx).astype(int), 0, nx - 1)
    iy = np.clip((e[:, 1] / h * ny).astype(int), 0, ny - 1)
    ib = np.clip((e[:, 2] / T * n_blocks).astype(int), 0, n_blocks - 1)
    out = np.zeros((nx * ny, n_blocks), dtype=np.int64)
    np.add.at(out, (ix * ny + iy, ib), 1)
    return out


def poisson_events(rate: float, extent: tuple[float, float, float], rng: np.random.Generator) -> Arr:
    w, h, T = extent
    n = rng.poisson(rate * w * h * T)
    return np.column_stack([rng.uniform(0, w, n), rng.uniform(0, h, n), rng.uniform(0, T, n)])


def clustered_events(parent_rate: float, mean_children: float, spread: float, time_spread: float,
                     extent: tuple[float, float, float], rng: np.random.Generator) -> Arr:
    """Neyman-Scott style clusters: Poisson parents, Poisson children near each parent."""
    w, h, T = extent
    parents = poisson_events(parent_rate, extent, rng)
    rows = []
    for px, py, pt in parents:
        k = rng.poisson(mean_children)
        rows.append(np.column_stack([np.mod(px + rng.normal(0, spread, k), w), np.mod(py + rng.normal(0, spread, k), h),
                                     np.mod(pt + rng.normal(0, time_spread, k), T)]))
    return np.vstack(rows) if rows else np.empty((0, 3))


#: held-out log-likelihood gain (nats) the clustered model needs to be preferred; fixed in
#: advance, about the AIC price of its one extra parameter
MARGIN = 2.0


def holdout_compare(counts: NDArray[np.int64], region: int, block: int) -> dict[str, float | str]:
    c = np.asarray(counts, dtype=np.float64)
    R, B = c.shape
    if not (0 <= region < R and 0 <= block < B) or R < 2 or B < 2:
        raise ValueError("need at least two regions and two blocks and a valid hold-out")
    train = np.ones_like(c, dtype=bool)
    train[region, :] = False
    train[:, block] = False
    reg_mean = np.array([c[r, train[r]].mean() if train[r].any() else np.nan for r in range(R)])
    blk_fac = np.array([c[train[:, b], b].sum() for b in range(B)], dtype=np.float64)
    tr_tot = blk_fac[np.arange(B) != block].mean()
    blk_fac = blk_fac / tr_tot if tr_tot > 0 else np.ones(B)
    # held-out region: its mean from the other blocks is not in training (its row is held out)
    # so use the training-region average; held-out block: factor from the training regions
    all_mean = float(np.nanmean(reg_mean[np.arange(R) != region]))
    mu_reg = np.where(np.isnan(reg_mean), all_mean, reg_mean)
    fac_block = float(np.mean(blk_fac[np.arange(B) != block]))
    mu = np.outer(mu_reg, np.where(np.arange(B) == block, fac_block, blk_fac))
    resid = c[train] - mu[train]
    var_excess = float(np.mean(resid ** 2 - mu[train]))
    alpha = max(var_excess / float(np.mean(mu[train] ** 2)), 1e-8)   # Var = mu + alpha mu^2
    held = np.zeros_like(train)
    held[region, :] = True
    held[:, block] = True
    y, m = c[held], np.maximum(mu[held], 1e-12)
    ll_p = float(stats.poisson.logpmf(y, m).sum())
    n_nb = 1.0 / alpha
    ll_nb = float(stats.nbinom.logpmf(y, n_nb, n_nb / (n_nb + m)).sum())
    return {"loglik_poisson": ll_p, "loglik_negbin": ll_nb, "dispersion_alpha": alpha,
            "n_heldout_cells": int(held.sum()), "preferred": "negbin" if ll_nb - ll_p > MARGIN else "poisson",
            "margin": MARGIN}
