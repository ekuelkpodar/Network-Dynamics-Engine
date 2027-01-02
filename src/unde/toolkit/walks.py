"""A3 lattice walks: displacement scaling and track inference (extends PM-027, E3).

PM-027 is the random walk *on a graph* (its stationary distribution). This module adds the
planar question: an unbiased walk on the square lattice Z^2 from the origin, unit steps to
one of the four neighbours. For independent unit steps the expected squared displacement
after t steps equals t exactly, as long as the walker has not met a boundary.

* A square boundary at Chebyshev distance ``boundary`` is *absorbing*; the step of first
  contact is recorded per walker and squared displacements are reported only for walkers
  that have not yet touched it, so boundary effects are kept apart from the scaling law.
  With ``boundary > n_steps`` no walker can reach it.
* Tracks may be observed with independent Gaussian noise of standard deviation ``sigma``
  per coordinate. The observed time-averaged MSD at lag k then has expectation
  k + 4 sigma^2 (two coordinates, two noisy endpoints), so the slope recovers the step
  variance and the intercept the observation noise: the two are separated, not confounded.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .result import ToolResult, rng, timed

STEPS = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.int64)


def lattice_walks(n_walkers: int, n_steps: int, *, seed: int, boundary: int | None = None
                  ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Positions ``(n_walkers, n_steps + 1, 2)`` and first-contact step per walker (-1: never).

    A walker that reaches the boundary stays there (absorbed)."""
    if n_walkers < 1 or n_steps < 1:
        raise ValueError("need at least one walker and one step")
    if boundary is not None and boundary < 1:
        raise ValueError("boundary must be >= 1")
    r = rng(seed, 27)
    moves = STEPS[r.integers(0, 4, size=(n_walkers, n_steps))]
    pos = np.zeros((n_walkers, n_steps + 1, 2), dtype=np.int64)
    pos[:, 1:] = np.cumsum(moves, axis=1)
    contact = np.full(n_walkers, -1, dtype=np.int64)
    if boundary is not None:
        hit = np.max(np.abs(pos), axis=2) >= boundary
        any_hit = hit.any(axis=1)
        first = np.argmax(hit, axis=1)
        contact[any_hit] = first[any_hit]
        for w in np.nonzero(any_hit)[0]:
            pos[w, first[w]:] = pos[w, first[w]]
    return pos, contact


def msd_before_contact(pos: NDArray[np.int64], contact: NDArray[np.int64]
                       ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Mean squared displacement from the origin at each step over walkers not yet absorbed,
    and how many walkers contributed."""
    _n_w, n_t, _ = pos.shape
    t = np.arange(n_t)
    alive = (contact[:, None] < 0) | (t[None, :] < contact[:, None])
    d2 = (pos.astype(np.float64) ** 2).sum(axis=2)
    count = alive.sum(axis=0)
    with np.errstate(invalid="ignore"):
        msd = np.where(count > 0, (d2 * alive).sum(axis=0) / np.maximum(count, 1), np.nan)
    return msd, count


def observe(pos: NDArray[np.int64], sigma: float, *, seed: int) -> NDArray[np.float64]:
    """Tracks seen with independent N(0, sigma^2) noise per coordinate and time."""
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    return pos + rng(seed, 28).normal(0.0, sigma, size=pos.shape) if sigma else pos.astype(np.float64)


def time_averaged_msd(tracks: NDArray[np.float64], max_lag: int) -> NDArray[np.float64]:
    """Ensemble- and time-averaged MSD at lags 1..max_lag."""
    if not 1 <= max_lag < tracks.shape[1]:
        raise ValueError("max_lag must be in [1, n_steps]")
    return np.array([np.mean(((tracks[:, k:] - tracks[:, :-k]) ** 2).sum(axis=2)) for k in range(1, max_lag + 1)])


def infer_from_tracks(tracks: NDArray[np.float64], max_lag: int = 10) -> dict[str, float]:
    """Least-squares line MSD(k) = slope k + intercept; slope estimates the per-step squared
    length (1 for the unit lattice), intercept / 4 the observation noise variance."""
    lags = np.arange(1, max_lag + 1, dtype=np.float64)
    m = time_averaged_msd(tracks, max_lag)
    slope, intercept = np.polyfit(lags, m, 1)
    return {"slope": float(slope), "intercept": float(intercept),
            "sigma_hat": float(np.sqrt(max(intercept, 0.0) / 4.0))}


def displacement_test(n_walkers: int = 4000, n_steps: int = 50, *, seed: int = 0,
                      boundary: int | None = None, sigma: float = 0.0) -> ToolResult:
    """The A3 acceptance check as one result: MSD(t) against t before boundary contact, with a
    z-score per step from the sample standard error of the squared displacement."""
    with timed() as elapsed:
        b = boundary if boundary is not None else n_steps + 1
        pos, contact = lattice_walks(n_walkers, n_steps, seed=seed, boundary=b)
        msd, count = msd_before_contact(pos, contact)
        t = np.arange(n_steps + 1)
        d2 = (pos.astype(np.float64) ** 2).sum(axis=2)
        se = d2.std(axis=0, ddof=1) / np.sqrt(np.maximum(count, 1))
        z = np.where(se[1:] > 0, (msd[1:] - t[1:]) / np.where(se[1:] > 0, se[1:], 1.0), 0.0)
        est = infer_from_tracks(observe(pos, sigma, seed=seed), max_lag=min(10, n_steps))
    warns = []
    if (contact >= 0).any():
        warns.append(f"{int((contact >= 0).sum())} of {n_walkers} walkers touched the boundary; "
                     "their later steps are excluded from the MSD")
    return ToolResult(
        method="lattice-walk-msd", seed=seed,
        parameters={"n_walkers": n_walkers, "n_steps": n_steps, "boundary": b, "sigma": sigma},
        units={"time": "steps", "displacement": "lattice spacings"},
        values={"msd": msd, "walkers_counted": count, "first_contact": contact.tolist(),
                "track_fit": est},
        errors={"max_abs_z": float(np.max(np.abs(z))), "max_rel_error": float(np.max(np.abs(msd[1:] / t[1:] - 1)))},
        warnings=warns, runtime_s=elapsed())
