"""ABC rejection on an amortised reference table, with an optional regression adjustment.

* **Reference table**: ``n`` parameter draws from the prior (in its unit space) and the
  summary of one seeded simulation at each. Draw ``i`` uses the parameter stream
  ``SeedSequence([seed, 100])`` and the simulation seed ``SeedSequence([seed, 101])``'s
  ``i``-th word, so the table does not depend on the number of worker processes. A
  simulation that fails or gives a non-finite summary is dropped and counted.
* **Cache**: ``<cache dir>/<sha256 of the definition>.npz``, read with
  ``allow_pickle=False``; its metadata repeats the definition and a SHA-256 of the arrays,
  and a file whose definition or digest does not match is ignored (rebuilt).
* **Distance**: Euclidean on summaries divided by their median absolute deviation over
  the table (times 1.4826; the standard deviation where the MAD is 0; 1 where both are).
* **Rejection**: the nearest ``accept_fraction`` of the table (Pritchard et al. 1999);
  the tolerance is the largest accepted distance.
* **Regression adjustment** (Beaumont, Zhang & Balding 2002; off by default): accepted
  draws are moved by a local-linear, Epanechnikov-weighted regression of the parameters
  on the summaries, done in ``logit`` of the unit space so that adjusted draws stay
  inside the prior's bounds.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import tempfile
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...discovery.base import RunContext
from .priors import Prior

FloatArray = NDArray[np.float64]
#: simulate(theta in natural units, seed) -> summary vector
SimFn = Callable[[FloatArray, int], FloatArray]

TABLE_VERSION = 1
MAD_FACTOR = 1.4826
MAX_STORED_SAMPLES = 2000
SIM_ERRORS = (ValueError, FloatingPointError, OverflowError, ZeroDivisionError, ArithmeticError)


# ------------------------------------------------------------------ table


@dataclass
class ReferenceTable:
    """Prior draws (unit space) and their summaries."""

    unit: FloatArray
    summaries: FloatArray
    key: str = ""
    cached: bool = False
    n_failed: int = 0
    definition: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.unit.shape[0])


def _one(sim: SimFn, theta: FloatArray, s: int) -> FloatArray | None:
    try:
        out = np.asarray(sim(theta, int(s)), np.float64)
    except SIM_ERRORS:
        return None
    return out if out.ndim == 1 and np.all(np.isfinite(out)) else None


_WORKER: dict[str, Any] = {}


@contextmanager
def single_threaded_children() -> Iterator[None]:
    """Spawned worker processes inherit ``OMP_NUM_THREADS=1`` (and the BLAS and numba equivalents) unless set:
    several workers each running their own thread pool only compete for the same cores."""
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
    old = {k: os.environ.get(k) for k in keys}
    for k in keys:
        os.environ.setdefault(k, "1")
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _init_worker(factory: Callable[[], SimFn]) -> None:
    _WORKER["sim"] = factory()


def _chunk(theta: FloatArray, seeds: NDArray[np.uint32]) -> list[FloatArray | None]:
    sim: SimFn = _WORKER["sim"]
    return [_one(sim, theta[i], int(seeds[i])) for i in range(theta.shape[0])]


def simulate_rows(sim: SimFn, theta: FloatArray, seeds: NDArray[np.uint32], *, jobs: int = 1,
                  factory: Callable[[], SimFn] | None = None, ctx: RunContext | None = None,
                  label: str = "simulating") -> list[FloatArray | None]:
    """Summaries of ``sim(theta[i], seeds[i])`` (None where a simulation failed), in row order.

    With ``jobs > 1`` and a picklable ``factory`` (a module-level function returning the
    same simulator), contiguous chunks run in spawned worker processes; the results are
    the same as with ``jobs = 1`` because every row carries its own seed.
    """
    ctx = ctx or RunContext()
    n = theta.shape[0]
    out: list[FloatArray | None] = []
    chunk = max(50, n // 100)
    if jobs <= 1 or factory is None or n < 2 * chunk:
        for i in range(n):
            if i % chunk == 0:
                ctx.report(i / max(n, 1), f"{label}: {i} of {n}")
            out.append(_one(sim, theta[i], int(seeds[i])))
        return out
    bounds = [(lo, min(n, lo + chunk)) for lo in range(0, n, chunk)]
    with single_threaded_children(), ProcessPoolExecutor(
            max_workers=jobs, mp_context=multiprocessing.get_context("spawn"), initializer=_init_worker,
            initargs=(factory,)) as ex:
        futs = [ex.submit(_chunk, theta[lo:hi], seeds[lo:hi]) for lo, hi in bounds]
        for k, f in enumerate(futs):
            out.extend(f.result())
            ctx.report((k + 1) / len(futs), f"{label}: {bounds[k][1]} of {n}")
    return out


def _digest(*arrays: FloatArray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, np.float64).tobytes())
    return h.hexdigest()


def definition_key(definition: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(definition, sort_keys=True, default=str).encode()).hexdigest()


def read_table(path: Path, definition: dict[str, Any]) -> tuple[FloatArray, FloatArray, int] | None:
    """The cached arrays if the file matches the definition and its digest, else None."""
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            u = np.asarray(z["unit"], np.float64)
            s = np.asarray(z["summaries"], np.float64)
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None
    if not isinstance(meta, dict) or meta.get("definition") != json.loads(json.dumps(definition, default=str)):
        return None
    if meta.get("sha256") != _digest(u, s) or u.ndim != 2 or s.ndim != 2 or u.shape[0] != s.shape[0]:
        return None
    return u, s, int(meta.get("n_failed", 0))


def write_table(path: Path, definition: dict[str, Any], u: FloatArray, s: FloatArray, n_failed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.dumps({"definition": definition, "sha256": _digest(u, s), "n_failed": n_failed}, sort_keys=True,
                      default=str)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".npz.tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, unit=u, summaries=s, meta=np.array(meta))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def reference_table(sim: SimFn, prior: Prior, n: int, *, seed: int = 0, definition: dict[str, Any] | None = None,
                    cache_dir: Path | None = None, jobs: int = 1, factory: Callable[[], SimFn] | None = None,
                    ctx: RunContext | None = None) -> ReferenceTable:
    """Simulate (or read from the cache) the reference table of ``n`` prior draws.

    ``definition`` must describe everything the simulations depend on (model, network,
    observation model, times, summaries); the prior, ``n`` and ``seed`` are added here.
    Without a definition nothing is cached.
    """
    if n < 10:
        raise ValueError("a reference table needs at least 10 simulations")
    full = None if definition is None else {**definition, "prior": prior.to_dict(), "n": int(n),
                                            "seed": int(seed), "table_version": TABLE_VERSION}
    key = "" if full is None else definition_key(full)
    path = None if (cache_dir is None or full is None) else cache_dir / f"{key}.npz"
    if path is not None and path.exists():
        hit = read_table(path, full or {})
        if hit is not None:
            return ReferenceTable(hit[0], hit[1], key, True, hit[2], full or {})
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 100]))
    unit = prior.sample_unit(rng, n)
    seeds = np.asarray(np.random.SeedSequence([int(seed), 101]).generate_state(n), np.uint32)
    theta = prior.from_unit(unit)
    rows = simulate_rows(sim, theta, seeds, jobs=jobs, factory=factory, ctx=ctx, label="reference table")
    ok = [i for i, r in enumerate(rows) if r is not None]
    if len(ok) < 10:
        raise ValueError(f"only {len(ok)} of {n} reference simulations succeeded")
    lens = {rows[i].shape[0] for i in ok}  # type: ignore[union-attr]
    if len(lens) != 1:
        raise ValueError("the simulator returned summaries of different lengths")
    u = unit[ok]
    s = np.vstack([rows[i] for i in ok])  # type: ignore[misc]
    n_failed = n - len(ok)
    if path is not None and full is not None:
        write_table(path, full, u, s, n_failed)
    return ReferenceTable(u, s, key, False, n_failed, full or {})


# -------------------------------------------------------------- rejection


def mad_scale(s: FloatArray) -> FloatArray:
    """Per-summary scale: 1.4826 x MAD, else the standard deviation, else 1."""
    med = np.median(s, axis=0)
    mad = MAD_FACTOR * np.median(np.abs(s - med), axis=0)
    sd = np.std(s, axis=0)
    return np.where(mad > 0, mad, np.where(sd > 0, sd, 1.0))


def distances(s: FloatArray, s_obs: FloatArray, scale: FloatArray) -> FloatArray:
    return np.asarray(np.sqrt((((s - s_obs) / scale) ** 2).sum(axis=1)), np.float64)


@dataclass
class Posterior:
    """Posterior draws in the prior's unit space, with importance weights (equal for rejection)."""

    unit: FloatArray
    weights: FloatArray
    method: str
    n_simulations: int
    tolerance: float | None = None
    distances: FloatArray | None = None
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.unit.shape[0])

    def ess(self) -> float:
        w = self.weights / self.weights.sum()
        return float(1.0 / np.sum(w**2))


def _logit(u: FloatArray) -> FloatArray:
    c = np.clip(u, 1e-6, 1.0 - 1e-6)
    return np.asarray(np.log(c / (1.0 - c)), np.float64)


def _expit(z: FloatArray) -> FloatArray:
    return np.asarray(1.0 / (1.0 + np.exp(-z)), np.float64)


def regression_adjust(unit: FloatArray, s: FloatArray, s_obs: FloatArray, d: FloatArray,
                      tol: float, scale: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Beaumont et al. (2002) local-linear adjustment in logit(unit) space; returns (unit, weights)."""
    w = 1.0 - (d / tol) ** 2 if tol > 0 else np.ones_like(d)
    w = np.clip(w, 0.0, None)
    if np.count_nonzero(w) <= s.shape[1] + 1:
        return unit, np.ones(unit.shape[0])
    x = (s - s_obs) / scale
    xd = np.column_stack([np.ones(x.shape[0]), x])
    z = _logit(unit)
    sw = np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(xd * sw, z * sw, rcond=None)
    z_adj = z - x @ coef[1:]
    return _expit(z_adj), w


def rejection(table: ReferenceTable, s_obs: FloatArray, *, accept_fraction: float = 0.005,
              adjust: bool = False) -> Posterior:
    """ABC rejection: accept the nearest ``accept_fraction`` of the table."""
    if not 0 < accept_fraction <= 1:
        raise ValueError("accept_fraction must be in (0, 1]")
    s_obs = np.asarray(s_obs, np.float64)
    if s_obs.shape != (table.summaries.shape[1],):
        raise ValueError(f"the observed summary has {s_obs.size} entries; the table has "
                         f"{table.summaries.shape[1]}")
    if not np.all(np.isfinite(s_obs)):
        raise ValueError("the observed summary is not finite")
    scale = mad_scale(table.summaries)
    d = distances(table.summaries, s_obs, scale)
    m = max(1, round(accept_fraction * table.n))
    idx = np.argsort(d, kind="stable")[:m]
    tol = float(d[idx[-1]])
    unit, w = table.unit[idx], np.ones(m)
    method = "abc-rejection"
    if adjust:
        unit, w = regression_adjust(unit, table.summaries[idx], s_obs, d[idx], tol, scale)
        method = "abc-rejection + regression adjustment"
    return Posterior(unit=unit, weights=w, method=method, n_simulations=table.n, tolerance=tol,
                     distances=d[idx], info={"accept_fraction": accept_fraction, "n_accepted": m,
                                             "distance": "Euclidean on MAD-scaled summaries",
                                             "scale": [float(x) for x in scale]})


# --------------------------------------------------------------- summaries


def weighted_quantile(x: FloatArray, w: FloatArray, q: Sequence[float]) -> FloatArray:
    """Quantiles of weighted draws (midpoint rule on the cumulative weights); draws of weight 0 are ignored."""
    keep = w > 0
    if not keep.any():
        raise ValueError("every draw has weight 0")
    x, w = x[keep], w[keep]
    o = np.argsort(x, kind="stable")
    xs, ws = x[o], w[o] / w.sum()
    c = np.cumsum(ws) - 0.5 * ws
    return np.asarray(np.interp(q, c, xs), np.float64)


def resample(unit: FloatArray, w: FloatArray, n: int, rng: np.random.Generator) -> FloatArray:
    """Systematic resampling of weighted draws to ``n`` equally weighted ones."""
    p = np.cumsum(w / w.sum())
    pos = (rng.random() + np.arange(n)) / n
    idx = np.minimum(np.searchsorted(p, pos), unit.shape[0] - 1)
    return np.asarray(unit[idx], np.float64)


def summarise(post: Posterior, prior: Prior, seed: int, max_samples: int = MAX_STORED_SAMPLES) -> dict[str, Any]:
    """Mean, median, 2.5/97.5 % quantiles, sd, width relative to the prior, correlation and draws (natural units)."""
    theta = prior.from_unit(post.unit)
    w = post.weights / post.weights.sum()
    out: dict[str, Any] = {"parameters": {}, "n_draws": post.n, "ess": post.ess()}
    for j, m in enumerate(prior.marginals):
        x = theta[:, j]
        mean = float(np.sum(w * x))
        q = weighted_quantile(x, w, [0.025, 0.25, 0.5, 0.75, 0.975])
        out["parameters"][m.name] = {
            "mean": mean, "median": float(q[2]), "q2.5": float(q[0]), "q25": float(q[1]), "q75": float(q[3]),
            "q97.5": float(q[4]), "sd": float(np.sqrt(np.sum(w * (x - mean) ** 2))),
            "width_95_relative_to_prior": float((q[4] - q[0]) / m.width_95())}
    if prior.dim > 1 and post.n > 2:
        mu = (w[:, None] * theta).sum(axis=0)
        c = ((theta - mu) * w[:, None]).T @ (theta - mu)
        sd = np.sqrt(np.diag(c))
        corr = c / np.outer(sd, sd) if np.all(sd > 0) else np.full_like(c, np.nan)
        out["correlation"] = {"names": prior.names, "matrix": [[None if not np.isfinite(v) else float(v) for v in r]
                                                               for r in corr]}
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 303]))
    draws = theta if (post.n <= max_samples and np.allclose(w, w[0])) else \
        prior.from_unit(resample(post.unit, post.weights, min(max_samples, max(post.n, 1)), rng))
    out["samples"] = {m.name: [float(v) for v in draws[:, j]] for j, m in enumerate(prior.marginals)}
    out["samples_note"] = ("the accepted draws" if draws is theta else
                           "equally weighted draws by systematic resampling of the weighted draws")
    return out


__all__ = ["MAX_STORED_SAMPLES", "Posterior", "ReferenceTable", "SimFn", "definition_key", "distances", "mad_scale",
           "read_table", "reference_table", "regression_adjust", "rejection", "resample", "simulate_rows",
           "summarise", "weighted_quantile", "write_table"]
