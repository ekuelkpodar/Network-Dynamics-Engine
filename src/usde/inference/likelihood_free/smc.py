"""ABC-SMC: population Monte Carlo ABC (Beaumont, Cornuet, Marin & Robert 2009).

Generation 0 simulates ``n_particles`` prior draws; their summaries fix the distance
scale (MAD, as in :mod:`.abc`). Each later generation ``g``:

* tolerance: the median distance of generation ``g - 1``'s particles;
* proposals: a particle of generation ``g - 1`` drawn by weight, moved by a Gaussian
  kernel with twice the weighted covariance (in the prior's unit space); proposals
  outside the prior's support are discarded without simulating;
* a proposal is kept when its distance is at most the tolerance, until ``n_particles``
  are kept; its weight is ``1 / sum_j w_j K(theta | theta_j)`` (the prior is uniform in
  unit space).

Stops after ``max_generations`` generations, when a generation's acceptance rate
(kept / simulated) falls below ``min_acceptance`` (that generation is kept), or when
the simulation budget ``max_simulations`` would be exceeded (the unfinished
generation is dropped and the result says so). Random numbers of generation ``g`` come
from ``SeedSequence([seed, 505, g])``; simulation ``k`` (counted over the run) has the
seed ``SeedSequence([seed, 506, k])``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from ...discovery.base import RunContext
from .abc import Posterior, SimFn, distances, mad_scale, simulate_rows
from .priors import Prior

FloatArray = NDArray[np.float64]


def _sim_seeds(seed: int, start: int, n: int) -> NDArray[np.uint32]:
    return np.array([np.random.SeedSequence([int(seed), 506, start + k]).generate_state(1)[0] for k in range(n)],
                    dtype=np.uint32)


def _kernel_weights(new: FloatArray, old: FloatArray, w_old: FloatArray, cov: FloatArray) -> FloatArray:
    inv = np.linalg.inv(cov)
    out = np.empty(new.shape[0])
    for i in range(0, new.shape[0], 256):
        d = new[i:i + 256, None, :] - old[None, :, :]
        q = np.einsum("abi,ij,abj->ab", d, inv, d)
        out[i:i + 256] = (np.exp(-0.5 * q) * w_old[None, :]).sum(axis=1)
    return 1.0 / np.maximum(out, 1e-300)


def abc_smc(sim: SimFn, prior: Prior, s_obs: FloatArray, *, n_particles: int = 1000, max_generations: int = 10,
            min_acceptance: float = 0.02, max_simulations: int = 200_000, seed: int = 0, jobs: int = 1,
            factory: Callable[[], SimFn] | None = None, ctx: RunContext | None = None) -> Posterior:
    """Population Monte Carlo ABC; returns the last complete generation (weighted)."""
    ctx = ctx or RunContext()
    if n_particles < 10:
        raise ValueError("ABC-SMC needs at least 10 particles")
    s_obs = np.asarray(s_obs, np.float64)
    if not np.all(np.isfinite(s_obs)):
        raise ValueError("the observed summary is not finite")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 505, 0]))
    unit = prior.sample_unit(rng, n_particles)
    rows = simulate_rows(sim, prior.from_unit(unit), _sim_seeds(seed, 0, n_particles), jobs=jobs, factory=factory,
                         ctx=ctx, label="ABC-SMC generation 0")
    n_sim = n_particles
    ok = [i for i, r in enumerate(rows) if r is not None]
    if len(ok) < 10:
        raise ValueError("fewer than 10 prior simulations succeeded")
    s0 = np.vstack([rows[i] for i in ok])  # type: ignore[misc]
    if s0.shape[1] != s_obs.size:
        raise ValueError("the observed summary and the simulations differ in length")
    scale = mad_scale(s0)
    parts, d = unit[ok], distances(s0, s_obs, scale)
    w = np.ones(len(ok)) / len(ok)
    history = [{"generation": 0, "tolerance": None, "simulations": n_particles, "acceptance": 1.0,
                "ess": float(len(ok))}]
    stop = "max_generations"
    for g in range(1, max_generations):
        ctx.check()
        tol = float(np.median(d))
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 505, g]))
        mu = (w[:, None] * parts).sum(axis=0)
        cov = 2.0 * (((parts - mu) * w[:, None]).T @ (parts - mu))
        cov += np.eye(prior.dim) * 1e-10
        chol = np.linalg.cholesky(cov)
        kept_u: list[FloatArray] = []
        kept_d: list[float] = []
        sims_g = 0
        exhausted = False
        while len(kept_u) < n_particles:
            need = n_particles - len(kept_u)
            batch = min(4 * n_particles, 2 * need + 10)
            idx = rng.choice(parts.shape[0], size=batch, p=w)
            prop = parts[idx] + rng.standard_normal((batch, prior.dim)) @ chol.T
            prop = prop[prior.inside_unit(prop)]
            if prop.shape[0] == 0:
                continue
            if n_sim + prop.shape[0] > max_simulations:
                exhausted = True
                break
            res = simulate_rows(sim, prior.from_unit(prop), _sim_seeds(seed, n_sim, prop.shape[0]), jobs=jobs,
                                factory=factory, ctx=ctx, label=f"ABC-SMC generation {g}")
            n_sim += prop.shape[0]
            sims_g += prop.shape[0]
            for u_i, r in zip(prop, res, strict=True):
                if r is None:
                    continue
                di = float(distances(r[None, :], s_obs, scale)[0])
                if di <= tol and len(kept_u) < n_particles:
                    kept_u.append(u_i)
                    kept_d.append(di)
            ctx.report(min(0.99, g / max_generations), f"ABC-SMC generation {g}: {len(kept_u)} of {n_particles}")
        if exhausted:
            stop = "simulation budget reached: the unfinished generation was dropped"
            break
        new = np.vstack(kept_u)
        w_new = _kernel_weights(new, parts, w, cov)
        w = w_new / w_new.sum()
        parts, d = new, np.asarray(kept_d)
        acc = n_particles / max(sims_g, 1)
        history.append({"generation": g, "tolerance": tol, "simulations": sims_g, "acceptance": acc,
                        "ess": float(1.0 / np.sum(w**2))})
        if acc < min_acceptance:
            stop = f"acceptance {acc:.3f} below {min_acceptance}"
            break
    last_tol = history[-1]["tolerance"]
    return Posterior(unit=parts, weights=w, method="abc-smc", n_simulations=n_sim,
                     tolerance=None if last_tol is None else float(last_tol), distances=d,
                     info={"n_particles": n_particles, "generations": history, "stopped": stop,
                           "distance": "Euclidean on MAD-scaled summaries (scale from generation 0)",
                           "kernel": "Gaussian, twice the weighted covariance (unit space)"})


__all__ = ["abc_smc"]
