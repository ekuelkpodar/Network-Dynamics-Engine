"""Ensembles of graphs simulated from a fitted generator, and the observed graph against them.

``generator_ensemble`` simulates ``n_members`` graphs from a :class:`GeneratorFit`'s
arguments (seeds from ``SeedSequence([seed, 101])``, independent of the bootstrap seeds),
computes the structure fingerprint of each member and of the observed graph with the same
settings, and stores per pattern the ensemble mean, spread (``ensemble_spread``), the 2.5,
50 and 97.5 % quantiles, the observed graph's percentile in the ensemble, and the
``fingerprint_distance`` of the observed graph to the ensemble mean. It decides nothing:
acceptance and model selection use these numbers in WP-S3 (D16).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from unde.substrates.static import StaticGraph

from ..discovery.base import RunContext
from ..schemas import DiscoveryWarning, GeneratorEnsemble, GeneratorFit, StructureFingerprint
from .fingerprint import compute_fingerprint, ensemble_spread, fingerprint_distance, pattern_vector
from .generators import build_from_spec

N_MEMBERS = 30
#: fingerprint settings for ensemble members: fewer nulls and no tail bootstrap, to keep 30 members affordable
FINGERPRINT_SETTINGS: dict[str, Any] = {"n_null": 10, "n_boot": 0}
QUANTILES = (2.5, 50.0, 97.5)


def generator_ensemble(observed: StructureFingerprint | StaticGraph, fit: GeneratorFit, *, n_members: int = N_MEMBERS,
                       seed: int = 0, fingerprint_settings: dict[str, Any] | None = None,
                       ctx: RunContext | None = None) -> GeneratorEnsemble:
    """Simulate ``n_members`` graphs from ``fit`` and compare the observed graph with them.

    ``observed`` is a graph (fingerprinted here with the same settings and ``seed``) or a
    fingerprint already computed with those settings.
    """
    if fit.status != "fitted":
        raise ValueError(f"the {fit.generator} fit is {fit.status}: {fit.reason}")
    return ensemble_from_builder(observed, lambda s: build_from_spec({**fit.spec, "seed": s}), spec=fit.spec,
                                 label=fit.generator, n_members=n_members, seed=seed,
                                 fingerprint_settings=fingerprint_settings, ctx=ctx)


def ensemble_from_builder(observed: StructureFingerprint | StaticGraph, build: Callable[[int], StaticGraph], *,
                          spec: dict[str, Any], label: str, n_members: int = N_MEMBERS, seed: int = 0,
                          fingerprint_settings: dict[str, Any] | None = None,
                          ctx: RunContext | None = None) -> GeneratorEnsemble:
    """Like :func:`generator_ensemble`, for any seeded graph builder (``build(seed)``), e.g. a growth rule."""
    if n_members < 2:
        raise ValueError("an ensemble needs at least 2 members")
    settings = dict(FINGERPRINT_SETTINGS if fingerprint_settings is None else fingerprint_settings)
    ctx = ctx or RunContext()
    t0 = time.perf_counter()
    if isinstance(observed, StaticGraph):
        ctx.check()
        ctx.report(0.0, "fingerprint of the observed graph")
        obs_fp = compute_fingerprint(observed, seed=seed, **settings)
    else:
        obs_fp = observed
    seeds = np.random.SeedSequence([seed, 101]).generate_state(n_members)
    fps: list[StructureFingerprint] = []
    warns: list[DiscoveryWarning] = []
    for i in range(n_members):
        ctx.check()
        ctx.report((i + 1) / (n_members + 1), f"{label}: member {i + 1} of {n_members}")
        s = int(seeds[i])
        try:
            g = build(s)
            fps.append(compute_fingerprint(g, seed=s, **settings))
        except ValueError as e:
            warns.append(DiscoveryWarning(code="member-failed", message=f"member {i} (seed {s}): {e}"))
    if len(fps) < 2:
        raise ValueError(f"only {len(fps)} of {n_members} ensemble members could be fingerprinted")
    members = [pattern_vector(f) for f in fps]
    keys = sorted(set.intersection(*(set(m) for m in members)))
    spread = ensemble_spread(fps)
    obs = pattern_vector(obs_fp)
    mean: dict[str, float | None] = {}
    quant: dict[str, dict[str, float | None]] = {}
    pct: dict[str, float | None] = {}
    for k in keys:
        x = np.array([m[k] for m in members])
        mean[k] = float(x.mean())
        quant[k] = {f"{q:g}": float(v) for q, v in zip(QUANTILES, np.percentile(x, QUANTILES), strict=True)}
        if k in obs:
            pct[k] = float(((x < obs[k]).sum() + 0.5 * (x == obs[k]).sum()) / x.size)
    shared = {k: v for k, v in mean.items() if v is not None and k in obs}
    try:
        dist: float | None = float(fingerprint_distance(obs, shared, spread))
    except ValueError as e:
        dist = None
        warns.append(DiscoveryWarning(code="no-shared-pattern", message=str(e)))
    missing = sorted(set(obs) - set(keys))
    if missing:
        warns.append(DiscoveryWarning(code="patterns-not-compared", severity="info",
                                      message="patterns of the observed graph not defined in every member: "
                                              + ", ".join(missing)))
    ctx.report(1.0, f"{label}: ensemble done")
    return GeneratorEnsemble(fit_spec=spec, n_members=len(fps), seed=seed, fingerprint_settings=settings,
                             members=members, mean=mean, spread=spread, quantiles=quant, observed_percentile=pct,
                             distance=dist, warnings=warns, seconds=time.perf_counter() - t0)
