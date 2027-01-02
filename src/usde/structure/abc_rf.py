"""ABC random-forest model choice: a second opinion for D16 (WP-S3, USDE decision D-23).

Pudlo et al. (2016), "Reliable ABC model choice via random forests", Bioinformatics 32(6).

* **Reference table.** For each contesting generator, ``n_per_model`` graphs are simulated
  with arguments drawn from stated priors centred on the observed graph (node count rounded
  to 20 above 200 nodes, mean degree rounded to 0.5, so tables are reused). Each graph is
  summarised by the fingerprint patterns that need no null model, except the raw mean degree
  (``FEATURES``; fingerprint with ``n_null = 0`` and no tail bootstrap). A pattern a graph does not define is missing
  (NaN), which scikit-learn's forests handle.
* **Choice.** A seeded ``RandomForestClassifier`` (500 trees, one thread, so the result does
  not depend on the machine) predicts the generator of the observed graph; ``votes`` is the
  share of trees voting for each generator (not a posterior probability).
* **Posterior probability of the choice.** A ``RandomForestRegressor`` is trained on the
  out-of-bag misclassification indicator of the reference table; one minus its prediction
  at the observed summaries estimates P(chosen generator | data) (Pudlo et al., Algorithm 3).
* **Cache.** The reference table (numbers only, never a pickle or a trained model) is stored
  as ``<data root>/structure-abc/<sha256 of its definition>.npz`` and read with
  ``allow_pickle=False``. Its metadata repeats the definition and a SHA-256 of the arrays;
  a file that does not match is rebuilt. Forests are retrained from the table each time
  (seconds), so nothing loaded from disk is ever executed.

scikit-learn comes with the ``symbolic`` extra; without it the second opinion reports
``unavailable`` with the reason.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from unde.substrates.static import StaticGraph

from ..discovery.base import RunContext
from ..schemas import FINGERPRINT_VERSION
from .fingerprint import compute_fingerprint, pattern_vector
from .generators import GENERATORS, build_from_spec

ABC_VERSION = 2
N_PER_MODEL = 200
N_TREES = 500
FINGERPRINT_SETTINGS: dict[str, Any] = {"n_null": 0, "n_boot": 0}
#: the raw mean degree is left out: the priors put it on a few exact values for some generators (2m for
#: Barabasi-Albert, k for Watts-Strogatz) and spread it for others, so a forest would learn the prior's
#: shape instead of the mechanism (found in the WP-S3 benchmark; USDE decision D-23)
FEATURES: tuple[str, ...] = (
    "degree_cv", "max_degree_share", "average_clustering", "transitivity", "degree_assortativity",
    "spectral_radius_per_mean_degree", "algebraic_connectivity", "spectral_gap", "mean_shortest_path", "diameter",
    "max_core_per_mean_degree", "modularity", "n_communities",
    "heat_trace_norm_empty@t=0.01", "heat_trace_norm_empty@t=0.1", "heat_trace_norm_empty@t=1",
    "heat_trace_norm_empty@t=10", "heat_trace_norm_empty@t=100")

PRIORS: dict[str, str] = {
    "erdos_renyi": "mean degree ~ U(0.7, 1.3) x observed",
    "barabasi_albert": "m ~ uniform integer in [max(1, round(k/2) - 1), round(k/2) + 1], k the observed mean degree",
    "watts_strogatz": "k = max(4, 2 round(U(0.7, 1.3) x observed / 2)), p ~ U(0, 1)",
    "random_regular": "k ~ uniform in {k - 1, k, k + 1} (at least 1, n k even), k the observed degree",
    "power_law_configuration_es": "gamma ~ U(2, 3.5), k_min ~ uniform integer in [1, max(1, round(k/2))]",
    "stochastic_block_model": "K ~ uniform in {2, 3, 4} equal blocks, mean degree ~ U(0.7, 1.3) x observed, "
                              "p_in / p_out ~ log-uniform on [2, 30]",
    "directed_random": "mean out-degree ~ U(0.7, 1.3) x observed",
    "random_geometric": "mean degree ~ U(0.7, 1.3) x observed, converted to a unit-square radius",
}


def sklearn_available() -> tuple[bool, str]:
    try:
        import sklearn  # noqa: F401
    except ImportError as e:
        return False, f"scikit-learn is not installed ({e}); install the 'symbolic' extra"
    return True, ""


def reference_point(g: StaticGraph) -> tuple[int, float]:
    """The (node count, mean degree) the priors are centred on, rounded so tables are reused."""
    n = g.n_nodes
    n_ref = n if n < 200 else int(round(n / 20) * 20)
    k = (g.n_edges / n) if g.directed else (2 * g.n_edges / n)
    return n_ref, max(0.5, round(k * 2) / 2)


def draw_spec(name: str, n: int, k: float, rng: np.random.Generator) -> dict[str, Any]:
    """Generator arguments drawn from the prior of ``name`` (see ``PRIORS``)."""
    if name == "erdos_renyi":
        return {"n": n, "mean_degree": float(min(n - 1, k * rng.uniform(0.7, 1.3)))}
    if name == "directed_random":
        return {"n": n, "mean_degree": float(min(n - 1, k * rng.uniform(0.7, 1.3)))}
    if name == "random_geometric":
        from .generators import rgg_radius

        return {"n": n, "radius": rgg_radius(n, float(min(n - 1, k * rng.uniform(0.7, 1.3))))}
    if name == "barabasi_albert":
        c = max(1, round(k / 2))
        return {"n": n, "m": min(n - 1, int(rng.integers(max(1, c - 1), c + 2)))}
    if name == "watts_strogatz":
        kk = max(4, 2 * round(k * rng.uniform(0.7, 1.3) / 2))
        return {"n": n, "k": int(min(kk, 2 * ((n - 1) // 2))), "p": float(rng.uniform(0.0, 1.0))}
    if name == "random_regular":
        kk = max(1, round(k) + int(rng.integers(-1, 2)))
        if (n * kk) % 2:
            kk += 1
        return {"n": n, "k": int(min(kk, n - 1))}
    if name == "power_law_configuration_es":
        return {"n": n, "gamma": float(rng.uniform(2.0, 3.5)),
                "k_min": int(rng.integers(1, max(1, round(k / 2)) + 1)), "giant_only": True}
    if name == "stochastic_block_model":
        kb = int(rng.integers(2, 5))
        sizes = [n // kb] * (kb - 1) + [n - (kb - 1) * (n // kb)]
        target = k * rng.uniform(0.7, 1.3)
        ratio = math.exp(rng.uniform(math.log(2.0), math.log(30.0)))
        b = n / kb
        p_out = target / (ratio * b + n - b)
        p_in = min(1.0, ratio * p_out)
        return {"sizes": sizes, "p": [[p_in if i == j else p_out for j in range(kb)] for i in range(kb)]}
    raise ValueError(f"no prior for generator {name!r}")


def summaries(g: StaticGraph, seed: int) -> NDArray[np.float64]:
    v = pattern_vector(compute_fingerprint(g, seed=seed, **FINGERPRINT_SETTINGS))
    return np.array([v.get(f, np.nan) for f in FEATURES], dtype=np.float64)


def _definition(names: Sequence[str], n: int, k: float, n_per_model: int, seed: int) -> dict[str, Any]:
    return {"abc_version": ABC_VERSION, "fingerprint_version": FINGERPRINT_VERSION, "generators": list(names),
            "n": n, "mean_degree": k, "n_per_model": n_per_model, "seed": seed,
            "fingerprint_settings": FINGERPRINT_SETTINGS, "features": list(FEATURES),
            "priors": {nm: PRIORS[nm] for nm in names}}


def _digest(x: NDArray[np.float64], y: NDArray[np.int64]) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes() + np.ascontiguousarray(y).tobytes()).hexdigest()


def _read_cache(path: Path, definition: dict[str, Any]) -> tuple[NDArray[np.float64], NDArray[np.int64]] | None:
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            x = np.asarray(z["x"], dtype=np.float64)
            y = np.asarray(z["y"], dtype=np.int64)
    except (OSError, ValueError, KeyError):
        return None
    if meta.get("definition") != definition or meta.get("sha256") != _digest(x, y):
        return None
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or y.shape != (x.shape[0],):
        return None
    return x, y


def _write_cache(path: Path, definition: dict[str, Any], x: NDArray[np.float64], y: NDArray[np.int64]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.dumps({"definition": definition, "sha256": _digest(x, y)}, sort_keys=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".npz.tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, x=x, y=y, meta=np.array(meta))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def reference_table(names: Sequence[str], n: int, k: float, *, n_per_model: int = N_PER_MODEL, seed: int = 0,
                    cache_dir: Path | None = None,
                    ctx: RunContext | None = None) -> tuple[NDArray[np.float64], NDArray[np.int64], dict[str, Any]]:
    """The reference table (summaries, generator index into ``names``) and how it was obtained."""
    ctx = ctx or RunContext()
    definition = _definition(names, n, k, n_per_model, seed)
    key = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()
    path = None if cache_dir is None else cache_dir / f"{key[:32]}.npz"
    if path is not None and path.exists():
        hit = _read_cache(path, definition)
        if hit is not None:
            return hit[0], hit[1], {"key": key, "cached": True, "failures": 0}
    rows: list[NDArray[np.float64]] = []
    labels: list[int] = []
    failures = 0
    total = len(names) * n_per_model
    for gi, name in enumerate(names):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 202, GENERATORS.index(name)]))
        seeds = np.random.SeedSequence([seed, 203, GENERATORS.index(name)]).generate_state(n_per_model)
        for i in range(n_per_model):
            ctx.report((gi * n_per_model + i) / total, f"ABC reference table: {name} {i + 1} of {n_per_model}")
            args = draw_spec(name, n, k, rng)
            s = int(seeds[i])
            try:
                g = build_from_spec({"generator": name, "args": args, "seed": s})
                rows.append(summaries(g, s))
                labels.append(gi)
            except ValueError:
                failures += 1
    if not rows:
        raise ValueError("no reference graph could be simulated")
    x = np.vstack(rows)
    y = np.asarray(labels, dtype=np.int64)
    if path is not None:
        _write_cache(path, definition, x, y)
    return x, y, {"key": key, "cached": False, "failures": failures}


def second_opinion(g: StaticGraph, names: Sequence[str], *, n_per_model: int = N_PER_MODEL, seed: int = 0,
                   n_trees: int = N_TREES, cache_dir: Path | None = None, ctx: RunContext | None = None,
                   available: Callable[[], tuple[bool, str]] = sklearn_available) -> dict[str, Any]:
    """ABC random-forest choice among ``names`` for ``g``; a dict with ``status`` and the outcome."""
    t0 = time.perf_counter()
    ok, why = available()
    base: dict[str, Any] = {"method": "ABC random forest (Pudlo et al. 2016)", "generators": list(names),
                            "seed": seed, "n_per_model": n_per_model, "n_trees": n_trees}
    if not ok:
        return {**base, "status": "unavailable", "reason": why}
    if len(names) < 2:
        return {**base, "status": "skipped", "reason": f"only {len(names)} generator applies to this graph"}
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    ctx = ctx or RunContext()
    n_ref, k_ref = reference_point(g)
    x, y, info = reference_table(names, n_ref, k_ref, n_per_model=n_per_model, seed=seed, cache_dir=cache_dir,
                                 ctx=ctx)
    ctx.check()
    obs = summaries(g, seed).reshape(1, -1)
    clf = RandomForestClassifier(n_estimators=n_trees, random_state=seed, n_jobs=1, oob_score=True)
    clf.fit(x, y)
    tree_votes = np.array([int(t.predict(obs)[0]) for t in clf.estimators_])
    classes = [int(c) for c in clf.classes_]
    votes = {names[c]: float((tree_votes == i).mean()) for i, c in enumerate(classes)}
    choice = max(votes, key=lambda nm: (votes[nm], -names.index(nm)))
    oob = np.asarray(clf.oob_decision_function_)
    defined = np.all(np.isfinite(oob), axis=1)
    oob_pred = np.asarray(clf.classes_)[np.argmax(np.nan_to_num(oob), axis=1)]
    err = (oob_pred != y).astype(np.float64)
    ctx.check()
    reg = RandomForestRegressor(n_estimators=n_trees, random_state=seed, n_jobs=1)
    reg.fit(x[defined], err[defined])
    posterior = float(np.clip(1.0 - reg.predict(obs)[0], 0.0, 1.0))
    confusion = {names[a]: {names[b]: int(((y == a) & (oob_pred == b)).sum()) for b in range(len(names))}
                 for a in range(len(names))}
    return {**base, "status": "ok", "choice": choice, "votes": votes, "posterior_probability": posterior,
            "prior_error_rate": float(err[defined].mean()), "oob_confusion": confusion,
            "reference": {"n": n_ref, "mean_degree": k_ref, "rows": int(x.shape[0]), **info,
                          "priors": {nm: PRIORS[nm] for nm in names}},
            "features": list(FEATURES), "observed_summaries": {f: (None if not np.isfinite(v) else float(v))
                                                              for f, v in zip(FEATURES, obs[0], strict=True)},
            "seconds": time.perf_counter() - t0}
