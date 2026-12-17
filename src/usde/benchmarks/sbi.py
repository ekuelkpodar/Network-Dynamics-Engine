"""WP-S4 gate: posterior coverage of SIR on a Barabasi-Albert graph (D24), by simulation-based calibration.

Setting (fixed before any coverage run): one Barabasi-Albert graph (n = 500, m = 3,
seed 0) used as a known network; UNDE PM-003 (SIR) from 5 infectious nodes; prevalence
counts of I at t = 0, 1, ..., 40 with Poisson noise; prior beta ~ U(0.04, 0.2), gamma ~
U(0.1, 0.5). The prior planned at first, beta ~ U(0.01, 0.1), gave an outbreak that grows
to four times its start in only 43 % of draws, so beta's range was changed before any
coverage run (D-24). For each of 100 datasets the true parameters are drawn from the
prior (``SeedSequence([0, 404])``) and one dataset is simulated from them; each method
then gives a posterior from the dataset's pattern summaries, and the rank of the truth
among 99 posterior draws and the coverage of central intervals are recorded
(Talts et al. 2018).

* ABC rejection: one reference table of 20,000 simulations, the nearest 0.5 % accepted
  (100 draws; 99 of them, chosen at random, give the rank).
* NPE: SNPE-C with a masked autoregressive flow (sbi), trained once on the same table;
  1,000 draws per dataset (the first 99 give the rank).
* Pass, per method and per parameter: the 90 % coverage count lies inside the central
  99 % region of Binomial(100, 0.9), and the chi-square test of the 20-bin rank
  histogram has p >= 0.01.
* Reported, not gated: 50/80/95 % coverage, the 95 % width relative to the prior's,
  ABC-SMC on the first 20 datasets (1,000 particles), and the coverage of D22's 95 %
  profile-likelihood intervals (mean of 20 realisations) on all 100 datasets.

Run ``python -m usde.benchmarks.sbi`` or ``usde bench --sbi``.
"""

from __future__ import annotations

import multiprocessing
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ..inference.calibration.fit import ObservedSeries, calibrate
from ..inference.calibration.models import KnownNetwork, UndeStochastic
from ..inference.likelihood_free import npe as npe_mod
from ..inference.likelihood_free.abc import Posterior, rejection, resample, single_threaded_children
from ..inference.likelihood_free.priors import prior_from_bounds
from ..inference.likelihood_free.problem import Problem, table_for
from ..inference.likelihood_free.sbc import (
    LEVELS,
    N_RANK_DRAWS,
    SBC_STREAM,
    SbcResult,
    binomial_region,
    gate,
)
from ..inference.likelihood_free.smc import abc_smc
from ..observation import ObservationModel

N_NODES = 500
BA_M = 3
GRAPH_SEED = 0
INITIAL = 5
TIMES = np.arange(41.0)
PLANNED_PRIOR = {"beta": (0.01, 0.1), "gamma": (0.1, 0.5)}
PRIOR = {"beta": (0.04, 0.2), "gamma": (0.1, 0.5)}
SEED = 0
K = 100
K_SMC = 20
N_SIM = 20_000
ACCEPT = 0.005
N_NPE_DRAWS = 1000
SMC_PARTICLES = 1000
D22_REALISATIONS = 20
GROWTH_FACTOR = 4

_STATE: dict[str, Any] = {}


def setup() -> Problem:
    """The gate problem (the observed values of its series are placeholders)."""
    import unde

    g = unde.graphs.barabasi_albert(N_NODES, m=BA_M, seed=GRAPH_SEED)
    m = UndeStochastic("PM-003", KnownNetwork(g, f"barabasi_albert(n={N_NODES}, m={BA_M}, seed={GRAPH_SEED})"),
                       initial=INITIAL, n_realisations=1, bounds=PRIOR)
    om = ObservationModel(quantity="prevalence", population=float(N_NODES), noise="poisson")
    prior = prior_from_bounds(m.param_names, m.bounds, m.bound_origin, {k: {"low": lo, "high": hi}
                                                                       for k, (lo, hi) in PRIOR.items()})
    return Problem(m, [ObservedSeries("I", om, TIMES, np.zeros(TIMES.size))], prior, "patterns")


def datasets(problem: Problem, k: int, seed: int = SEED) -> tuple[np.ndarray, list[np.ndarray]]:
    """True parameters (natural units, ``k x d``) and one simulated series for each."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, SBC_STREAM]))
    theta = problem.prior.from_unit(problem.prior.sample_unit(rng, k))
    seeds = np.random.SeedSequence([seed, SBC_STREAM, 1]).generate_state(k)
    ys = [problem.observe(problem.prior.as_dict(theta[i]), int(seeds[i]))["I"] for i in range(k)]
    return theta, ys


def _rank_draws(unit: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    idx = rng.choice(unit.shape[0], size=N_RANK_DRAWS, replace=unit.shape[0] < N_RANK_DRAWS)
    return unit[idx]


def _add(res: SbcResult, problem: Problem, true: np.ndarray, post: Posterior, rank_unit: np.ndarray,
         rng: np.random.Generator) -> None:
    prior = problem.prior
    widths = np.array([m.width_95() for m in prior.marginals])
    res.add(true, prior.from_unit(rank_unit), prior.from_unit(post.unit), post.weights, widths, rng)


def sim_factory() -> Any:
    """The gate simulator, rebuilt in a worker process (picklable by name)."""
    return setup().sim_fn()


def _problem() -> Problem:
    if "problem" not in _STATE:
        _STATE["problem"] = setup()
    return _STATE["problem"]  # type: ignore[no-any-return]


def _smc_one(args: tuple[int, np.ndarray, int]) -> tuple[int, np.ndarray, np.ndarray, int, str, float]:
    i, s_obs, particles = args
    problem = _problem()
    started = time.monotonic()
    post = abc_smc(problem.sim_fn(), problem.prior, s_obs, n_particles=particles, seed=1000 + i)
    return i, post.unit, post.weights, post.n_simulations, str(post.info["stopped"]), time.monotonic() - started


def _d22_one(args: tuple[int, np.ndarray]) -> tuple[int, dict[str, tuple[float | None, float | None, float | None]],
                                                     float]:
    i, y = args
    problem = _problem()
    if "d22_model" not in _STATE:
        _STATE["d22_model"] = UndeStochastic("PM-003", problem.model.network,  # type: ignore[attr-defined]
                                             initial=INITIAL, n_realisations=D22_REALISATIONS, bounds=PRIOR)
    s = problem.series[0]
    started = time.monotonic()
    r = calibrate(_STATE["d22_model"], [ObservedSeries("I", s.model, s.t, y)], split=1.0, seed=i, predictive=False)
    out = {p.name: (p.value, p.low, p.high) for p in r.parameters}
    return i, out, time.monotonic() - started


def _pool(fn: Callable[[Any], Any], items: list[Any], jobs: int) -> list[Any]:
    if jobs <= 1:
        return [fn(i) for i in items]
    with single_threaded_children(), ProcessPoolExecutor(max_workers=jobs,
                                                         mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(fn, items))


def run(quick: bool = False, jobs: int = 1, progress: Callable[[str], None] | None = None,
        cache_root: Path | None = None) -> dict[str, Any]:
    """Run the gate; ``quick`` uses 20 datasets and a 3,000-simulation table (no gate verdict)."""
    say = progress or (lambda _m: None)
    k, n_sim, k_smc, k_d22, particles = (20, 3000, 2, 5, 200) if quick else (K, N_SIM, K_SMC, K, SMC_PARTICLES)
    accept = 0.02 if quick else ACCEPT
    tmp = None
    if cache_root is None:
        tmp = tempfile.TemporaryDirectory(prefix="usde-sbi-bench-")
        cache_root = Path(tmp.name)
    out: dict[str, Any] = {"quick": quick, "k": k, "n_simulations": n_sim, "accept_fraction": accept,
                           "prior": {n: list(v) for n, v in PRIOR.items()},
                           "planned_prior": {n: list(v) for n, v in PLANNED_PRIOR.items()}, "seconds": {}}
    try:
        problem = setup()
        names = problem.prior.names
        t0 = time.monotonic()
        _STATE["problem"] = problem
        table = table_for(problem, n_sim, seed=SEED, cache_dir=cache_root / "sbi-reference", jobs=jobs,
                          factory=sim_factory)
        out["seconds"]["reference_table"] = time.monotonic() - t0
        out["table_failed"] = table.n_failed
        say(f"reference table: {table.n} simulations ({table.n_failed} failed), "
            f"{out['seconds']['reference_table']:.0f} s")
        theta, ys = datasets(problem, k)
        s_obs = [problem.summarise_observed({"I": y}) for y in ys]
        out["growing"] = int(sum(float(np.max(y)) >= GROWTH_FACTOR * INITIAL for y in ys))
        rng = np.random.default_rng(np.random.SeedSequence([SEED, SBC_STREAM, 2]))
        # ABC rejection
        t0 = time.monotonic()
        abc = SbcResult(names, N_RANK_DRAWS)
        for i in range(k):
            post = rejection(table, s_obs[i], accept_fraction=accept)
            _add(abc, problem, theta[i], post, _rank_draws(post.unit, rng), rng)
        out["seconds"]["abc_rejection"] = time.monotonic() - t0
        out["abc_rejection"] = {"table": abc.table(), "gate": gate(abc)}
        say(f"ABC rejection: {_line(out['abc_rejection'])}")
        # ABC-SMC and D22 in spawned worker processes, one dataset each
        t0 = time.monotonic()
        smc = SbcResult(names, N_RANK_DRAWS)
        smc_info = []
        smc_runs = _pool(_smc_one, [(i, s_obs[i], particles) for i in range(k_smc)], jobs)
        for i, unit, w, n_used, stopped, secs in sorted(smc_runs, key=lambda x: x[0]):
            post = Posterior(unit=unit, weights=w, method="abc-smc", n_simulations=n_used)
            rank_unit = resample(unit, w, N_RANK_DRAWS, rng)
            _add(smc, problem, theta[i], post, rank_unit, rng)
            smc_info.append({"dataset": i, "simulations": n_used, "stopped": stopped, "seconds": secs})
        out["seconds"]["abc_smc"] = time.monotonic() - t0
        out["abc_smc"] = {"table": smc.table(), "runs": smc_info}
        say(f"ABC-SMC on {k_smc} datasets: {out['seconds']['abc_smc']:.0f} s")
        t0 = time.monotonic()
        d22 = sorted(_pool(_d22_one, [(i, ys[i]) for i in range(k_d22)], jobs), key=lambda x: x[0])
        cover = {n: sum(1 for i, est, _ in d22 if est[n][1] is not None and est[n][2] is not None
                        and est[n][1] <= theta[i][names.index(n)] <= est[n][2]) for n in names}
        missing = {n: sum(1 for _, est, _ in d22 if est[n][1] is None or est[n][2] is None) for n in names}
        width = {n: float(np.mean([(est[n][2] - est[n][1]) / problem.prior.marginals[names.index(n)].width_95()
                                   for _, est, _ in d22 if est[n][1] is not None and est[n][2] is not None] or
                                  [np.nan])) for n in names}
        out["seconds"]["d22"] = time.monotonic() - t0
        out["d22"] = {"k": k_d22, "coverage_95": cover, "open_intervals": missing, "mean_width_relative": width}
        say(f"D22 profile intervals: 95 % coverage {cover} of {k_d22}")
        # NPE (needs the extra)
        ok, why = npe_mod.available()
        if ok:
            t0 = time.monotonic()
            fit = npe_mod.train(table, seed=SEED)
            npe = SbcResult(names, N_RANK_DRAWS)
            for i in range(k):
                post = fit.infer(s_obs[i], N_NPE_DRAWS, seed=SEED * 1000 + i)
                _add(npe, problem, theta[i], post, post.unit[:N_RANK_DRAWS], rng)
            out["seconds"]["npe"] = time.monotonic() - t0
            out["npe"] = {"table": npe.table(), "gate": gate(npe), "training": fit.info}
            say(f"NPE: {_line(out['npe'])}")
        else:
            out["npe"] = {"unavailable": why}
            say(f"NPE unavailable: {why}")
    finally:
        _STATE.clear()
        if tmp is not None:
            tmp.cleanup()
    gated = [m for m in ("abc_rejection", "npe") if "gate" in out.get(m, {})]
    out["passed"] = (not quick) and len(gated) == 2 and all(out[m]["gate"]["passed"] for m in gated)
    return out


def _line(r: dict[str, Any]) -> str:
    g = r["gate"]
    return "; ".join(f"{n}: 90 % coverage {v['coverage']} (region {v['region'][0]}-{v['region'][1]}), chi2 p "
                     f"{v['chi2_p']:.3f}, {'pass' if v['passed'] else 'FAIL'}" for n, v in g["parameters"].items())


def to_markdown(r: dict[str, Any]) -> str:
    lo, hi = binomial_region(r["k"], 0.9, 0.99)
    lines = [f"Datasets: {r['k']} ({r['growing']} grow to {GROWTH_FACTOR}x the initial count); reference table "
             f"{r['n_simulations']} simulations ({r['table_failed']} failed); acceptance {r['accept_fraction']:.1%}."
             + (" **Quick run: no gate verdict.**" if r["quick"] else ""), "",
             f"Gate region for the 90 % coverage count: {lo} to {hi} of {r['k']} (central 99 % of "
             f"Binomial({r['k']}, 0.9)); rank-histogram chi-square p >= 0.01.", "",
             "| method | parameter | 50 % | 80 % | 90 % | 95 % | chi-square p | mean 95 % width / prior | gate |",
             "|---|---|---|---|---|---|---|---|---|"]
    for key, label in (("abc_rejection", "ABC rejection"), ("npe", "NPE (SNPE-C, MAF)"),
                       ("abc_smc", "ABC-SMC (not gated)")):
        block = r.get(key, {})
        if "table" not in block:
            lines.append(f"| {label} | — | unavailable: {block.get('unavailable', 'not run')} | | | | | | |")
            continue
        t = block["table"]
        for n, row in t["parameters"].items():
            c = row["coverage"]
            verdict = ""
            if "gate" in block:
                verdict = "pass" if block["gate"]["parameters"][n]["passed"] else "**fail**"
            lines.append(f"| {label} | {n} | " + " | ".join(f"{c[str(int(lv * 100))]} of {t['k']}" for lv in LEVELS)
                         + f" | {row['chi2_p']:.3f} | {row['mean_width_95_relative_to_prior']:.2f} | {verdict} |")
    d = r["d22"]
    lines += ["", f"D22 profile-likelihood 95 % intervals (mean of {D22_REALISATIONS} realisations, not gated) on "
              f"{d['k']} datasets: " + ", ".join(f"{n} covered in {v} of {d['k']} (mean width / prior "
                                                   f"{d['mean_width_relative'][n]:.2f}; open intervals "
                                                   f"{d['open_intervals'][n]})" for n, v in d["coverage_95"].items())
              + ".", ""]
    secs = ", ".join(f"{k} {v:.0f} s" for k, v in r["seconds"].items())
    lines += [f"Run time: {secs}.", "",
              f"**Gate: {'passed' if r['passed'] else ('not judged (quick run)' if r['quick'] else 'failed')}.**", ""]
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    import sys

    res = run(quick="--quick" in sys.argv, jobs=4, progress=print)
    print(to_markdown(res))
