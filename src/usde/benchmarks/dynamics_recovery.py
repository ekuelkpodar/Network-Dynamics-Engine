"""System-identification benchmark for D12: does the engine find known differential equations?

Data come from the synthetic-data factory (:mod:`usde.synthetic`); the ground truth is read
from the factory's manifest by this benchmark only — the engine never sees it. Every case is
run with D12's default configuration unless the row says otherwise (``config`` column);
per-system settings are separate rows, never silently merged into the default.

Grid (the full run):

* systems: logistic, Lotka–Volterra, Lorenz-63, Van der Pol, harmonic oscillator,
  Kermack–McKendrick SIR (USDE reference systems) and Lorenz-96 with 8 sites (UNDE PM-275);
* noise 0, 1, 5 and 10 % (Gaussian, sd a fraction of each column's sd), seeds 0, 1, 2,
  regular sampling, all states observed;
* at 1 % noise, seeds 0, 1, 2: irregular sampling (random times), and one hidden state
  (the last state of the system left out of the data);
* extra rows with a stated non-default setting (Van der Pol needs cubic terms: degree 3);
* extra rows for irregular sampling with the two documented ways round the refusal of
  the default derivative method (`resample=true`, `derivative=spline`), and for
  Lorenz-63 with 2001 instead of 1001 samples;
* extra rows for SIR on the epidemic phase only (data window t_end 60 instead of the reference
  120; the engine configuration is the default): over 120 the validation block lies in the
  settled tail, where even dI/dt = 0 fits within the noise.

Scores, per row:

* ``recovered``: for every observed state, the recommended equation has exactly the true
  set of monomials (no term missing, none extra). Both sides are expanded into
  polynomials in the states with SymPy (on our own expression trees, never on strings
  from data); a coefficient counts as present when its magnitude is above 1e-10. With a
  hidden state the true equations involve a variable that is not in the data, so
  structural recovery is impossible by construction and reported as ``n/a``.
* ``fp`` / ``fn``: extra and missing terms summed over the states.
* ``coef_err``: largest relative coefficient error over the true terms that were found.
* ``traj_nrmse`` (non-chaotic systems): the recommended model is simulated from the true
  initial state over the whole time span, on a regular grid of 1001 points, and compared with the
  noise-free trajectory: RMSE divided by the sd of the noise-free state, averaged over
  the observed states.
* ``invariant_err`` (chaotic systems: Lorenz-63, Lorenz-96): pointwise error is not
  meaningful after a few Lyapunov times, so the mean and sd of each state over the second
  half of the same simulation are compared with those of the noise-free trajectory:
  ``|Δmean|/sd + |Δsd|/sd``, averaged over the observed states.
* ``warnings``: codes of the warnings D12 raised.
* ``seconds``: wall time of the engine run.

Run ``python -m usde.benchmarks.dynamics_recovery [--quick]`` or ``usde bench --dynamics``.
No result in the documentation is typed by hand; they come from this module.
"""

from __future__ import annotations

import re
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

NOISE_LEVELS = (0.0, 0.01, 0.05, 0.10)
SEEDS = (0, 1, 2)
N_SAMPLES = 1001
SYSTEMS = ("logistic", "lotka-volterra", "lorenz-63", "van-der-pol", "harmonic", "km-sir", "unde-lorenz96")
CHAOTIC = ("lorenz-63", "unde-lorenz96")
#: a coefficient below this magnitude counts as absent when comparing term sets
PRESENT = 1e-10


@dataclass(frozen=True)
class DynCase:
    system: str
    noise: float
    seed: int
    irregular: bool = False
    hidden: bool = False
    options: dict[str, Any] = field(default_factory=dict)
    #: a data window other than the reference system's own ``t_end`` (a property of the data, not of D12)
    t_end: float | None = None
    #: a sample count other than N_SAMPLES (a property of the data)
    n_samples: int | None = None

    @property
    def config(self) -> str:
        parts = [f"{k}={v}" for k, v in sorted(self.options.items())]
        if self.t_end is not None:
            parts.append(f"data t_end={self.t_end:g}")
        if self.n_samples is not None:
            parts.append(f"data n={self.n_samples}")
        return ", ".join(parts) or "default"

    @property
    def sampling(self) -> str:
        return "irregular" if self.irregular else "regular"


def cases(quick: bool = False) -> list[DynCase]:
    """The benchmark grid (module docstring). ``quick``: 1 % noise, seed 0, regular, full observation."""
    if quick:
        return [DynCase(s, 0.01, 0) for s in SYSTEMS] + [DynCase("km-sir", 0.01, 0, t_end=60.0)]
    out = [DynCase(s, nz, sd) for s in SYSTEMS for nz in NOISE_LEVELS for sd in SEEDS]
    # Lorenz-96 is produced on UNDE's regular grid only (the factory refuses irregular sampling)
    out += [DynCase(s, 0.01, sd, irregular=True) for s in SYSTEMS if s != "unde-lorenz96" for sd in SEEDS]
    out += [DynCase(s, 0.01, sd, hidden=True) for s in SYSTEMS if s != "logistic" for sd in SEEDS]
    out += [DynCase("van-der-pol", nz, sd, options={"degree": 3}) for nz in (0.0, 0.01) for sd in SEEDS]
    # SIR over its reference window (t_end 120) spends the validation block in the settled tail; the same
    # default engine configuration on the epidemic phase only (t_end 60):
    out += [DynCase("km-sir", nz, sd, t_end=60.0) for nz in NOISE_LEVELS for sd in SEEDS]
    # irregular samples: the default derivative (Savitzky-Golay) refuses them by design; the two documented ways on
    out += [DynCase(s, 0.01, sd, irregular=True, options=o) for o in ({"resample": True}, {"derivative": "spline"})
            for s in SYSTEMS if s != "unde-lorenz96" for sd in SEEDS]
    # Lorenz-63 sampled twice as densely (the engine's own noise-free test uses 2001 samples)
    out += [DynCase("lorenz-63", nz, sd, n_samples=2001) for nz in (0.0, 0.01) for sd in SEEDS]
    return out


# ----------------------------------------------------------------- truth
def _states_and_truth(case: DynCase) -> tuple[list[str], dict[str, str], dict[str, float]]:
    """States, right-hand sides (as text written in this repository) and true parameter values."""
    from ..reference import systems as ref

    if case.system == "unde-lorenz96":
        sites, forcing = 8, 8.0
        rhs = {f"X{j}": f"(X{(j + 1) % sites} - X{(j - 2) % sites})*X{(j - 1) % sites} - X{j} + F"
               for j in range(sites)}
        return list(rhs), rhs, {"F": forcing}
    sysm = ref.get(case.system)
    return list(sysm.states), dict(sysm.rhs), {k: float(v) for k, v in sysm.params.items()}


def _poly(expr: Any, params: dict[str, float], states: list[str]) -> dict[tuple[int, ...], float]:
    """Monomial -> coefficient of an expression tree that is a polynomial in ``states``.

    Raises ``ValueError`` if it is not a polynomial in the states (e.g. a Fourier term).
    """
    import sympy as sp

    from ..expressions import to_sympy

    syms = [sp.Symbol(s) for s in states]
    e = to_sympy(expr).subs({sp.Symbol(k): sp.Float(v) for k, v in params.items()})
    e = sp.expand(e)
    try:
        p = sp.Poly(e, *syms)
    except sp.PolynomialError as err:
        raise ValueError(f"not a polynomial in the states: {err}") from err
    out: dict[tuple[int, ...], float] = {}
    for mon, c in p.terms():
        if not c.is_number:
            raise ValueError(f"coefficient {c} still has symbols")
        v = float(c)
        if abs(v) > PRESENT:
            out[tuple(int(m) for m in mon)] = v
    return out


def _monomial_text(mon: tuple[int, ...], states: list[str]) -> str:
    parts = [s if k == 1 else f"{s}^{k}" for s, k in zip(states, mon, strict=True) if k]
    return "*".join(parts) or "1"


# ----------------------------------------------------------------- one case
def run_case(case: DynCase, root: Path, progress: Callable[[str], None] = lambda m: None) -> dict[str, Any]:
    """Generate the data, run D12, score the recommendation against the manifest's truth."""
    from ..candidates import CandidateModel
    from ..datasets import DatasetStore
    from ..discovery.base import RunContext
    from ..discovery.catalogue import get_engine
    from ..expressions import parse
    from ..reference import systems as ref
    from ..reference import unde_systems as us
    from ..schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective
    from ..simulation.candidate import simulate_candidate
    from ..synthetic.generator import SyntheticSpec, generate, read_manifest

    states, rhs, params = _states_and_truth(case)
    observe = states[:-1] if case.hidden else None
    spec = SyntheticSpec(system=case.system, n_samples=case.n_samples or N_SAMPLES, noise=case.noise, irregular=case.irregular,
                         observe=observe, seed=case.seed, t_end=case.t_end)
    ds_id = (f"bench-{case.system}-n{round(case.noise * 100)}-s{case.seed}-{case.sampling[:3]}"
             f"{'-hid' if case.hidden else ''}"
             + "".join(f"-{k}{v}" for k, v in sorted(case.options.items()))
             + (f"-t{case.t_end:g}" if case.t_end is not None else "")
             + (f"-n{case.n_samples}" if case.n_samples is not None else ""))
    ds_id = re.sub(r"[^a-z0-9-]", "", ds_id.lower())[:64]
    store = DatasetStore(root / "datasets")
    generate(spec, dataset_id=ds_id, store=store)
    manifest = read_manifest(ds_id, root)  # ground truth: read by the benchmark only
    observed = list(manifest.observed)
    data = store.load(ds_id)

    cfg = DiscoveryConfiguration(
        engine_id="D12", dataset=DatasetRef(dataset_id=ds_id, version=manifest.dataset_version),
        objective=DiscoveryObjective(task="dynamics", time_column="t", states=observed),
        split="blocked", seed=case.seed, time_limit_s=600.0, options=dict(case.options))
    label = f"{case.system} noise={case.noise:g} seed={case.seed} {case.sampling}{' hidden' if case.hidden else ''}"
    progress(f"{label} [{case.config}]")
    row: dict[str, Any] = {"system": case.system, "noise": case.noise, "seed": case.seed,
                           "sampling": case.sampling, "observed": "all" if not case.hidden else f"hidden {states[-1]}",
                           "config": case.config}
    t0 = time.monotonic()
    try:
        res = get_engine("D12").run(data, cfg, RunContext())
    except Exception as e:  # a failure is a result: it goes in the table
        row.update(seconds=round(time.monotonic() - t0, 2), recovered=False, error=f"{type(e).__name__}: {e}")
        return row
    row["seconds"] = round(time.monotonic() - t0, 2)
    row["warnings"] = ", ".join(sorted({w.code for w in res.warnings}))
    cm_raw = res.details.get("candidate_model")
    if not cm_raw:
        row.update(recovered=False, error="no recommended model")
        return row
    model = CandidateModel.model_validate(cm_raw)
    trees = model.trees()
    pvals = {k: float(v) for k, v in model.param_values().items()}
    row["equations"] = "; ".join(f"d{k}/dt = {v}" for k, v in model.describe().items())

    # ---- structure and coefficients (only meaningful when every state is observed)
    if case.hidden:
        row.update(recovered=None, fp=None, fn=None, coef_err=None)
    else:
        fp = fn = 0
        errs: list[float] = []
        ok = True
        missing: list[str] = []
        extra: list[str] = []
        for s in observed:
            true = _poly(parse(rhs[s], variables=set(states) | set(params)), params, states)
            try:
                found = _poly(trees[s], pvals, states) if s in trees else {}
            except ValueError:
                ok = False
                extra.append(f"d{s}/dt not polynomial")
                continue
            m = set(true) - set(found)
            x = set(found) - set(true)
            fn += len(m)
            fp += len(x)
            missing += [f"d{s}/dt:{_monomial_text(k, states)}" for k in sorted(m)]
            extra += [f"d{s}/dt:{_monomial_text(k, states)}" for k in sorted(x)]
            ok = ok and not m and not x
            errs += [abs(found[k] - v) / abs(v) for k, v in true.items() if k in found]
        row.update(recovered=ok, fp=fp, fn=fn, coef_err=max(errs) if errs else None,
                   missing_terms=" ".join(missing), extra_terms=" ".join(extra))

    # ---- trajectory / invariant error against the noise-free trajectory
    if case.system == "unde-lorenz96":
        clean = us.lorenz96(8, 8.0, 10.0, N_SAMPLES, seed=case.seed)
    else:
        sysm = ref.get(case.system)
        clean = ref.simulate(case.system, np.linspace(0.0, case.t_end or sysm.t_end, N_SAMPLES))
    y0 = {s: float(clean.series[s][0]) for s in observed}
    try:
        sim = simulate_candidate(model, clean.t, y0=y0)
    except Exception as e:
        row.update(error=f"simulation: {type(e).__name__}: {e}")
        return row
    errs_t: list[float] = []
    errs_i: list[float] = []
    half = len(clean.t) // 2
    for s in observed:
        a = np.asarray(sim.series[s], np.float64)
        b = np.asarray(clean.series[s], np.float64)
        sd = float(np.std(b)) or 1.0
        if not np.all(np.isfinite(a)):
            errs_t.append(float("inf"))
            errs_i.append(float("inf"))
            continue
        errs_t.append(float(np.sqrt(np.mean((a - b) ** 2))) / sd)
        a2, b2 = a[half:], b[half:]
        errs_i.append((abs(float(np.mean(a2) - np.mean(b2))) + abs(float(np.std(a2) - np.std(b2)))) / sd)
    if case.system in CHAOTIC:
        row["invariant_err"] = float(np.mean(errs_i))
        row["traj_nrmse"] = None
    else:
        row["traj_nrmse"] = float(np.mean(errs_t))
        row["invariant_err"] = None
    if not sim.success:
        row["error"] = f"simulation stopped: {sim.message}"
    return row


def run(quick: bool = False, progress: Callable[[str], None] = lambda m: None) -> list[dict[str, Any]]:
    """Run the benchmark grid in a temporary data directory (deleted afterwards)."""
    rows = []
    with tempfile.TemporaryDirectory(prefix="usde-bench-dyn-") as d:
        for c in cases(quick):
            rows.append(run_case(c, Path(d), progress))
    return rows


# ----------------------------------------------------------------- tables
def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v).replace("|", "\\|")


def summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Recovery counts per (system, noise, sampling, observation, config)."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["system"], r["noise"], r["sampling"], r["observed"], r["config"]), []).append(r)
    out = []
    for (sysid, noise, sampling, obs, config), rs in groups.items():
        rec = [r for r in rs if r.get("recovered") is not None]
        out.append({"system": sysid, "noise": noise, "sampling": sampling, "observed": obs, "config": config,
                    "runs": len(rs),
                    "recovered": f"{sum(1 for r in rec if r['recovered'])}/{len(rec)}" if rec else "n/a",
                    "errors": sum(1 for r in rs if r.get("error"))})
    return out


def to_markdown(rows: list[dict[str, Any]]) -> str:
    """Summary table, then every run (failures included)."""
    scols = ["system", "noise", "sampling", "observed", "config", "runs", "recovered", "errors"]
    srows = summary(rows)
    md = ("### Summary\n\n| " + " | ".join(scols) + " |\n|" + "---|" * len(scols) + "\n"
          + "".join("| " + " | ".join(_fmt(r[c]) for c in scols) + " |\n" for r in srows))
    full = [r for r in rows if r.get("recovered") is not None]
    md += (f"\nStructure recovered (exact term set for every state) in {sum(1 for r in full if r['recovered'])} "
           f"of {len(full)} fully observed runs.\n\n")
    cols = ["system", "noise", "seed", "sampling", "observed", "config", "recovered", "fp", "fn", "coef_err",
            "traj_nrmse", "invariant_err", "warnings", "seconds", "missing_terms", "extra_terms", "error"]
    md += ("### Every run\n\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
           + "".join("| " + " | ".join(_fmt(r.get(c, "")) for c in cols) + " |\n" for r in rows))
    return md


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    rows = run(quick="--quick" in args, progress=lambda m: print(m, file=sys.stderr))
    print(to_markdown(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
