"""Symbolic-recovery benchmark for D11: does the engine find known equations in seeded data?

Nine cases, each with a true expression, a sampling range, a sample size and a noise
level (Gaussian, a stated fraction of the standard deviation of the noiseless target).
For each case the engine runs on a random 60/20/20 split and the benchmark records:

* ``recovered``: the recommended equation has the true *structure*. Structure is
  compared with SymPy: every floating-point constant (free or fitted) of both
  expressions is replaced by one symbol ``c``, both are simplified, and the
  difference must simplify to zero. Fixed integers (the 2 in ``x**2``, the 1 in a
  logistic) stay, so ``c*x**2`` and ``c*x**3`` differ but ``2.1*x + 0.9`` and
  ``c + c*x`` match.
* ``on_front``: some Pareto-front member has the true structure.
* ``nrmse_inside`` / ``nrmse_beyond``: RMSE of the recommendation against the
  noiseless truth on fresh points inside the sampled range and beyond its upper end
  (up to half a range further), divided by the standard deviation of the noiseless
  target inside the range.

The sinusoid case is written in the template's parametrisation ``a*sin(w*x + p) + d``.
The "power + decay" case ``a*x**b*exp(-c*x)`` is outside every template family and is
included as a hard case: it can only be recovered by gplearn (or PySR).

Run ``python -m usde.benchmarks.symbolic_recovery [--quick]`` to print a Markdown
table. No result in the documentation is typed by hand; they come from this module.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..discovery.base import RunContext
from ..discovery.symbolic.engine import SymbolicRegressionEngine
from ..expressions import Expr, from_dict, parse, to_sympy
from ..expressions.evaluate import evaluate
from ..ingestion.readers import LoadedData
from ..schemas import DataSchema, DatasetRef, DiscoveryConfiguration, DiscoveryObjective, Variable

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Case:
    """One benchmark case: a true equation, how its inputs are sampled, and the noise."""

    name: str
    #: the true equation; decimal literals are the true constants, integers are structure
    truth: str
    #: input name -> (low, high) of the uniform sampling range
    ranges: dict[str, tuple[float, float]]
    n: int
    #: noise standard deviation as a fraction of the noiseless target's standard deviation
    noise: float
    seed: int


CASES: tuple[Case, ...] = (
    Case("linear", "2.5*x - 1.5", {"x": (0.0, 5.0)}, 200, 0.01, 1),
    Case("quadratic", "1.5*x**2 - 1.2*x + 0.5", {"x": (-2.0, 2.0)}, 200, 0.01, 2),
    Case("exponential", "2.2*exp(0.7*x)", {"x": (0.0, 3.0)}, 200, 0.01, 3),
    Case("power law", "3.1*x**1.5", {"x": (0.5, 4.0)}, 200, 0.01, 4),
    Case("logistic", "5.2/(1 + exp(-2.3*(x - 1.1)))", {"x": (-2.0, 4.0)}, 200, 0.01, 5),
    Case("sinusoid", "2.1*sin(1.5*x + 0.3) + 1.2", {"x": (0.0, 10.0)}, 300, 0.01, 6),
    Case("interaction", "1.7*x1*x2", {"x1": (0.5, 3.0), "x2": (0.5, 3.0)}, 200, 0.01, 7),
    Case("inverse square", "4.3/x**2", {"x": (0.5, 3.0)}, 200, 0.01, 8),
    Case("power + decay", "2.4*x**1.5*exp(-0.8*x)", {"x": (0.2, 6.0)}, 300, 0.01, 9),
)

#: the quick run leaves out the hard case, which only the (slow) gplearn backend could recover
QUICK_CASES = ("linear", "quadratic", "exponential", "power law", "logistic", "sinusoid", "interaction",
               "inverse square")


def same_structure(a: Expr, b: Expr) -> bool:
    """Whether ``a`` and ``b`` have the same structure once every float constant is one symbol ``c``."""
    import sympy as sp

    c = sp.Symbol("c")

    def norm(e: Expr) -> Any:
        s = to_sympy(e)
        return sp.simplify(s.xreplace({f: c for f in s.atoms(sp.Float)}))

    na, nb = norm(a), norm(b)
    if na == nb:
        return True
    return bool(sp.simplify(na - nb) == 0)


def _sample(case: Case, rng: np.random.Generator, n: int, beyond: bool) -> dict[str, FloatArray]:
    out = {}
    for k, (lo, hi) in case.ranges.items():
        if beyond:
            lo, hi = hi, hi + 0.5 * (hi - lo)
        out[k] = rng.uniform(lo, hi, n)
    return out


def make_data(case: Case) -> tuple[pd.DataFrame, Expr]:
    """The seeded data set of ``case`` (inputs and noisy target ``y``) and the true expression."""
    truth = parse(case.truth, variables=set(case.ranges))
    rng = np.random.default_rng(case.seed)
    env = _sample(case, rng, case.n, beyond=False)
    clean = evaluate(truth, env)
    y = clean + rng.normal(0.0, case.noise * float(np.std(clean)), case.n)
    return pd.DataFrame({**env, "y": y}), truth


def run_case(case: Case, backends: list[str], n_bootstrap: int, gplearn_generations: int = 20,
             progress: Callable[[str], None] = lambda m: None) -> dict[str, Any]:
    """Run D11 on one case and score the result against the truth."""
    frame, truth = make_data(case)
    data = LoadedData(kind="table", frame=frame, schema=DataSchema(
        kind="table", n_rows=len(frame), variables=[Variable(name=c, dtype="numeric") for c in frame.columns]))
    cfg = DiscoveryConfiguration(
        engine_id="D11", dataset=DatasetRef(dataset_id=f"bench-{case.name}", version="0"),
        objective=DiscoveryObjective(task="symbolic-regression", target="y", inputs=list(case.ranges)),
        backends=backends, split="random", seed=0,
        options={"n_bootstrap": n_bootstrap, "gplearn_generations": gplearn_generations})
    progress(f"{case.name}: running D11 with {', '.join(backends)}")
    t0 = time.monotonic()
    res = SymbolicRegressionEngine().run(data, cfg, RunContext())
    seconds = time.monotonic() - t0
    rec = next(c for c in res.candidates if c.id == res.recommended_id)
    rec_expr = from_dict(rec.expression)
    front = [from_dict(c.expression) for c in res.candidates if c.on_pareto_front]

    rng = np.random.default_rng(case.seed + 1000)
    inside = _sample(case, rng, 500, beyond=False)
    beyond = _sample(case, rng, 500, beyond=True)
    y_in, y_out = evaluate(truth, inside), evaluate(truth, beyond)
    sd = float(np.std(y_in))

    def nrmse(env: dict[str, FloatArray], y: FloatArray) -> float | None:
        p = np.broadcast_to(evaluate(rec_expr, env), y.shape)
        v = float(np.sqrt(np.mean((p - y) ** 2))) / sd
        return v if np.isfinite(v) else None

    return {
        "case": case.name, "truth": case.truth, "n": case.n, "noise": case.noise,
        "backends": ", ".join(backends), "recommended": rec.infix, "complexity": rec.complexity,
        "recovered": same_structure(rec_expr, truth),
        "on_front": any(same_structure(e, truth) for e in front),
        "selection_rate": rec.selection_rate,
        "nrmse_inside": nrmse(inside, y_in), "nrmse_beyond": nrmse(beyond, y_out),
        "seconds": round(seconds, 2),
    }


def run(quick: bool = False, progress: Callable[[str], None] = lambda m: None) -> list[dict[str, Any]]:
    """Run the benchmark. ``quick``: templates and sparse only, 10 bootstrap resamples and the
    eight cases other than "power + decay" (well under a minute); otherwise all nine cases with gplearn
    and 50 resamples."""
    if quick:
        cases = [c for c in CASES if c.name in QUICK_CASES]
        return [run_case(c, ["templates", "sparse"], 10, progress=progress) for c in cases]
    return [run_case(c, ["templates", "sparse", "gplearn"], 50, progress=progress) for c in CASES]


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v).replace("|", "\\|")


def to_markdown(rows: list[dict[str, Any]]) -> str:
    """The benchmark rows as a Markdown table."""
    cols = ["case", "truth", "n", "noise", "recovered", "on_front", "recommended", "complexity",
            "selection_rate", "nrmse_inside", "nrmse_beyond", "seconds", "backends"]
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |\n" for r in rows)
    n_rec = sum(1 for r in rows if r["recovered"])
    return head + body + f"\nRecovered (recommended equation has the true structure): {n_rec} of {len(rows)}.\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    rows = run(quick="--quick" in args, progress=lambda m: print(m, file=sys.stderr))
    print(to_markdown(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
