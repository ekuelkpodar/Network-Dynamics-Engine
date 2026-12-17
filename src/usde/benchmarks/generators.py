"""Generator-fitting recovery benchmark (WP-S2): known parameters, n in {200, 1000}, seeds 0-2.

Each case simulates a graph from a generator with known arguments (UNDE's generators, and
USDE's ``power_law_configuration_es``), fits the same generator with
``usde.structure.generators.fit_generator`` (parametric bootstrap of 30 graphs), and
checks the estimate against the truth with a pass condition fixed before the run (USDE
decision D-22):

* Erdős–Rényi (mean degree 6), Barabási–Albert (m = 3), random regular (k = 4): exact;
* directed random (mean degree 4): within 2 bootstrap standard errors and within 5 %;
* Watts–Strogatz (k = 6, p = 0.1): k exact, p within 0.03;
* power-law configuration (gamma = 2.5, k_min = 2): k_min exact, gamma within 0.15 at
  n = 1000 and 0.3 at n = 200;
* stochastic block model, 2 and 3 equal blocks, p_in = 0.1, p_out = 0.01 at n = 200 and
  p_in = 0.03, p_out = 0.003 at n = 1000: K exact, block-label agreement at least 0.95
  after matching, every block density within 3 bootstrap standard errors.

Run ``python -m usde.benchmarks.generators [--quick]`` to print a Markdown table.
No result in the documentation is typed by hand; they come from this module.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from unde.substrates.generators import (
    barabasi_albert,
    directed_random,
    erdos_renyi,
    random_regular,
    stochastic_block_model,
    watts_strogatz,
)
from unde.substrates.static import StaticGraph

from ..schemas import GeneratorFit
from ..structure import sbm
from ..structure.generators import power_law_configuration_es

N_BOOT = 30


def _sbm_truth(n: int, k: int) -> tuple[list[int], list[list[float]]]:
    p_in, p_out = (0.1, 0.01) if n <= 200 else (0.03, 0.003)
    sizes = [n // k] * (k - 1) + [n - (k - 1) * (n // k)]
    return sizes, [[p_in if i == j else p_out for j in range(k)] for i in range(k)]


@dataclass(frozen=True)
class Case:
    label: str
    generator: str
    truth: dict[str, Any]
    make: Callable[[int, int], StaticGraph]


CASES: tuple[Case, ...] = (
    Case("Erdős–Rényi", "erdos_renyi", {"mean_degree": 6.0}, lambda n, s: erdos_renyi(n, 6, seed=s)),
    Case("Barabási–Albert", "barabasi_albert", {"m": 3}, lambda n, s: barabasi_albert(n, 3, seed=s)),
    Case("random regular", "random_regular", {"k": 4}, lambda n, s: random_regular(n, 4, seed=s)),
    Case("directed random", "directed_random", {"mean_degree": 4.0}, lambda n, s: directed_random(n, 4, seed=s)),
    Case("Watts–Strogatz", "watts_strogatz", {"k": 6, "p": 0.1}, lambda n, s: watts_strogatz(n, 6, 0.1, seed=s)),
    Case("power-law configuration (USDE)", "power_law_configuration_es", {"gamma": 2.5, "k_min": 2},
         lambda n, s: power_law_configuration_es(n, 2.5, 2, seed=s)),
    Case("SBM, 2 blocks", "stochastic_block_model", {"K": 2},
         lambda n, s: stochastic_block_model(*_sbm_truth(n, 2), seed=s)),
    Case("SBM, 3 blocks", "stochastic_block_model", {"K": 3},
         lambda n, s: stochastic_block_model(*_sbm_truth(n, 3), seed=s)),
)


def _param(fit: GeneratorFit, name: str) -> Any:
    for p in fit.params:
        if p.name == name:
            return p
    raise KeyError(name)


def check(case: Case, n: int, fit: GeneratorFit, graph: StaticGraph) -> tuple[bool, str]:
    """Apply the case's pass condition; returns (passed, what was compared)."""
    if fit.status != "fitted":
        return False, f"not fitted: {fit.reason}"
    g = case.generator
    if g in ("erdos_renyi", "barabasi_albert", "random_regular"):
        (name, true), = case.truth.items()
        v = _param(fit, name).value
        return bool(v == true), f"{name} = {v:.6g} (truth {true})"
    if g == "directed_random":
        p = _param(fit, "mean_degree")
        ok = abs(p.value - 4.0) <= 0.05 * 4.0 and p.se is not None and abs(p.value - 4.0) <= 2 * p.se
        return bool(ok), f"mean degree {p.value:.4g}, SE {p.se:.3g}"
    if g == "watts_strogatz":
        k, p = _param(fit, "k").value, _param(fit, "p").value
        return bool(k == 6 and abs(p - 0.1) <= 0.03), f"k = {k}, p = {p:.4f}"
    if g == "power_law_configuration_es":
        gam, kmin = _param(fit, "gamma"), _param(fit, "k_min").value
        tol = 0.15 if n >= 1000 else 0.3
        return bool(kmin == 2 and abs(gam.value - 2.5) <= tol), f"gamma = {gam.value:.4f} (tol {tol}), k_min = {kmin}"
    # stochastic block model
    k_true = case.truth["K"]
    sizes, pm = _sbm_truth(n, k_true)
    k = _param(fit, "K").value
    if k != k_true:
        return False, f"K = {k} (truth {k_true})"
    assert fit.labels is not None
    agree, mapping = sbm.match(np.repeat(np.arange(k_true), sizes), np.asarray(fit.labels, dtype=np.int64))
    worst = 0.0
    for r in range(k):
        for s in range(r, k):
            p = _param(fit, f"p[{r},{s}]")
            truth = pm[mapping[r]][mapping[s]]
            if p.se is None or p.se <= 0:
                return False, f"p[{r},{s}] has no bootstrap SE"
            worst = max(worst, abs(p.value - truth) / p.se)
    return bool(agree >= 0.95 and worst <= 3.0), f"K = {k}, label agreement {agree:.3f}, worst abs(p - truth) / SE {worst:.2f}"


@dataclass
class Row:
    label: str
    n: int
    seed: int
    passed: bool
    detail: str
    warnings: list[str]
    seconds: float


def run(quick: bool = False, progress: Callable[[str], None] | None = None) -> list[Row]:
    from ..structure.generators import fit_generator

    say = progress or (lambda _m: None)
    rows = []
    for n in ((200,) if quick else (200, 1000)):
        for case in CASES:
            for seed in ((0,) if quick else (0, 1, 2)):
                t = time.perf_counter()
                graph = case.make(n, seed)
                fit = fit_generator(graph, case.generator, n_boot=10 if quick else N_BOOT, seed=seed)
                ok, detail = check(case, n, fit, graph)
                rows.append(Row(case.label, n, seed, ok, detail, [w.code for w in fit.warnings],
                                time.perf_counter() - t))
                say(f"{case.label} n={n} seed={seed}: {'pass' if ok else 'FAIL'} ({detail})")
    return rows


def to_markdown(rows: list[Row]) -> str:
    passed = sum(r.passed for r in rows)
    out = [f"{passed} of {len(rows)} cases pass.", "",
           "| generator | n | seed | recovered | estimate | warnings | seconds |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r.label} | {r.n} | {r.seed} | {'yes' if r.passed else '**no**'} | {r.detail} | "
                   f"{', '.join(r.warnings) or '—'} | {r.seconds:.1f} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":  # pragma: no cover
    print(to_markdown(run(quick="--quick" in sys.argv, progress=lambda m: print(m, file=sys.stderr))))
