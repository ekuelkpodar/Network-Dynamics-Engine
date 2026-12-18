"""Laplacian renormalization group gate (WP-S7, D16 task laplacian-rg).

Graphs come from UNDE generators (built here only; the engine gets the graph alone), with
n = 1500 (1521 for the 39 x 39 grid), seeds 0-4. The engine runs with its default options
(rule halve, reduction 2, 4 steps), without the fingerprint (which does not enter the
verdict).

* **Invariance cases** (gated): an open 39 x 39 grid (node labels shuffled by the seed) and
  Barabási–Albert graphs with m = 1 should be "invariant under LRG"; Erdős–Rényi graphs
  with mean degree 4 and 6 should be "not invariant". A case passes when the verdict is the
  expected one.
* **Specific-heat cases** (gated): the plateau C1 of the 39 x 39 torus within 10 % of 1.0, and
  of the 11 x 11 x 11 torus within 10 % of 1.5 (C1 = d / 2 for a d-dimensional lattice).
* **Gate (fixed before the run, USDE decision D-27): at least 4 of 5 seeds pass for each
  invariance class, and both specific-heat cases pass.** The verdict thresholds were set on
  separate calibration graphs (seeds 100-102, n = 1000).
* For information, not gated: BA with m = 2 and 3, Watts–Strogatz (k = 6, p = 0.1), a
  two-block SBM, and the paper's rule (first peak of C) on BA m = 1 and ER.

Run ``python -m usde.benchmarks.lrg`` to print a Markdown table. No result in the
documentation is typed by hand; they come from this module.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SEEDS = (0, 1, 2, 3, 4)
GATE = 4
N = 1500
C1_TOL = 0.10
EXPECTED: dict[str, str] = {"grid_2d": "invariant under LRG", "ba_m1": "invariant under LRG",
                            "er_k4": "not invariant", "er_k6": "not invariant"}
INFO: dict[str, dict[str, Any]] = {
    "ba_m2": {}, "ba_m3": {}, "watts_strogatz": {}, "sbm_2": {},
    "ba_m1 (peak rule)": {"rule": "peak"}, "er_k4 (peak rule)": {"rule": "peak"},
}
TORI: dict[str, tuple[tuple[int, ...], float]] = {"torus_39x39": ((39, 39), 1.0), "torus_11x11x11": ((11, 11, 11), 1.5)}


def make(kind: str, seed: int) -> Any:
    """The benchmark graph ``kind`` (a UNDE StaticGraph)."""
    from unde.substrates import generators as gen
    from unde.substrates.static import StaticGraph

    base = kind.split(" ")[0]
    if base == "grid_2d":
        g = gen.lattice((39, 39), periodic=False)
        perm = np.random.default_rng(seed).permutation(g.n_nodes)
        a = g.to_scipy().tocoo()
        return StaticGraph.from_edges(g.n_nodes, perm[a.row], perm[a.col])
    if base.startswith("ba_m"):
        return gen.barabasi_albert(N, int(base[4:]), seed=seed)
    if base.startswith("er_k"):
        return gen.erdos_renyi(N, float(base[4:]), seed=seed)
    if base == "watts_strogatz":
        return gen.watts_strogatz(N, 6, 0.1, seed=seed)
    if base == "sbm_2":
        return gen.stochastic_block_model([N // 2, N - N // 2], [[8 / 750, 0.5 / 750], [0.5 / 750, 8 / 750]], seed=seed)
    raise ValueError(f"unknown benchmark graph {kind!r}")


@dataclass
class Row:
    kind: str
    seed: int
    expected: str | None
    label: str = ""
    n_nodes: list[int] = field(default_factory=list)
    mean_degree: list[float] = field(default_factory=list)
    shape_w1: list[float] = field(default_factory=list)
    c1: float | None = None
    decades: float | None = None
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    seconds: float = 0.0

    @property
    def gated(self) -> bool:
        return self.expected is not None

    @property
    def passed(self) -> bool:
        return self.error is None and self.label == self.expected


@dataclass
class TorusRow:
    kind: str
    expected: float
    c1: float | None
    decades: float | None
    seconds: float

    @property
    def passed(self) -> bool:
        return self.c1 is not None and abs(self.c1 - self.expected) <= C1_TOL * self.expected


def _case(kind: str, seed: int, options: dict[str, Any]) -> Row:
    from ..discovery.base import RunContext
    from ..discovery.structure.engine import StructureSelectionEngine
    from ..ingestion.readers import LoadedData
    from ..schemas import DataSchema, DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    row = Row(kind=kind, seed=seed, expected=EXPECTED.get(kind))
    t0 = time.perf_counter()
    try:
        g = make(kind, seed)
        cfg = DiscoveryConfiguration(engine_id="D16", dataset=DatasetRef(dataset_id="lrg-bench"),
                                     objective=DiscoveryObjective(task="laplacian-rg"), seed=seed,
                                     options={"fingerprint": 0, **options})
        res = StructureSelectionEngine().run(LoadedData(kind="network", schema=DataSchema(kind="network"), graph=g),
                                             cfg, RunContext())
        d = res.details
        row.label = d["invariance"]["label"]
        row.n_nodes = [s["n_nodes"] for s in d["scales"]]
        row.mean_degree = [s["mean_degree"] for s in d["scales"]]
        row.shape_w1 = [c["degree_shape_w1"] for c in d["invariance"]["comparisons"]]
        pl = d["specific_heat"]["plateau"]
        row.c1, row.decades = (pl["c1"], pl["decades"]) if pl else (None, None)
        row.warnings = sorted({w.code for w in res.warnings})
    except Exception as e:  # a failed case is a row, not a crash
        row.error = f"{type(e).__name__}: {e}"
    row.seconds = time.perf_counter() - t0
    return row


def _torus(kind: str) -> TorusRow:
    from unde.substrates.generators import lattice

    from ..structure.lrg import heat_curve, laplacian_spectrum, undirected_simple

    shape, expected = TORI[kind]
    t0 = time.perf_counter()
    lam, _ = laplacian_spectrum(undirected_simple(lattice(shape)))
    pl = heat_curve(lam).plateau
    return TorusRow(kind=kind, expected=expected, c1=pl["c1"] if pl else None, decades=pl["decades"] if pl else None,
                    seconds=time.perf_counter() - t0)


def run(quick: bool = False, progress: Callable[[str], None] = lambda m: None) -> dict[str, Any]:
    seeds = SEEDS[:1] if quick else SEEDS
    rows: list[Row] = []
    for kind in EXPECTED:
        for seed in seeds:
            progress(f"lrg: {kind} seed {seed}")
            rows.append(_case(kind, seed, {}))
    if not quick:
        for kind, opts in INFO.items():
            for seed in SEEDS[:2]:
                progress(f"lrg: {kind} seed {seed} (information)")
                rows.append(_case(kind, seed, opts))
    tori = []
    for kind in TORI:
        progress(f"lrg: {kind}")
        tori.append(_torus(kind))
    return {"rows": rows, "tori": tori}


def summary(res: dict[str, Any]) -> dict[str, Any]:
    rows: list[Row] = res["rows"]
    out: dict[str, Any] = {}
    for kind in EXPECTED:
        rs = [r for r in rows if r.kind == kind]
        out[kind] = {"passed": sum(r.passed for r in rs), "of": len(rs)}
    tori_ok = all(t.passed for t in res["tori"])
    full = all(v["of"] == len(SEEDS) for v in out.values())
    out["tori"] = tori_ok
    out["gate"] = full and tori_ok and all(v["passed"] >= GATE for k, v in out.items() if k in EXPECTED)
    out["quick"] = not full
    return out


def _f(x: float | None, d: int = 3) -> str:
    return "—" if x is None or x != x else f"{x:.{d}f}"


def to_markdown(res: dict[str, Any]) -> str:
    lines = ["| graph | seed | expected | verdict | nodes per scale | mean degree per scale | W1 of k/<k> (scales 1-3) "
             "| C1 | plateau (decades) | pass | warnings | seconds |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        verdict = ("**pass**" if r.passed else "**fail**") if r.gated else "info"
        lines.append(
            f"| {r.kind} | {r.seed} | {r.expected or '—'} | {r.label or r.error or '—'} | "
            f"{' → '.join(map(str, r.n_nodes))} | {' → '.join(f'{k:.2f}' for k in r.mean_degree)} | "
            f"{', '.join(f'{w:.3f}' for w in r.shape_w1) or '—'} | {_f(r.c1)} | {_f(r.decades, 2)} | {verdict} | "
            f"{', '.join(r.warnings)} | {r.seconds:.1f} |")
    lines += ["", "| lattice | expected C1 | C1 | plateau (decades) | pass | seconds |", "|---|---|---|---|---|---|"]
    for t in res["tori"]:
        lines.append(f"| {t.kind} | {t.expected:g} | {_f(t.c1)} | {_f(t.decades, 2)} | "
                     f"{'**pass**' if t.passed else '**fail**'} | {t.seconds:.1f} |")
    s = summary(res)
    parts = [f"{k}: {v['passed']} of {v['of']} pass" for k, v in s.items() if isinstance(v, dict)]
    lines.append("")
    lines.append("; ".join(parts) + f" (gate: at least {GATE} of {len(SEEDS)} each); specific heat: "
                 f"{'both pass' if s['tori'] else 'not both pass'} (within {C1_TOL:.0%} of d/2).")
    lines.append("")
    lines.append("Quick run: the gate is not evaluated." if s["quick"]
                 else f"**Gate: {'passed' if s['gate'] else 'failed'}.**")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    print(to_markdown(run(quick="--quick" in args, progress=lambda m: print(m, file=sys.stderr))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
