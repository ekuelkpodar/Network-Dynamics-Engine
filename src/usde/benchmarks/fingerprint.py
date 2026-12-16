"""Structure-fingerprint benchmark (WP-S1): closed-form checks and timings.

Two parts. First, the fingerprint of graphs whose patterns have closed forms (ring,
periodic square lattice, complete graph, star) is compared with those forms: spectral
radius, algebraic connectivity, clustering, diameter, mean shortest path, maximum core,
triangle counts and the NetLSD heat trace. A check passes when the value agrees to a
relative 1e-9 (absolute 1e-9 near zero). Second, the fingerprint is computed with default
settings (20 rewired nulls, 100 bootstrap samples, NetLSD with 150 eigenvalues from each
end above 2,000 nodes) on seeded Erdős–Rényi (mean degree 10) and Barabási–Albert
(``m = 5``) graphs with about 1e3, 1e4 and 1e5 edges, seeds 0–2, and the time of each part
is reported, with the degree-tail verdict and any part that was not run. Times are wall
clock on one machine with ``OPENBLAS_NUM_THREADS`` as set by the caller.

Run ``python -m usde.benchmarks.fingerprint [--quick]`` to print a Markdown table.
No result in the documentation is typed by hand; they come from this module.
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from unde.substrates.generators import barabasi_albert, complete, erdos_renyi, lattice, ring, star

from ..schemas import StructureFingerprint
from ..structure import compute_fingerprint

TOL = 1e-9


@dataclass
class Check:
    name: str
    expected: float
    got: float | None

    @property
    def passed(self) -> bool:
        if self.got is None:
            return False
        return abs(self.got - self.expected) <= TOL * max(1.0, abs(self.expected))


@dataclass
class ExactRow:
    graph: str
    n: int
    m: int
    checks: list[Check]
    seconds: float

    @property
    def failed(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]


@dataclass
class TimingRow:
    graph: str
    seed: int
    n: int
    m: int
    seconds: dict[str, float]
    verdict: str
    alpha: float | None
    not_run: list[str] = field(default_factory=list)


def _count(fp: StructureFingerprint, kind: str, cls: str) -> float | None:
    for s in fp.significance:
        if s.kind == kind and cls in s.classes:
            c = s.counts[s.classes.index(cls)]
            return None if c is None else float(c)
    return None


def _heat(fp: StructureFingerprint, t_index: int) -> float | None:
    if fp.heat_trace is None:
        return None
    v = fp.heat_trace.trace[t_index]
    return None if v is None else float(v)


def _f(x: object) -> float | None:
    return None if x is None else float(x)  # type: ignore[arg-type]


def exact_checks(kind: str, n: int, *, seed: int = 0, n_null: int = 2) -> tuple[ExactRow, StructureFingerprint]:
    """The fingerprint of a closed-form graph and its checks. ``kind``: ring, lattice, complete, star.

    For ``lattice`` the graph is the periodic ``n x n`` square lattice.
    """
    t0 = time.perf_counter()
    if kind == "ring":
        g = ring(n)
        nn = n
        ev = 1 - np.cos(2 * np.pi * np.arange(n) / n)
        msp = (n + 1) / 4 if n % 2 else n * n / (4 * (n - 1))
        expect = {"spectral radius": 2.0, "algebraic connectivity": 2 - 2 * math.cos(2 * math.pi / n),
                  "average clustering": 0.0, "transitivity": 0.0, "diameter": float(n // 2),
                  "mean shortest path": msp, "max core": 2.0, "triangles": 0.0, "open triads": float(n)}
    elif kind == "lattice":
        g = lattice((n, n), periodic=True)
        nn = n * n
        one = 1 - np.cos(2 * np.pi * np.arange(n) / n)
        lap = (np.add.outer(one, one) / 2).ravel()  # normalized Laplacian of a 4-regular graph
        ev = lap
        ring_sum = sum(min(i, n - i) for i in range(n))
        expect = {"spectral radius": 4.0, "algebraic connectivity": 2 - 2 * math.cos(2 * math.pi / n),
                  "average clustering": 0.0, "transitivity": 0.0, "diameter": float(2 * (n // 2)),
                  "mean shortest path": 2 * n * ring_sum / (nn - 1), "max core": 4.0, "triangles": 0.0}
    elif kind == "complete":
        g = complete(n)
        nn = n
        ev = np.r_[0.0, np.full(n - 1, n / (n - 1))]
        expect = {"spectral radius": float(n - 1), "algebraic connectivity": float(n), "average clustering": 1.0,
                  "transitivity": 1.0, "diameter": 1.0, "mean shortest path": 1.0, "max core": float(n - 1),
                  "triangles": float(math.comb(n, 3)), "open triads": 0.0, "modularity": 0.0,
                  "communities": 1.0}
    elif kind == "star":
        g = star(n)
        nn = n
        ev = np.r_[0.0, np.ones(n - 2), 2.0]
        expect = {"spectral radius": math.sqrt(n - 1), "algebraic connectivity": 1.0, "transitivity": 0.0,
                  "degree assortativity": -1.0, "diameter": 2.0, "mean shortest path": 2 - 2 / n,
                  "max core": 1.0, "triangles": 0.0, "open triads": float(math.comb(n - 1, 2))}
    else:
        raise ValueError(f"unknown closed-form graph {kind!r}")
    fp = compute_fingerprint(g, seed=seed, n_null=n_null, n_boot=0)
    got = {"spectral radius": _f(fp.spectral_radius), "algebraic connectivity": _f(fp.algebraic_connectivity),
           "average clustering": _f(fp.average_clustering), "transitivity": _f(fp.transitivity),
           "degree assortativity": _f(fp.degree_assortativity), "diameter": _f(fp.diameter_lower_bound),
           "mean shortest path": _f(fp.mean_shortest_path), "max core": float(fp.max_core),
           "triangles": _count(fp, "undirected-3", "triangle"), "open triads": _count(fp, "undirected-3", "open triad"),
           "modularity": _f(fp.modularity), "communities": float(fp.n_communities)}
    checks = [Check(k, float(v), got[k]) for k, v in expect.items()]
    assert fp.heat_trace is not None
    for i in (0, 125, 249):
        t = fp.heat_trace.times[i]
        checks.append(Check(f"heat trace h({t:.3g})", float(np.exp(-t * ev).sum()), _heat(fp, i)))
    return ExactRow(kind, nn, g.n_edges, checks, time.perf_counter() - t0), fp


EXACT_CASES = (("ring", 50), ("lattice", 10), ("complete", 20), ("star", 30))
#: (label, generator, nodes) giving about 1e3, 1e4 and 1e5 edges
SIZES = ((1_000, 200), (10_000, 2_000), (100_000, 20_000))


def run(quick: bool = False, progress: Callable[[str], None] | None = None) -> tuple[list[ExactRow], list[TimingRow]]:
    say = progress or (lambda _m: None)
    exact = []
    for kind, n in EXACT_CASES:
        row, _ = exact_checks(kind, n)
        say(f"exact {kind}: {len(row.checks) - len(row.failed)}/{len(row.checks)} checks pass")
        exact.append(row)
    sizes = SIZES[:2] if quick else SIZES
    seeds = (0,) if quick else (0, 1, 2)
    timing = []
    for _, n in sizes:
        for label in ("Erdős–Rényi <k>=10", "Barabási–Albert m=5"):
            for seed in seeds:
                g = erdos_renyi(n, 10, seed=seed) if label.startswith("Erd") else barabasi_albert(n, 5, seed=seed)
                fp = compute_fingerprint(g, seed=seed)
                assert fp.degree is not None
                timing.append(TimingRow(label, seed, g.n_nodes, g.n_edges, dict(fp.seconds), fp.degree.verdict,
                                        _f(fp.degree.alpha), list(fp.not_run)))
                say(f"{label} n={g.n_nodes} seed={seed}: {fp.seconds['total']:.1f} s")
    return exact, timing


def to_markdown(result: tuple[list[ExactRow], list[TimingRow]]) -> str:
    exact, timing = result
    out = ["### Closed-form checks", "", "| graph | nodes | edges | checks passed | failed |", "|---|---|---|---|---|"]
    for r in exact:
        failed = ", ".join(f"{c.name} (expected {c.expected:.6g}, got {c.got})" for c in r.failed) or "—"
        out.append(f"| {r.graph} | {r.n} | {r.m} | {len(r.checks) - len(r.failed)}/{len(r.checks)} | {failed} |")
    parts = ("degree", "spectral", "heat_trace", "local", "paths", "communities", "nulls", "total")
    out += ["", "### Timings (seconds, default settings)", "",
            "| graph | seed | nodes | edges | " + " | ".join(parts) + " | degree-tail verdict (alpha) | not run |",
            "|---|---|---|---|" + "---|" * len(parts) + "---|---|"]
    for t in timing:
        secs = " | ".join(f"{t.seconds.get(p, 0.0):.2f}" for p in parts)
        alpha = "" if t.alpha is None else f" ({t.alpha:.2f})"
        nr = "; ".join(x.split(":")[0] for x in t.not_run if not x.startswith("directed")) or "—"
        out.append(f"| {t.graph} | {t.seed} | {t.n} | {t.m} | {secs} | {t.verdict}{alpha} | {nr} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":  # pragma: no cover
    print(to_markdown(run(quick="--quick" in sys.argv, progress=lambda m: print(m, file=sys.stderr))))
