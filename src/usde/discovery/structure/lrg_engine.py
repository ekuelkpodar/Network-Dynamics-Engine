"""D16, task ``laplacian-rg``: how a network looks across scales (WP-S7, decision D-27).

Steps (:mod:`usde.structure.lrg`):

1. the largest connected component, its Laplacian spectrum, entropy and specific-heat curve;
2. Kadanoff coarse-graining steps (best-partner supernodes; by default each step at least
   halves the nodes), each scale with its spectrum, curve, degree statistics and, optionally,
   its WP-S1 structure fingerprint;
3. the invariance verdict: are the mean degree and the shape of the degree distribution
   kept across scales, and is the specific heat flat over a decade of tau?

The verdict is a candidate description of the graph (``evidence_status = "candidate"``); the
coarse-grained graphs are inferred. Nothing is added to UNDE.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp

from ...schemas import (
    BackendRun,
    Compatibility,
    DiscoveryConfiguration,
    DiscoveryResult,
    DiscoveryWarning,
    ResourceEstimate,
)
from ..base import RunContext, opt_float, opt_int, opt_str

if TYPE_CHECKING:
    from unde.substrates.static import StaticGraph

    from ...ingestion.readers import LoadedData

ENGINE_ID = "D16"
TASK = "laplacian-rg"
FEW_NODES = 100
#: coarse-grained graphs up to this many nodes keep their edge list in the result (for saving)
EDGES_MAX_NODES = 2500

OPTIONS: dict[str, str] = {
    "steps": "laplacian-rg: coarse-graining steps (default 4, 1 to 8)",
    "rule": "laplacian-rg: scale of each step, halve (smallest tau that divides the nodes by 'reduction'; default) "
            "or peak (the first peak of the specific heat, as in the paper)",
    "reduction": "laplacian-rg: node reduction per step for rule halve (default 2, 1.2 to 10)",
    "fingerprint": "laplacian-rg: 1 to compute the WP-S1 structure fingerprint of every scale (default), 0 to skip",
    "n_null": "laplacian-rg: degree-preserving rewirings in each fingerprint (default 5, 0 to 50)",
}
LIMITATIONS = [
    "exact spectrum only: graphs (largest component) above 5000 nodes are refused",
    "undirected, unweighted topology only: direction and weights are ignored",
    "the block rule (each node joins its strongest partner) and the halving step are choices of this implementation; "
    "the paper leaves the grouping open, and another rule gives other coarse-grained graphs",
    "vertex-transitive graphs (rings, tori, complete graphs) never coarse-grain: every rho_ii is equal and rho_ij < "
    "rho_ii, so no pair reaches rho' >= 1",
    "the invariance thresholds were set on calibration graphs (2D grid, BA m = 1, ER, BA m = 2, Watts-Strogatz at "
    "n = 1000); other classes are untested",
]
ASSUMPTIONS = [
    "the graph is completely observed",
    "only the largest connected component is analysed",
    "a coarse-grained node keeps every link of its members; the coarse graphs are unweighted",
    "scale invariance is judged from the mean degree, the distribution of k/<k> and the specific heat; other "
    "patterns (the fingerprint drift) are reported, not judged",
]
RANKING_RULE = "no ranking: one verdict (invariant under LRG, not invariant, mixed) with its reasons"


def options(config: DiscoveryConfiguration) -> dict[str, Any]:
    from ...structure.lrg import RULES

    o = dict(config.options)
    unknown = set(o) - set(OPTIONS)
    if unknown:
        raise ValueError(f"unknown option(s) {sorted(unknown)}; laplacian-rg accepts {sorted(OPTIONS)}")
    return {"steps": opt_int(o, "steps", 4, 1, 8),
            "rule": opt_str(o, "rule", "halve", set(RULES)),
            "reduction": opt_float(o, "reduction", 2.0, 1.2, 10.0),
            "fingerprint": bool(opt_int(o, "fingerprint", 1, 0, 1)),
            "n_null": opt_int(o, "n_null", 5, 0, 50)}


def _static(a: sp.csr_array) -> StaticGraph:
    from unde.substrates.static import StaticGraph

    return StaticGraph.from_scipy(a, directed=False, weighted=False)


def _rewired_spread(g0: StaticGraph, seed: int, n_null: int) -> dict[str, float]:
    """Per-pattern spread of the fingerprints of three degree-preserving rewirings of ``g0``."""
    from unde.substrates.static import StaticGraph

    from ...structure._graph import to_igraph
    from ...structure.fingerprint import compute_fingerprint, ensemble_spread
    from ...structure.motifs import null_seeds, rewired

    base = to_igraph(g0, weights=False)
    fps = []
    for s in null_seeds(seed + 2707, 3):
        h = rewired(base, 10.0, s)
        e = np.asarray(h.get_edgelist(), dtype=np.int64).reshape(-1, 2)
        fps.append(compute_fingerprint(StaticGraph.from_edges(g0.n_nodes, e[:, 0], e[:, 1]), seed=seed,
                                       n_null=n_null, n_boot=0))
    return ensemble_spread(fps)


class LaplacianRGEngine:
    """D16's Laplacian renormalization group (dispatched by task from :class:`StructureSelectionEngine`)."""

    def check_compatibility(self, data: LoadedData, config: DiscoveryConfiguration) -> Compatibility:
        from ...structure.lrg import MAX_NODES, largest_component, undirected_simple

        reasons: list[str] = []
        warnings: list[str] = []
        g = data.graph
        if data.kind != "network" or g is None:
            reasons.append(f"the Laplacian renormalization group needs a graph (edge list, GraphML, GEXF or GML), "
                           f"got {data.kind}")
        try:
            options(config)
        except ValueError as e:
            reasons.append(str(e))
        if g is not None:
            if g.n_edges == 0:
                reasons.append("the graph has no edges")
            else:
                a, _, n_comp = largest_component(undirected_simple(g))
                n = a.shape[0]
                if n < 3:
                    reasons.append(f"the largest connected component has {n} nodes; at least 3 are needed")
                if n > MAX_NODES:
                    reasons.append(f"the Laplacian renormalization group is limited to {MAX_NODES} nodes in the largest "
                                   f"component ({n} given): it needs the full eigendecomposition, O(N^3) time and "
                                   "N^2 memory")
                if n_comp > 1:
                    warnings.append(f"disconnected: {n_comp} components; only the largest ({n} nodes) is analysed")
            if g.directed:
                warnings.append("directed-ignored: the graph is directed; links are taken as undirected")
            if g.weights is not None:
                warnings.append("weights-ignored: the graph is weighted; its topology is analysed")
        return Compatibility(engine_id=ENGINE_ID, compatible=not reasons, reasons=reasons, warnings=warnings)

    def estimate_resources(self, data: LoadedData, config: DiscoveryConfiguration) -> ResourceEstimate:
        try:
            o = options(config)
        except ValueError:
            o = options(config.model_copy(update={"options": {}}))
        n = 1 if data.graph is None else max(1, data.graph.n_nodes)
        eig = 0.3 * (n / 1000) ** 3
        step = 40 * 0.02 * (n / 1000) ** 3  # about 40 tau values tried per halving step
        fp = (1.0 + 0.2 * o["n_null"]) * (n / 1000) ** 1.2 if o["fingerprint"] else 0.0
        secs = (eig + step + fp) * 2.0 + (3 * fp if o["fingerprint"] else 0.0)
        return ResourceEstimate(seconds=round(secs, 1), memory_mb=round(60 + n * n * 8 * 4 / 1e6, 1),
                                notes=["dense eigendecomposition at every scale; scales shrink geometrically"])

    def run(self, data: LoadedData, config: DiscoveryConfiguration, ctx: RunContext) -> DiscoveryResult:
        from ...structure.fingerprint import (
            compute_fingerprint,
            fingerprint_distance,
            pattern_vector,
        )
        from ...structure.lrg import (
            COMPARED_STEPS,
            MEAN_DEGREE_TOL,
            PLATEAU_BAND,
            PLATEAU_DECADES,
            SHAPE_TOL,
            flow,
            invariance,
        )

        compat = self.check_compatibility(data, config)
        if not compat.compatible:
            raise ValueError("; ".join(compat.reasons))
        o = options(config)
        g = data.graph
        assert g is not None
        seed = config.seed
        t0 = time.perf_counter()
        warns: list[DiscoveryWarning] = []
        if g.directed:
            warns.append(DiscoveryWarning(code="directed-ignored", severity="info",
                                          message="the graph is directed; links are taken as undirected"))
        if g.weights is not None:
            warns.append(DiscoveryWarning(code="weights-ignored", severity="info",
                                          message="the graph is weighted; its topology is analysed"))

        def fingerprint(sg: StaticGraph, step: int) -> Any:
            ctx.report(min(0.9, 0.05 + 0.8 * step / (o["steps"] + 1)), f"scale {step}: structure fingerprint")
            return compute_fingerprint(sg, seed=seed, n_null=o["n_null"], n_boot=0)

        def progress(f: float, m: str) -> None:
            ctx.report(0.8 * f, m)

        def cancelled() -> bool:
            ctx.check()
            return False

        ctx.report(0.0, "spectrum of the largest connected component")
        fl = flow(g, steps=o["steps"], rule=o["rule"], reduction=o["reduction"],
                  fingerprint=fingerprint if o["fingerprint"] else None, progress=progress, cancelled=cancelled)
        if fl.n_components > 1:
            warns.append(DiscoveryWarning(code="disconnected", message=(
                f"the graph has {fl.n_components} connected components; only the largest ({fl.scales[0].n_nodes} "
                f"of {g.n_nodes} nodes) is analysed")))
        if fl.scales[0].n_nodes < FEW_NODES:
            warns.append(DiscoveryWarning(code="few-nodes", message=(
                f"only {fl.scales[0].n_nodes} nodes: few scales fit between a node and the whole graph")))
        for code, msg in fl.warnings:
            warns.append(DiscoveryWarning(code=code, message=msg))
        verdict = invariance(fl)
        if len(fl.scales) - 1 < COMPARED_STEPS:
            warns.append(DiscoveryWarning(code="few-scales", message=(
                f"only {len(fl.scales) - 1} coarse-grained scale(s) (the verdict compares up to {COMPARED_STEPS}); "
                f"the flow stopped: {fl.stopped}")))

        warns.append(DiscoveryWarning(code="lrg-gate-failed", severity="info", message=(
            "the WP-S7 gate failed on one item: the specific-heat plateau of an 11 x 11 x 11 torus is 1.86, not d/2 = "
            "1.5 (it is 1.03 for a 39 x 39 torus, as expected); read C1 as a description, not as a dimension. The "
            "invariance verdicts were right on 5 of 5 graphs of each class (2D grid, BA m = 1, ER mean degree 4 and 6; "
            "usde bench --lrg; docs/BENCHMARKS_DISCOVERY.md)")))
        drift: dict[str, Any] = {}
        if o["fingerprint"] and fl.scales[0].fingerprint is not None:
            ctx.report(0.9, "fingerprint spread of three rewirings of scale 0")
            for sc in fl.scales:
                if sc.fingerprint is not None:
                    sc.patterns = pattern_vector(sc.fingerprint)
            spread = _rewired_spread(_static(fl.scales[0].adjacency), seed, o["n_null"])
            p0 = fl.scales[0].patterns
            for sc in fl.scales[1:]:
                if not sc.patterns:
                    continue
                keys = sorted(set(p0) & set(sc.patterns) & set(spread))
                z = {k: (sc.patterns[k] - p0[k]) / spread[k] for k in keys}
                worst = sorted(z, key=lambda k: -abs(z[k]))[:5]
                drift[str(sc.step)] = {
                    "distance": float(fingerprint_distance(p0, sc.patterns, spread)) if keys else None,
                    "z": z, "largest": [{"pattern": k, "z": z[k]} for k in worst]}

        kept = fl.kept_nodes
        membership: list[list[int]] = []
        current = np.arange(kept.size, dtype=np.int64)
        scales_out = []
        for sc in fl.scales:
            row = sc.as_dict()
            if sc.step > 0 and sc.n_nodes <= EDGES_MAX_NODES:
                coo = sp.triu(sc.adjacency, k=1).tocoo()
                row["edges"] = np.column_stack([coo.row, coo.col]).astype(int).tolist()
            scales_out.append(row)
            if sc.coarse is not None:
                current = sc.coarse.labels[current]
                membership.append(current.tolist())
        pl = fl.scales[0].curve.plateau
        ctx.report(1.0, "done")
        details = {
            "task": TASK,
            "method": "Laplacian renormalization group (Villegas, Gili, Caldarelli & Gabrielli, Nature Physics 19, 445, "
                      "2023): density matrix exp(-tau L)/Z of the combinatorial Laplacian, entropy and specific heat "
                      "C = -dS/dlog tau; real-space Kadanoff steps with best-partner supernodes (rho' = rho_ij / "
                      f"min(rho_ii, rho_jj) >= 1), rule {o['rule']}"
                      + (f" (reduction {o['reduction']:g})" if o["rule"] == "halve" else ""),
            "null_model": "degree-preserving rewirings, only to scale the fingerprint drift (three rewirings of scale 0, "
                          "seeds from SeedSequence(seed + 2707)); the verdict uses no null model",
            "seed": seed,
            "assumptions": list(ASSUMPTIONS),
            "options": o,
            "observed": {"graph_hash": g.fingerprint(), "n_nodes": g.n_nodes, "n_edges": g.n_edges,
                         "components": fl.n_components, "analysed_nodes": int(kept.size),
                         "weighted": g.weights is not None, "directed": g.directed},
            "kept_nodes": kept.astype(int).tolist(),
            "scales": scales_out,
            "membership": membership,
            "stopped": fl.stopped,
            "specific_heat": {"plateau": pl,
                              "c1": pl["c1"] if pl else None,
                              "spectral_exponent": pl["gamma"] if pl else None},
            "invariance": verdict,
            "thresholds": {"mean_degree_log_ratio": MEAN_DEGREE_TOL, "degree_shape_w1": SHAPE_TOL,
                           "plateau_band": PLATEAU_BAND, "plateau_decades": PLATEAU_DECADES,
                           "compared_steps": COMPARED_STEPS},
            "fingerprint_drift": drift,
            "evidence_status": "candidate",
            "seconds": time.perf_counter() - t0,
        }
        backends = [BackendRun(backend="lrg-kadanoff", status="ok", seconds=time.perf_counter() - t0,
                               n_candidates=len(fl.scales))]
        return DiscoveryResult(engine_id=ENGINE_ID, configuration=config, candidates=[], recommended_id=None,
                               ranking_rule=RANKING_RULE, backends=backends, warnings=warns, details=details)
