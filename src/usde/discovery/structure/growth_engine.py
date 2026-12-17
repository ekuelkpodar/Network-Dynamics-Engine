"""D16, task ``growth-rule-discovery``: which growth rule could have produced a network (WP-S5, D-25).

Steps:

1. the observed graph's distributions (degree, clustering, distance, neighbour degree) and
   its structure fingerprint;
2. for each process (``growth``: node arrival; ``edge``: fixed node set, Menezes & Roth
   2014) a genetic-programming search over expression trees for the weight w
   (:mod:`usde.structure.growth_gp`);
3. the best rule of each process described by its behaviour: equivalence to a constant,
   to linear or to power preferential attachment (:mod:`usde.structure.growth_select`);
4. the WP-S3 pattern check of each best rule against an ensemble simulated from it, and the
   parsimony rule across processes.

Every rule is a candidate (``evidence_status = "candidate"``), stored as a ``growth-rule``
candidate model; nothing is added to UNDE. A static graph does not show the order in which
its nodes or edges arrived: the processes are hypotheses about it, not observations.
"""

from __future__ import annotations

import hashlib
import time
from typing import TYPE_CHECKING, Any

import scipy.sparse.csgraph as csgraph

from ...expressions import free_constants, to_dict, to_infix, to_latex
from ...schemas import (
    BackendRun,
    CandidateEquation,
    Compatibility,
    DiscoveryConfiguration,
    DiscoveryResult,
    DiscoveryWarning,
    ResourceEstimate,
)
from ..base import RunContext, opt_int, opt_list

if TYPE_CHECKING:
    from ...ingestion.readers import LoadedData
    from ...structure.growth_gp import GPResult

ENGINE_ID = "D16"
TASK = "growth-rule-discovery"
MIN_NODES = 50
MAX_NODES = 5000

OPTIONS: dict[str, str] = {
    "processes": "growth-rule-discovery: processes to search, growth (node arrival) and/or edge (fixed node set, "
                 "Menezes & Roth); default both",
    "population": "growth-rule-discovery: GP population (default 150, 10 to 2000)",
    "generations": "growth-rule-discovery: maximum GP generations (default 30, 1 to 200)",
    "patience": "growth-rule-discovery: stop after this many generations without improvement (default 8, 1 to 200)",
    "max_depth": "growth-rule-discovery: maximum tree depth (default 5, 1 to 10)",
    "max_nodes": "growth-rule-discovery: maximum tree size in nodes (default 25, 1 to 100)",
    "realisations": "growth-rule-discovery: simulations per rule in the fitness (default 2, 1 to 20)",
    "variables": "growth-rule-discovery: allowed variables (deg, age, dist for growth; deg_a, deg_b, dist for edge); "
                 "default all",
    "n_members": "growth-rule-discovery: graphs simulated for the pattern check of each best rule (default 30, 5 to "
                 "200)",
    "n_null": "growth-rule-discovery: degree-preserving rewirings in the fingerprints (default 10, 0 to 100)",
    "jobs": "growth-rule-discovery: worker processes for the fitness (default 1, 1 to 64); the result does not "
            "depend on it",
}
LIMITATIONS = [
    "a static graph does not show arrival order: the growth and edge processes are hypotheses, and rules that "
    "differ only in what they do with arrival order can fit equally well",
    "undirected, unweighted topology only (weights are ignored; directed graphs are refused)",
    "the GP is stochastic: another seed can find another rule of similar fitness; rules are compared by behaviour, "
    "not by their text",
    "fitness compares four distributions; a rule can match them and still miss other structure (the pattern check "
    "looks at the full fingerprint)",
    "cost grows with nodes x population x generations; graphs above 5000 nodes are refused",
]
ASSUMPTIONS = [
    "the observed graph was grown by one rule of one of the two processes, with n and the edge count taken from it",
    "the graph is completely observed",
    "the four fitness distributions and the fingerprint patterns summarise what distinguishes rules",
]
RANKING_RULE = ("per process, the GP's choice is the rule with the fewest nodes among those within 2 % of the best "
                "fitness; across processes, the pattern check (2.5-97.5 % ensemble bands, binomial count) accepts or "
                "rejects each, and the recommendation is the accepted rule with the fewest nodes within 5 % of the "
                "best fingerprint distance")


def options(config: DiscoveryConfiguration) -> dict[str, Any]:
    from ...structure.growth import PROCESSES

    o = dict(config.options)
    unknown = set(o) - set(OPTIONS)
    if unknown:
        raise ValueError(f"unknown option(s) {sorted(unknown)}; growth-rule-discovery accepts {sorted(OPTIONS)}")
    procs = opt_list(o, "processes", list(PROCESSES), set(PROCESSES))
    if not procs:
        raise ValueError("option 'processes' needs at least one process")
    allv = sorted({v for p in PROCESSES.values() for v in p})
    variables = opt_list(o, "variables", allv, set(allv))
    for p in procs:
        if not set(variables) & set(PROCESSES[p]):
            raise ValueError(f"option 'variables' leaves no variable for the {p} process {list(PROCESSES[p])}")
    return {"processes": [p for p in PROCESSES if p in procs],
            "population": opt_int(o, "population", 150, 10, 2000),
            "generations": opt_int(o, "generations", 30, 1, 200),
            "patience": opt_int(o, "patience", 8, 1, 200),
            "max_depth": opt_int(o, "max_depth", 5, 1, 10),
            "max_nodes": opt_int(o, "max_nodes", 25, 1, 100),
            "realisations": opt_int(o, "realisations", 2, 1, 20),
            "variables": variables,
            "n_members": opt_int(o, "n_members", 30, 5, 200),
            "n_null": opt_int(o, "n_null", 10, 0, 100),
            "jobs": opt_int(o, "jobs", 1, 1, 64)}


def _sub(ctx: RunContext, lo: float, hi: float) -> RunContext:
    def progress(f: float, m: str) -> None:
        ctx.progress(lo + (hi - lo) * min(1.0, max(0.0, f)), m)

    return RunContext(progress=progress, cancelled=ctx.cancelled, deadline=ctx.deadline, data_root=ctx.data_root)


def candidate_model(res: GPResult, row: dict[str, Any], graph_hash: str, seed: int) -> dict[str, Any]:
    """A ``growth-rule`` candidate (as a dict) for the best rule of one process."""
    from ...candidates import CandidateModel

    rule = res.rule()
    digest = hashlib.sha256(f"{graph_hash}|{rule.process}|{to_infix(rule.weight)}|{seed}".encode()).hexdigest()[:12]
    model = CandidateModel(
        id=f"cand-{digest}", name=f"{rule.process} rule w = {to_infix(rule.weight)} for graph {graph_hash[:8]}",
        kind="growth-rule", states=[], growth_rule=rule.spec(),
        provenance={"engine": ENGINE_ID, "task": TASK, "graph_hash": graph_hash, "fitness": res.best.fitness,
                    "accepted": row["accepted"], "distance": row["distance"], "n_failed": row["n_failed"],
                    "threshold": row["threshold"], "form": row["classification"]["form"]})
    return model.model_dump(mode="json")


class GrowthRuleEngine:
    """D16's growth-rule discovery (dispatched by task from :class:`StructureSelectionEngine`)."""

    def check_compatibility(self, data: LoadedData, config: DiscoveryConfiguration) -> Compatibility:
        reasons: list[str] = []
        warnings: list[str] = []
        g = data.graph
        if data.kind != "network" or g is None:
            reasons.append(f"growth-rule discovery needs a graph (edge list, GraphML, GEXF or GML), got {data.kind}")
        try:
            options(config)
        except ValueError as e:
            reasons.append(str(e))
        if g is not None:
            if g.directed:
                reasons.append("growth-rule discovery covers undirected graphs only; this graph is directed")
            if g.n_edges == 0:
                reasons.append("the graph has no edges")
            if g.n_nodes < MIN_NODES:
                reasons.append(f"growth-rule discovery needs at least {MIN_NODES} nodes ({g.n_nodes} given)")
            if g.n_nodes > MAX_NODES:
                reasons.append(f"growth-rule discovery is limited to {MAX_NODES} nodes ({g.n_nodes} given): every "
                               "fitness evaluation simulates the whole graph")
            if g.weights is not None:
                warnings.append("weights-ignored: the graph is weighted; rules are fitted to its topology")
        return Compatibility(engine_id=ENGINE_ID, compatible=not reasons, reasons=reasons, warnings=warnings)

    def estimate_resources(self, data: LoadedData, config: DiscoveryConfiguration) -> ResourceEstimate:
        try:
            o = options(config)
        except ValueError:
            o = options(config.model_copy(update={"options": {}}))
        n = 1 if data.graph is None else max(1, data.graph.n_nodes)
        per_sim = 0.15 * (n / 500) ** 1.3
        evals = 0.5 * o["population"] * o["generations"]
        secs = len(o["processes"]) * (evals * o["realisations"] * per_sim / o["jobs"] + o["n_members"] * 1.0 * n / 500)
        return ResourceEstimate(seconds=round(secs, 1), memory_mb=round(100 + n * n * 8 * 2 / 1e6, 1),
                                notes=["each fitness evaluation simulates the whole graph; equal trees are cached"])

    def run(self, data: LoadedData, config: DiscoveryConfiguration, ctx: RunContext) -> DiscoveryResult:
        from ...structure.fingerprint import compute_fingerprint, pattern_vector
        from ...structure.growth_gp import GPSettings, graph_stats, search
        from ...structure.growth_select import (
            classify,
            distinct_alternatives,
            pattern_check,
            probe_states,
        )
        from ...structure.selection import select

        compat = self.check_compatibility(data, config)
        if not compat.compatible:
            raise ValueError("; ".join(compat.reasons))
        o = options(config)
        g = data.graph
        assert g is not None
        seed = config.seed
        t0 = time.perf_counter()
        warns: list[DiscoveryWarning] = []
        if g.weights is not None:
            warns.append(DiscoveryWarning(code="weights-ignored", severity="info",
                                          message="the graph is weighted; rules are fitted to its topology"))
        n_comp = int(csgraph.connected_components(g.to_scipy(), directed=False)[0])
        if n_comp > 1:
            warns.append(DiscoveryWarning(code="disconnected", message=(
                f"the graph has {n_comp} connected components; the growth process always builds a connected graph")))
        settings: dict[str, Any] = {"n_null": o["n_null"], "n_boot": 0}
        ctx.report(0.0, "statistics and fingerprint of the observed graph")
        obs_stats = graph_stats(g, seed)
        obs_fp = compute_fingerprint(g, seed=seed, **settings)
        observed = pattern_vector(obs_fp)

        procs = o["processes"]
        gp = GPSettings(population=o["population"], generations=o["generations"], patience=o["patience"],
                        max_depth=o["max_depth"], max_nodes=o["max_nodes"], realisations=o["realisations"],
                        variables=tuple(o["variables"]))
        results: dict[str, GPResult] = {}
        rows: list[dict[str, Any]] = []
        backends: list[BackendRun] = []
        per: dict[str, Any] = {}
        span = 0.95 / len(procs)
        for i, proc in enumerate(procs):
            lo = 0.03 + span * i
            t1 = time.perf_counter()
            res = search(g, proc, settings=gp, seed=seed, jobs=o["jobs"], ctx=_sub(ctx, lo, lo + 0.7 * span),
                         observed_stats=obs_stats)
            results[proc] = res
            rule = res.rule()
            ctx.report(lo + 0.72 * span, f"{proc}: describing the best rule")
            states = probe_states(rule, seed)
            cls = classify(rule, states)
            alt = distinct_alternatives(rule, [e.tree for e in res.near[1:]], states)
            chk = pattern_check(obs_fp, observed, rule, n_members=o["n_members"], seed=seed, settings=settings,
                                ctx=_sub(ctx, lo + 0.75 * span, lo + span))
            label = f"{proc}: w = {to_infix(rule.weight)}"
            row = {"generator": label, "process": proc, "rule": to_infix(rule.weight), "n_params": res.best.size,
                   "fitness": res.best.fitness, "classification": cls, **chk}
            rows.append(row)
            if not res.converged:
                warns.append(DiscoveryWarning(code="not-converged", message=(
                    f"{proc}: the GP stopped at its generation limit ({res.generations}) while still improving")))
            if alt:
                warns.append(DiscoveryWarning(code="rule-not-unique", message=(
                    f"{proc}: {len(alt)} rule(s) within 2 % of the best fitness behave differently, e.g. "
                    f"w = {alt[0]['rule']} (mean total variation {alt[0]['tv']:.3f})")))
            per[proc] = {"best": res.best.as_dict(), "lowest_fitness": res.lowest.as_dict(),
                         "front": [e.as_dict() for e in res.front], "history": res.history,
                         "generations": res.generations, "converged": res.converged,
                         "n_evaluations": res.n_evaluations, "n_simulations": res.n_simulations,
                         "size": res.size, "settings": res.settings, "classification": cls,
                         "alternatives": alt, "pattern_check": chk, "seconds": res.seconds}
            for msg in chk["member_warnings"]:
                warns.append(DiscoveryWarning(code="member-failed", message=f"{proc}: {msg}"))
            backends.append(BackendRun(backend=f"gp-{proc}", status="ok", seconds=time.perf_counter() - t1,
                                       n_candidates=res.n_evaluations))

        sel = select(rows)
        rec_label = sel["recommended"]
        rec = next((r["process"] for r in rows if r["generator"] == rec_label), None)
        if rec is None:
            warns.append(DiscoveryWarning(code="no-rule-accepted", severity="serious", message=(
                "no best rule reproduces the observed patterns within its ensemble bands; the ranking by distance is "
                "shown for information")))
        warns.append(DiscoveryWarning(code="growth-gate-failed", message=(
            "the WP-S5 benchmark gate failed: on five BA graphs (n = 500, m = 3) the recommended rule was "
            "classified as linear preferential attachment in 3 (gate: 4); the other two were closer to deg^0.9, "
            "though within 0.05 total variation of w = deg. A constant rule was recovered on 5 of 5 ER graphs "
            "(usde bench --growth; docs/BENCHMARKS_DISCOVERY.md)")))
        graph_hash = g.fingerprint()
        keep = [r for r in rows if r["accepted"]] or rows
        models = [candidate_model(results[r["process"]], r, graph_hash, seed) for r in keep]
        cands = []
        for r in rows:
            res = results[r["process"]]
            e = res.best.tree
            cands.append(CandidateEquation(
                id=r["process"], expression=to_dict(e), infix=to_infix(e), latex=to_latex(e), lhs="w",
                complexity=res.best.size, n_constants=len(free_constants(e)), backend=f"gp-{r['process']}",
                on_pareto_front=True, recommended=r["process"] == rec))
        ctx.report(1.0, "done")
        details = {
            "task": TASK,
            "method": "genetic programming of the weight w of a growth process (Menezes & Roth 2014), fitness = mean "
                      "earth-mover distance of degree, clustering, distance and neighbour-degree distributions "
                      "(each divided by the observed standard deviation); rules described by behavioural "
                      "equivalence; WP-S3 pattern check of each best rule",
            "null_model": "graphs simulated from each rule (seeds from SeedSequence([seed, 708]) in the fitness and "
                          "SeedSequence([seed, 101]) in the pattern check)",
            "seed": seed,
            "assumptions": list(ASSUMPTIONS),
            "options": o,
            "observed": {"graph_hash": graph_hash, "n_nodes": g.n_nodes, "n_edges": g.n_edges, "components": n_comp,
                         "weighted": g.weights is not None, "patterns": observed, "fingerprint_settings": settings},
            "processes": per,
            "acceptance": rows,
            "selection": {"recommended": rec, "recommended_rule": rec_label, "best_distance": sel["best_distance"],
                          "within_tolerance": sel["within"], "ranking": sel["ranking"], "tolerance": 0.05},
            "candidate_models": models,
            "evidence_status": "candidate",
            "seconds": time.perf_counter() - t0,
        }
        return DiscoveryResult(engine_id=ENGINE_ID, configuration=config, candidates=cands, recommended_id=rec,
                               ranking_rule=RANKING_RULE, backends=backends, warnings=warns, details=details)
