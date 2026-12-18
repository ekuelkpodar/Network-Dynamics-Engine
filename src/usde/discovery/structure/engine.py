"""D16 structure model selection: which graph generator could have produced an observed network.

Steps (USDE decision D-23):

1. fingerprint the observed graph (``n_null`` degree-preserving rewirings, no tail bootstrap);
2. fit every generator that applies (WP-S2, :func:`usde.structure.generators.fit_all`,
   parametric bootstrap of ``n_boot`` graphs);
3. simulate an ensemble of ``n_members`` graphs from each fit and fingerprint them with the
   same settings (:func:`usde.structure.ensemble.generator_ensemble`);
4. pattern-oriented acceptance and the parsimony rule (:mod:`usde.structure.selection`);
5. an ABC random-forest second opinion (:mod:`usde.structure.abc_rf`), reported beside the
   recommendation and never replacing it;
6. optionally, a graph-tool nested SBM as information (:mod:`usde.structure.graph_tool_nsbm`).

Every proposal is a candidate (``evidence_status = "candidate"``); nothing is added to UNDE.
The engine reads only the graph it is given: it never imports the synthetic factory or reads
a manifest.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ...schemas import (
    BackendRun,
    Compatibility,
    DiscoveryConfiguration,
    DiscoveryEngineSpec,
    DiscoveryResult,
    DiscoveryWarning,
    GeneratorFit,
    ResourceEstimate,
)
from ..base import RunContext, opt_int, opt_list

if TYPE_CHECKING:
    from ...ingestion.readers import LoadedData

ENGINE_ID = "D16"
TASKS = ("structure-selection", "growth-rule-discovery", "laplacian-rg")
FEW_NODES = 50
LARGE_NODES = 5000

OPTIONS: dict[str, str] = {
    "generators": "generators to compare (names or short names er, ba, ws, rr, pl, sbm, dr); default all that apply",
    "n_boot": "parametric-bootstrap graphs per generator fit (default 10, 0 to 200)",
    "n_members": "ensemble graphs simulated from each fit (default 30, 5 to 200)",
    "n_null": "degree-preserving rewirings for the significance profiles and rich club (default 10, 0 to 100)",
    "abc": "true/false: run the ABC random-forest second opinion (default true; needs scikit-learn)",
    "abc_reference": "reference graphs per generator for the ABC second opinion (default 200, 20 to 2000)",
    "nested_sbm": "true/false: report a graph-tool nested SBM when graph-tool is installed (default true)",
}
LIMITATIONS = [
    "only the seven generators of WP-S2 compete; a graph from any other process is matched to the closest of them "
    "or to none",
    "the acceptance count treats patterns as independent, which they are not (USDE decision D-23)",
    "weights are ignored: generators are fitted to the topology",
    "cost grows with nodes x generators x ensemble members; graphs above 5000 nodes are slow",
    "the graph-tool nested SBM is reported only when graph-tool is installed (conda), and is not a contestant",
]
ASSUMPTIONS = [
    "the observed graph is one realisation of one of the compared generators, or of none of them",
    "the graph is completely observed (no missing nodes or edges)",
    "the fingerprint patterns summarise the features that distinguish the generators",
]
NULL_MODEL = ("parametric: graphs simulated from each fitted generator (seeds from SeedSequence([seed, 101])); "
              "significance profiles and rich club against degree-preserving rewiring")


@dataclass(frozen=True)
class _Opts:
    generators: list[str]
    n_boot: int
    n_members: int
    n_null: int
    abc: bool
    abc_reference: int
    nested_sbm: bool


def _opt_bool(options: dict[str, Any], key: str, default: bool) -> bool:
    v = options.get(key, default)
    if not isinstance(v, bool):
        raise ValueError(f"option {key!r} must be true or false")
    return v


def _options(config: DiscoveryConfiguration) -> _Opts:
    from ...structure.generators import resolve_names

    o = dict(config.options)
    unknown = set(o) - set(OPTIONS)
    if unknown:
        raise ValueError(f"unknown option(s) {sorted(unknown)}; D16 accepts {sorted(OPTIONS)}")
    names = opt_list(o, "generators", [])
    return _Opts(generators=resolve_names(names) if names else [], n_boot=opt_int(o, "n_boot", 10, 0, 200),
                 n_members=opt_int(o, "n_members", 30, 5, 200), n_null=opt_int(o, "n_null", 10, 0, 100),
                 abc=_opt_bool(o, "abc", True), abc_reference=opt_int(o, "abc_reference", 200, 20, 2000),
                 nested_sbm=_opt_bool(o, "nested_sbm", True))


def _sub(ctx: RunContext, lo: float, hi: float) -> RunContext:
    def progress(f: float, m: str) -> None:
        ctx.progress(lo + (hi - lo) * min(1.0, max(0.0, f)), m)

    return RunContext(progress=progress, cancelled=ctx.cancelled, deadline=ctx.deadline, data_root=ctx.data_root)


def _param_name(name: str) -> str:
    out = re.sub(r"\W+", "_", name).strip("_")
    return out if out and out[0].isalpha() else f"p_{out}"


def candidate_model(fit: GeneratorFit, row: dict[str, Any], seed: int) -> dict[str, Any]:
    """A ``graph-generator`` candidate (as a dict) for one contested fit; the id is derived from its content."""
    from ...candidates import CandidateModel, CandidateParameter

    digest = hashlib.sha256(f"{fit.graph_hash}|{fit.generator}|{seed}".encode()).hexdigest()[:12]
    params = [CandidateParameter(name=_param_name(p.name), value=float(p.value), low=p.ci_low, high=p.ci_high,
                                 note=f"{p.kind}; bootstrap se {p.se}" if p.se is not None else p.kind)
              for p in fit.params if p.kind in ("integer", "real")]
    model = CandidateModel(
        id=f"cand-{digest}", name=f"{fit.generator} fitted to graph {fit.graph_hash[:8]}", kind="graph-generator",
        states=[], generator_spec={**fit.spec, "seed": None}, parameters=params,
        provenance={"engine": ENGINE_ID, "graph_hash": fit.graph_hash, "accepted": row["accepted"],
                    "distance": row["distance"], "n_failed": row["n_failed"], "threshold": row["threshold"],
                    "n_params": row["n_params"], "fit_method": fit.method})
    return model.model_dump(mode="json")


class StructureSelectionEngine:
    """D16: pattern-oriented acceptance and parsimony over fitted graph generators."""

    def __init__(self, abc_available: Callable[[], tuple[bool, str]] | None = None) -> None:
        self._abc_available = abc_available

    def metadata(self) -> DiscoveryEngineSpec:
        from ...structure import abc_rf, graph_tool_nsbm
        from . import growth_engine as growth
        from . import lrg_engine as lrg

        ok, why = (self._abc_available or abc_rf.sklearn_available)()
        gt_ok, gt_why = graph_tool_nsbm.available()
        return DiscoveryEngineSpec(
            id=ENGINE_ID, name="Community and structure inference", package="networks", status="implemented",
            summary="Which graph generator could have produced a network: generators fitted with a bootstrap, "
                    "ensembles simulated from each fit, pattern-oriented acceptance with 2.5-97.5 % bands, the "
                    "simplest generator within 5 % of the best distance, and an ABC random-forest second opinion. "
                    "Task growth-rule-discovery instead searches growth rules by genetic programming; task "
                    "laplacian-rg coarse-grains the network (Laplacian renormalization group) and asks whether it "
                    "looks the same across scales.",
            data_kinds=["network"],
            backends=["pattern-acceptance", "growth-rule GP", "lrg-kadanoff", "abc-rf (available)" if ok else f"abc-rf (unavailable: {why})",
                      "graph-tool-nsbm (available)" if gt_ok else f"graph-tool-nsbm (unavailable: {gt_why})"],
            options={**OPTIONS, **{k: v for k, v in growth.OPTIONS.items() if k not in OPTIONS},
                     **{k: v for k, v in lrg.OPTIONS.items() if k not in OPTIONS and k not in growth.OPTIONS}},
            limitations=list(LIMITATIONS) + [f"growth-rule-discovery: {x}" for x in growth.LIMITATIONS]
            + [f"laplacian-rg: {x}" for x in lrg.LIMITATIONS],
            status_reason="tested on graphs from six undirected generators at n = 500 (docs/BENCHMARKS_DISCOVERY.md, "
                          "structure model selection); growth-rule discovery (task growth-rule-discovery) is "
                          "benchmarked: a constant rule on 5 of 5 ER graphs, linear preferential attachment on 3 of 5 BA "
                          "graphs, so its gate (4 of 5 each) failed; results carry warning growth-gate-failed "
                          "(docs/BENCHMARKS_DISCOVERY.md, growth rules); the Laplacian renormalization group (task "
                          "laplacian-rg) gave the expected verdict on 5 of 5 graphs of each of four classes, but its gate "
                          "failed on the 3D-lattice specific heat (1.86, not 1.5); results carry warning "
                          "lrg-gate-failed (docs/BENCHMARKS_DISCOVERY.md, Laplacian RG)")

    def check_compatibility(self, data: LoadedData, config: DiscoveryConfiguration) -> Compatibility:
        if config.objective.task == "growth-rule-discovery":
            from .growth_engine import GrowthRuleEngine

            return GrowthRuleEngine().check_compatibility(data, config)
        if config.objective.task == "laplacian-rg":
            from .lrg_engine import LaplacianRGEngine

            return LaplacianRGEngine().check_compatibility(data, config)
        reasons: list[str] = []
        warnings: list[str] = []
        if data.kind != "network" or data.graph is None:
            reasons.append(f"D16 needs a graph (edge list, GraphML, GEXF or GML), got {data.kind}")
        if config.objective.task not in TASKS:
            reasons.append(f"D16 does structure model selection (task structure-selection), growth-rule "
                           f"discovery (task growth-rule-discovery) or the Laplacian renormalization group (task "
                           f"laplacian-rg), not {config.objective.task}")
        try:
            _options(config)
        except ValueError as e:
            reasons.append(str(e))
        g = data.graph
        if g is not None:
            if g.n_nodes < 3 or g.n_edges == 0:
                reasons.append(f"the graph needs at least 3 nodes and one edge ({g.n_nodes} nodes, {g.n_edges} edges)")
            elif g.n_nodes < FEW_NODES:
                warnings.append(f"only {g.n_nodes} nodes: generators are hard to tell apart")
            if g.n_nodes > LARGE_NODES:
                warnings.append(f"{g.n_nodes} nodes: every ensemble member is fingerprinted, so the run is slow")
            if g.weights is not None:
                warnings.append("the graph is weighted; generators are compared on its topology")
        return Compatibility(engine_id=ENGINE_ID, compatible=not reasons, reasons=reasons, warnings=warnings)

    def estimate_resources(self, data: LoadedData, config: DiscoveryConfiguration) -> ResourceEstimate:
        if config.objective.task == "growth-rule-discovery":
            from .growth_engine import GrowthRuleEngine

            return GrowthRuleEngine().estimate_resources(data, config)
        if config.objective.task == "laplacian-rg":
            from .lrg_engine import LaplacianRGEngine

            return LaplacianRGEngine().estimate_resources(data, config)
        try:
            o = _options(config)
        except ValueError:
            o = _Opts([], 10, 30, 10, True, 200, True)
        g = data.graph
        n = 1 if g is None else max(1, g.n_nodes)
        n_gen = len(o.generators) or 6
        scale = (n / 500) ** 1.2
        fp = 0.25 * scale * (1 + o.n_null / 5)
        secs = n_gen * (o.n_members * fp + 1.0 + 0.3 * o.n_boot * scale)
        if o.abc:
            secs += n_gen * o.abc_reference * 0.15 * scale + 10
        return ResourceEstimate(seconds=round(secs, 1), memory_mb=round(80 + n * n * 8 * 3 / 1e6, 1),
                                notes=["fingerprints of the ensemble members dominate; the ABC reference table is "
                                       "cached under the data root and reused"])

    def run(self, data: LoadedData, config: DiscoveryConfiguration, ctx: RunContext) -> DiscoveryResult:
        if config.objective.task == "growth-rule-discovery":
            from .growth_engine import GrowthRuleEngine

            return GrowthRuleEngine().run(data, config, ctx)
        if config.objective.task == "laplacian-rg":
            from .lrg_engine import LaplacianRGEngine

            return LaplacianRGEngine().run(data, config, ctx)
        from ...structure import abc_rf, graph_tool_nsbm
        from ...structure.ensemble import generator_ensemble
        from ...structure.fingerprint import compute_fingerprint, pattern_vector
        from ...structure.generators import fit_all
        from ...structure.selection import (
            RULE,
            block_count,
            check_patterns,
            n_free_parameters,
            select,
        )

        compat = self.check_compatibility(data, config)
        if not compat.compatible:
            raise ValueError("; ".join(compat.reasons))
        o = _options(config)
        g = data.graph
        assert g is not None
        seed = config.seed
        t0 = time.perf_counter()
        warns: list[DiscoveryWarning] = []
        if g.n_nodes < FEW_NODES:
            warns.append(DiscoveryWarning(code="few-samples", message=f"only {g.n_nodes} nodes: generators are "
                                                                      "hard to tell apart"))
        settings: dict[str, Any] = {"n_null": o.n_null, "n_boot": 0}

        ctx.report(0.0, "fingerprint of the observed graph")
        obs_fp = compute_fingerprint(g, seed=seed, **settings, ctx=_sub(ctx, 0.0, 0.03))
        observed = pattern_vector(obs_fp)

        fits = fit_all(g, o.generators or None, n_boot=o.n_boot, seed=seed, ctx=_sub(ctx, 0.03, 0.2))
        seen: set[tuple[str, str]] = set()
        for fit in fits.fits:
            for w in fit.warnings:
                if w.code == "not-applicable" or (w.code, w.message) in seen:
                    continue
                seen.add((w.code, w.message))
                warns.append(DiscoveryWarning(code=w.code, severity=w.severity, message=f"{fit.generator}: {w.message}"))

        contest = [f for f in fits.fits if f.status == "fitted"]
        notes: dict[str, str] = {f.generator: f"not applicable: {f.reason}" for f in fits.fits if f.status != "fitted"}
        sbm1 = [f for f in contest if f.generator == "stochastic_block_model" and block_count(f) == 1]
        if sbm1 and any(f.generator == "erdos_renyi" for f in contest):
            contest = [f for f in contest if f not in sbm1]
            notes["stochastic_block_model"] = "one block: the same model as erdos_renyi, which competes instead"
        ens_hi = 0.75 if o.abc else 0.97
        rows: list[dict[str, Any]] = []
        ensembles: dict[str, Any] = {}
        for i, fit in enumerate(contest):
            lo = 0.2 + (ens_hi - 0.2) * i / max(1, len(contest))
            hi = 0.2 + (ens_hi - 0.2) * (i + 1) / max(1, len(contest))
            try:
                ens = generator_ensemble(obs_fp, fit, n_members=o.n_members, seed=seed, fingerprint_settings=settings,
                                         ctx=_sub(ctx, lo, hi))
            except ValueError as e:
                warns.append(DiscoveryWarning(code="ensemble-failed", message=f"{fit.generator}: {e}"))
                notes[fit.generator] = f"ensemble failed: {e}"
                continue
            chk = check_patterns(observed, ens)
            row = {"generator": fit.generator, "accepted": chk["accepted"], "distance": ens.distance,
                   "n_params": n_free_parameters(fit), **{k: chk[k] for k in ("n_patterns", "n_failed", "threshold",
                                                                                "miss_rate", "failed_patterns")}}
            rows.append(row)
            ensembles[fit.generator] = {**ens.model_dump(mode="json", exclude={"members"}),
                                        "member_patterns_omitted": True}
            for w in ens.warnings:
                if w.code == "member-failed":
                    warns.append(DiscoveryWarning(code=w.code, message=f"{fit.generator}: {w.message}"))

        sel = select(rows)
        recommended = sel["recommended"]
        if recommended is None:
            warns.append(DiscoveryWarning(code="no-generator-accepted", severity="serious",
                                          message="no compared generator reproduces the observed patterns within its "
                                                  "ensemble bands; the ranking by distance is shown for information"))

        # ABC random-forest second opinion
        backends = [BackendRun(backend="pattern-acceptance", status="ok", n_candidates=len(rows),
                               seconds=time.perf_counter() - t0)]
        t1 = time.perf_counter()
        if o.abc:
            cache = None if ctx.data_root is None else ctx.data_root / "structure-abc"
            abc = abc_rf.second_opinion(g, [r["generator"] for r in rows], n_per_model=o.abc_reference, seed=seed,
                                        cache_dir=cache, ctx=_sub(ctx, ens_hi, 0.97),
                                        available=self._abc_available or abc_rf.sklearn_available)
        else:
            abc = {"status": "skipped", "reason": "option abc is false"}
        abc_status = abc["status"]
        backends.append(BackendRun(backend="abc-rf", status=abc_status if abc_status != "skipped" else "skipped",
                                   seconds=time.perf_counter() - t1, message=abc.get("reason", ""),
                                   n_candidates=len(abc.get("votes", {}))))
        if abc_status == "unavailable":
            warns.append(DiscoveryWarning(code="abc-unavailable", severity="info", message=abc["reason"]))
        elif abc_status == "ok" and recommended is not None and abc["choice"] != recommended:
            warns.append(DiscoveryWarning(code="methods-disagree",
                                          message=f"pattern acceptance recommends {recommended}; the ABC random "
                                                  f"forest prefers {abc['choice']} (vote share "
                                                  f"{abc['votes'][abc['choice']]:.2f})"))

        # graph-tool nested SBM (information only)
        t2 = time.perf_counter()
        nsbm = graph_tool_nsbm.nested_sbm(g, seed) if o.nested_sbm else {"status": "skipped",
                                                                           "reason": "option nested_sbm is false"}
        backends.append(BackendRun(backend="graph-tool-nsbm", status=nsbm["status"],
                                   seconds=time.perf_counter() - t2, message=nsbm.get("reason", "")))
        if nsbm["status"] == "unavailable":
            warns.append(DiscoveryWarning(code="nested-sbm-unavailable", severity="info", message=nsbm["reason"]))

        by_name = {f.generator: f for f in contest}
        keep = [r for r in rows if r["accepted"]] or rows
        models = [candidate_model(by_name[r["generator"]], r, seed) for r in keep]
        ctx.report(1.0, "done")
        details = {
            "method": "generators fitted by WP-S2 estimators with a parametric bootstrap; ensembles simulated from "
                      "each fit and fingerprinted with the observed graph's settings; " + RULE,
            "null_model": NULL_MODEL,
            "seed": seed,
            "assumptions": list(ASSUMPTIONS),
            "options": {"generators": o.generators or "all", "n_boot": o.n_boot, "n_members": o.n_members,
                        "n_null": o.n_null, "abc": o.abc, "abc_reference": o.abc_reference,
                        "nested_sbm": o.nested_sbm},
            "observed": {"graph_hash": g.fingerprint(), "n_nodes": g.n_nodes, "n_edges": g.n_edges,
                         "directed": g.directed, "weighted": g.weights is not None, "patterns": observed,
                         "fingerprint_settings": settings},
            "fits": [f.model_dump(mode="json") for f in fits.fits],
            "not_contested": notes,
            "ensembles": ensembles,
            "acceptance": rows,
            "selection": {"recommended": recommended, "best_distance": sel["best_distance"],
                          "within_tolerance": sel["within"], "ranking": sel["ranking"], "tolerance": 0.05},
            "abc": abc,
            "nested_sbm": nsbm,
            "candidate_models": models,
            "evidence_status": "candidate",
            "seconds": time.perf_counter() - t0,
        }
        return DiscoveryResult(engine_id=ENGINE_ID, configuration=config, recommended_id=recommended,
                               ranking_rule=RULE, backends=backends, warnings=warns, details=details)
