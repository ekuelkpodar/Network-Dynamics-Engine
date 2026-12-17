"""Task 4: unknown network AND unknown dynamics, by alternating D15 and D14 (D14 task ``network-and-dynamics``).

The data are node time series only (as for D15). The engine looks for a graph and shared
terms ``f`` and ``g`` such that

    d s_i / dt = f(x_i) + sum_j A_ij g(x_i, x_j),   A_ij in {0, 1}

by alternation:

0. **Start (D15).** Reconstruct edges with a generic coupling term ``g0`` (default the
   diffusive ``s_j - s_i``) and a node term ``f0`` (default ``s``) whose coefficient is
   free per node (D15's ``fit_node_term``), plus per-node constants when asked.
1. **Dynamics (D14)** on the current edge set: sparse ``f`` and ``g`` from D14's
   libraries, recommended by forward simulation.
2. **Edges (D15)** with ``f`` subtracted and ``g`` (with its fitted coefficients) as the
   coupling column: a true edge now has weight 1.
3. Repeat 1–2 until step 2 returns the edge set step 1 used (``converged``: both engines
   are deterministic, so the terms would not change either), or for at most
   ``max_iterations`` rounds.

**Identifiability.** Edge weights and the coupling coefficient trade off (``c g`` with
weights ``w`` equals ``g`` with weights ``c w``): the scale is fixed by treating every
edge as weight 1 in step 1 and putting the coefficient into ``g``; this is stated in the
assumptions and as warning ``non-identifiable``. The alternation can settle on a wrong
pair that is self-consistent; nothing here proves the pair unique.

Edges are ``inferred`` (as D15's) and the equations are candidates (as D14's). The engine
never reads a graph dataset and never writes one.
"""

from __future__ import annotations

import time
from typing import Any

from ...expressions import Binary, Const, Expr, ExpressionError, parse, sum_of, to_infix, variables
from ...ingestion.readers import LoadedData
from ...schemas import (
    BackendRun,
    Compatibility,
    DiscoveryConfiguration,
    DiscoveryResult,
    DiscoveryWarning,
    ResourceEstimate,
)
from ..base import RunContext, opt_int, opt_str
from .common import DEFAULT_MAX_NODES, MAX_NODES_CEILING, opt_bool, select
from .reconstruction import trajectory_option

TASK = "network-and-dynamics"
ENGINE_ID = "D14"
MAX_ITERATIONS = 10
OPTIONS: dict[str, str] = {
    "target_state": "network-and-dynamics: the state to model (default: the only state; one state only)",
    "initial_coupling": "network-and-dynamics: the coupling term of the first D15 step (default '<s>_j - <s>_i')",
    "initial_node_term": "network-and-dynamics: the node term of the first D15 step, with a free coefficient per "
                         "node (default '<s>'; 'none' for no node term)",
    "node_intercepts": "network-and-dynamics: shared (default) or per-node constants (e.g. Kuramoto natural "
                       "frequencies), in both D14 and D15",
    "node_library": "network-and-dynamics: D14's node library (default ['constant', 'polynomial'])",
    "node_degree": "network-and-dynamics: D14's node polynomial degree (default 2)",
    "coupling_terms": "network-and-dynamics: D14's coupling library (default D14's)",
    "max_iterations": f"network-and-dynamics: most D14/D15 rounds (default {MAX_ITERATIONS}, 1 to 20)",
    "threshold": "network-and-dynamics: D15's edge threshold, 'auto' (default) or a number in weight units",
    "symmetrise": "network-and-dynamics: true (default) for undirected edges, false for directed",
    "derivative": "network-and-dynamics: savgol (default), spline, fd or tv",
    "resample": "network-and-dynamics: as D14 and D15 (default false)",
    "trajectory_column": "network-and-dynamics: a column naming the trajectory (run) of each row",
    "max_nodes": f"network-and-dynamics: refuse more nodes (default {DEFAULT_MAX_NODES}, at most {MAX_NODES_CEILING})",
}
LIMITATIONS = [
    "joint inference of edges and terms is not identifiable in general: the alternation finds a self-consistent "
    "pair, not a unique one; edge weights are fixed to 1 and the coupling scale goes into g",
    "one state only; the first D15 step needs a coupling term close enough to the true one to find most edges",
    "all of D14's and D15's assumptions hold: full observation, additive pairwise coupling, shared f and g",
]
ASSUMPTIONS = [
    "every node is observed and acts on others only through additive pairwise coupling",
    "f and g are shared by all nodes (per-node constants excepted, if asked)",
    "every edge has weight 1; the coupling coefficient is part of g (edges and coupling scale trade off)",
    "the alternation's fixed point is taken as the answer; another starting coupling term can give another one",
]


def _options(config: DiscoveryConfiguration) -> dict[str, Any]:
    o = config.options
    unknown = sorted(set(o) - set(OPTIONS))
    if unknown:
        raise ValueError(f"unknown option(s) {unknown}; network-and-dynamics options: {sorted(OPTIONS)}")
    thr = o.get("threshold", "auto")
    if thr != "auto" and (isinstance(thr, bool) or not isinstance(thr, int | float) or not thr > 0):
        raise ValueError("option 'threshold' must be 'auto' or a positive number")
    return {"max_iterations": opt_int(o, "max_iterations", MAX_ITERATIONS, 1, 20),
            "per_node": opt_str(o, "node_intercepts", "shared", {"shared", "per-node"}) == "per-node",
            "symmetrise": opt_bool(o, "symmetrise", True), "threshold": thr,
            "max_nodes": opt_int(o, "max_nodes", DEFAULT_MAX_NODES, 2, MAX_NODES_CEILING),
            "trajectory_column": trajectory_option(o)}


def _state(data: LoadedData, config: DiscoveryConfiguration, max_nodes: int, traj: str | None) -> tuple[str, int]:
    _, states, nodes, reasons = select(data, config, max_nodes, traj)
    if reasons:
        raise ValueError("; ".join(reasons))
    want = config.options.get("target_state")
    if want is not None:
        if want not in states:
            raise ValueError(f"target_state {want!r} is not one of the states {states}")
        if len(states) > 1:
            raise ValueError("network-and-dynamics models one state only; give data with one state")
        return str(want), len(nodes)
    if len(states) != 1:
        raise ValueError(f"network-and-dynamics models one state only; the data have {len(states)}: {states}")
    return states[0], len(nodes)


def _terms_expr(terms: dict[str, float]) -> Expr | None:
    parts: list[Expr] = []
    for label, coef in sorted(terms.items()):
        if label == "1":
            parts.append(Const(float(coef), True))
        else:
            parts.append(Binary("mul", Const(float(coef), True), parse(label.replace("^", "**"))))
    return sum_of(parts) if parts else None


class JointNetworkDynamicsEngine:
    """D14 task ``network-and-dynamics``: edges and dynamics together, by alternating D15 and D14."""

    def check_compatibility(self, data: LoadedData, config: DiscoveryConfiguration) -> Compatibility:
        reasons: list[str] = []
        if data.kind not in ("time-series", "table"):
            reasons.append(f"needs node time series (a table with a time column), got {data.kind}")
        if config.objective.task != TASK:
            reasons.append(f"this engine does task {TASK}, not {config.objective.task}")
        try:
            o = _options(config)
            if not reasons:
                s, n = _state(data, config, o["max_nodes"], o["trajectory_column"])
                g0 = parse(str(config.options.get("initial_coupling", f"{s}_j - {s}_i")))
                if f"{s}_j" not in variables(g0):
                    reasons.append(f"initial_coupling must depend on {s}_j")
                if n < 3:
                    reasons.append(f"at least 3 nodes are needed (got {n})")
        except (ValueError, ExpressionError) as e:
            reasons.append(str(e))
        return Compatibility(engine_id=ENGINE_ID, compatible=not reasons, reasons=reasons)

    def estimate_resources(self, data: LoadedData, config: DiscoveryConfiguration) -> ResourceEstimate:
        n_t = 0 if data.frame is None else len(data.frame)
        try:
            n = len(select(data, config, MAX_NODES_CEILING)[2])
        except Exception:
            n = 1
        it = int(config.options.get("max_iterations", MAX_ITERATIONS)) if isinstance(
            config.options.get("max_iterations", MAX_ITERATIONS), int) else MAX_ITERATIONS
        per = 2.0 + 40 * (0.05 + n_t * n * 2e-6) + n * 0.05
        return ResourceEstimate(seconds=round(per * min(it, 4) * 1.5, 1), memory_mb=round(80 + n_t * n * 4e-4, 1),
                                notes=["each round runs D14 (forward simulations) and D15; most runs stop in 2-4 "
                                       "rounds"])

    def run(self, data: LoadedData, config: DiscoveryConfiguration, ctx: RunContext) -> DiscoveryResult:
        from .dynamics import NetworkDynamicsEngine
        from .reconstruction import NetworkReconstructionEngine

        comp = self.check_compatibility(data, config)
        if not comp.compatible:
            raise ValueError("network-and-dynamics cannot run on these data: " + "; ".join(comp.reasons))
        t0 = time.perf_counter()
        o = _options(config)
        opt = config.options
        s, n = _state(data, config, o["max_nodes"], o["trajectory_column"])
        common: dict[str, Any] = {k: opt[k] for k in ("derivative", "resample", "trajectory_column") if k in opt}
        common["max_nodes"] = o["max_nodes"]
        d15_base: dict[str, Any] = {**common, "target_state": s, "symmetrise": o["symmetrise"],
                    "node_intercept": o["per_node"], "threshold": o["threshold"]}
        d14_base: dict[str, Any] = {**common, "directed": not o["symmetrise"],
                    "node_intercepts": "per-node" if o["per_node"] else "shared",
                    **{k: opt[k] for k in ("node_library", "node_degree", "coupling_terms") if k in opt}}
        d14, d15 = NetworkDynamicsEngine(), NetworkReconstructionEngine()
        # the inner engines check cancellation and the deadline; their own progress is not passed on
        quiet = RunContext(cancelled=ctx.cancelled, deadline=ctx.deadline, data_root=ctx.data_root)

        def recon(extra: dict[str, Any], frac: float) -> DiscoveryResult:
            ctx.check()
            ctx.report(frac, "edges (D15)")
            cfg = config.model_copy(update={"options": {**d15_base, **extra},
                                            "objective": config.objective.model_copy(
                                                update={"task": "network-reconstruction"}),
                                            "backends": []})
            return d15.run(data, cfg, quiet)

        def dynamics(edges: list[list[Any]], frac: float) -> DiscoveryResult:
            ctx.check()
            ctx.report(frac, "dynamics (D14)")
            cfg = config.model_copy(update={"options": {**d14_base, "edges": edges},
                                            "objective": config.objective.model_copy(
                                                update={"task": "network-dynamics"}),
                                            "backends": []})
            return d14.run(data, cfg, quiet)

        def edge_set(res: DiscoveryResult) -> list[list[Any]]:
            out = [[e["source"], e["target"], 1.0] for e in res.details["inferred_edges"]]
            if o["symmetrise"]:
                out = [[*sorted(e[:2]), 1.0] for e in out]
            return sorted(out)

        g0 = str(opt.get("initial_coupling", f"{s}_j - {s}_i"))
        f0 = str(opt.get("initial_node_term", s))
        start: dict[str, Any] = {"coupling_term": g0}
        if f0 != "none":
            start |= {"node_term": f0, "fit_node_term": True}
        first = recon(start, 0.02)
        edges = edge_set(first)
        warnings: list[DiscoveryWarning] = [w for w in first.warnings if w.code != "rows-dropped"]
        history: list[dict[str, Any]] = [{"round": 0, "step": "D15", "coupling_term": g0,
                                          "node_term": None if f0 == "none" else f0, "n_edges": len(edges),
                                          "edges": edges, "threshold": first.details.get("threshold")}]
        support: tuple[tuple[str, ...], tuple[str, ...]] | None = None
        converged = False
        last_dyn: DiscoveryResult | None = None
        last_rec = first
        f_expr: Expr | None = None
        g_expr: Expr | None = None
        rounds = 0
        for k in range(1, o["max_iterations"] + 1):
            if not edges:
                warnings.append(DiscoveryWarning(code="no-edges", severity="serious", message=(
                    f"round {k - 1} found no edges; D14 needs at least one. Try another initial_coupling or a "
                    "threshold")))
                break
            rounds = k
            frac = 0.05 + 0.9 * (k - 1) / o["max_iterations"]
            dyn = dynamics(edges, frac)
            last_dyn = dyn
            terms = dyn.details.get("recommended_terms", {}).get(s)
            if not terms:
                warnings.append(DiscoveryWarning(code="no-candidates", severity="serious", message=(
                    f"round {k}: D14 recommended no system on the current edges")))
                break
            new_support = (tuple(sorted(terms["node"])), tuple(sorted(terms["coupling"])))
            g_expr = _terms_expr(terms["coupling"])
            f_expr = _terms_expr(terms["node"])
            row: dict[str, Any] = {"round": k, "step": "D14", "node_terms": terms["node"],
                                   "coupling_terms": terms["coupling"],
                                   "validation_error": (dyn.details.get("validation") or {}).get("error")}
            history.append(row)
            if g_expr is None:
                warnings.append(DiscoveryWarning(code="no-coupling", severity="serious", message=(
                    f"round {k}: D14 found no coupling term on {len(edges)} edges; the nodes look uncoupled under "
                    "this library, so edges cannot be re-scored")))
                break
            extra: dict[str, Any] = {"coupling_term": to_infix(g_expr)}
            if f_expr is not None:
                extra["node_term"] = to_infix(f_expr)
            rec = recon(extra, frac + 0.45 / o["max_iterations"])
            last_rec = rec
            new_edges = edge_set(rec)
            history.append({"round": k, "step": "D15", "coupling_term": extra["coupling_term"],
                            "node_term": extra.get("node_term"), "n_edges": len(new_edges), "edges": new_edges,
                            "threshold": rec.details.get("threshold"),
                            "added": [e for e in new_edges if e not in edges],
                            "removed": [e for e in edges if e not in new_edges]})
            # the engines are deterministic: D14 on an unchanged edge set gives the same terms again, so an
            # unchanged edge set is a fixed point of both steps
            if new_edges == edges:
                converged = True
                support = new_support
                break
            edges, support = new_edges, new_support

        if not converged:
            warnings.append(DiscoveryWarning(code="not-converged", message=(
                f"the edges or the term support still changed after {rounds} round(s) (limit "
                f"{o['max_iterations']}); the last pair is reported")))
        warnings.append(DiscoveryWarning(code="non-identifiable", severity="info", message=(
            "edge weights and the coupling coefficient trade off; every edge is given weight 1 and the scale is in "
            "g. The pair found is self-consistent, not proven unique")))
        if last_dyn is not None:
            seen = {w.code for w in warnings}
            for w in last_dyn.warnings:
                if w.code not in seen:
                    warnings.append(w)
                    seen.add(w.code)
        ctx.report(1.0, "done")
        final_edges = edge_set(last_rec)
        inferred = [e | {"assumptions": list(ASSUMPTIONS) + list(e.get("assumptions", []))}
                    for e in last_rec.details["inferred_edges"]]
        details: dict[str, Any] = {
            "task": TASK, "evidence_status": "inferred",
            "method": "alternating sparse regression: D15 edges given the terms, D14 terms given the edges, until "
                      "both stop changing",
            "null_model": "none (D15's Otsu threshold on survival scores; D14's ranking by forward simulation)",
            "seed": config.seed, "assumptions": list(ASSUMPTIONS), "state": s, "n_nodes": n,
            "converged": converged, "rounds": rounds,
            "term_support": None if support is None else {"node": list(support[0]), "coupling": list(support[1])}, "history": history,
            "inferred_edges": inferred, "n_inferred_edges": len(final_edges), "edges": final_edges,
            "node_term": None if f_expr is None else to_infix(f_expr),
            "coupling_term": None if g_expr is None else to_infix(g_expr),
            "recommended_terms": None if last_dyn is None else last_dyn.details.get("recommended_terms"),
            "candidate_model": None if last_dyn is None else last_dyn.details.get("candidate_model"),
            "dynamics": None if last_dyn is None else {k: last_dyn.details.get(k) for k in (
                "validation", "test", "library", "pareto", "recommended_system")},
            "options": {**o, "initial_coupling": g0, "initial_node_term": f0},
            "seconds": time.perf_counter() - t0,
        }
        cands = [] if last_dyn is None else list(last_dyn.candidates)
        return DiscoveryResult(
            engine_id=ENGINE_ID, configuration=config, candidates=cands,
            recommended_id=None if last_dyn is None else last_dyn.recommended_id,
            ranking_rule="the last D14 round's ranking (forward simulation on the final edges); edges by D15's rule",
            backends=[BackendRun(backend="alternating-d15-d14", status="ok", seconds=time.perf_counter() - t0,
                                 n_candidates=len(cands))],
            warnings=warnings, split_summary={} if last_dyn is None else last_dyn.split_summary, details=details)
