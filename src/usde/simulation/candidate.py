"""Simulate a stored candidate model.

The right-hand side is evaluated only through :func:`usde.expressions.evaluate`;
network coupling uses the CSR arrays of a UNDE ``StaticGraph`` (see
:func:`usde.simulation.ode.network_rhs`). The result is a :class:`Trajectory`, which,
like UNDE's ``RunResult``, has ``t`` and ``series``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..candidates import CandidateModel
from ..expressions import evaluate
from .ode import NetworkTerms, Trajectory, integrate, network_rhs, ode_rhs

FloatArray = NDArray[np.float64]
MAX_POINTS = 100_000


def simulate_candidate(model: CandidateModel, t: FloatArray, *, y0: Mapping[str, Any] | None = None,
                       params: Mapping[str, Any] | None = None, inputs: Mapping[str, FloatArray] | None = None,
                       graph: Any = None, rtol: float = 1e-8, atol: float = 1e-10) -> Trajectory:
    """Simulate (ode, network-ode) or evaluate (algebraic) a candidate.

    * ode: ``y0`` gives each state's start; integrated over the times ``t``.
    * network-ode: ``graph`` is a UNDE ``StaticGraph``; ``y0[state]`` one value per node.
    * algebraic: ``inputs`` gives each input's values (same length as ``t``; ``t`` is
      then only the index of the rows).
    """
    t = np.asarray(t, np.float64)
    if t.ndim != 1 or not 2 <= len(t) <= MAX_POINTS:
        raise ValueError(f"t must be a sequence of 2 to {MAX_POINTS} times")
    p = {**model.param_values(), **(params or {})}
    prov = {"candidate": model.id, "label": model.label, "kind": model.kind}
    if model.kind == "algebraic":
        target = model.states[0]
        env: dict[str, Any] = dict(p)
        for name in model.inputs:
            if inputs is None or name not in inputs:
                raise ValueError(f"missing input {name!r}")
            v = np.asarray(inputs[name], np.float64)
            if v.shape != t.shape:
                raise ValueError(f"input {name!r} must have one value per row ({len(t)})")
            env[name] = v
        y = np.broadcast_to(evaluate(model.trees()[target], env), t.shape).astype(np.float64)
        return Trajectory(t=t, series={target: y}, states=(target,), success=bool(np.all(np.isfinite(y))),
                          provenance=prov)
    if y0 is None:
        raise ValueError("initial values y0 are needed")
    if model.kind == "ode":
        missing = [s for s in model.states if s not in y0]
        if missing:
            raise ValueError(f"initial values missing for {missing}")
        f = ode_rhs(model.trees(), model.states, p)
        return integrate(f, np.array([float(y0[s]) for s in model.states]), t, model.states, rtol=rtol,
                         atol=atol, provenance=prov)
    if graph is None:
        raise ValueError("a network-ode candidate needs a graph")
    n = int(graph.n_nodes)
    node, coup = model.node_trees(), model.coupling_trees()
    terms = {s: NetworkTerms(node.get(s), coup.get(s)) for s in model.states}
    vec = np.concatenate([np.broadcast_to(np.asarray(y0[s], np.float64), (n,)) for s in model.states])
    f = network_rhs(terms, model.states, p, graph)
    return integrate(f, vec, t, model.states, n_nodes=n, rtol=rtol, atol=atol,
                     provenance={**prov, "n_nodes": n, "n_edges": int(graph.n_edges)})


def simulate_generator(model: CandidateModel, *, seed: int = 0, n_null: int = 0) -> dict[str, Any]:
    """Build one seeded graph from a ``graph-generator`` or ``growth-rule`` candidate and summarise it.

    Returns the node and edge counts, the graph's content hash and its fingerprint pattern
    vector (``n_null`` rewirings, no tail bootstrap). Nothing is evaluated from text: the
    spec is checked and handed to the generator function it names.
    """
    from ..structure.fingerprint import compute_fingerprint, pattern_vector
    from ..structure.generators import build_from_spec, check_spec

    if model.kind == "growth-rule":
        from ..structure.growth import rule_from_spec, simulate

        spec = {**model.growth_rule, "seed": int(seed)}
        g = simulate(rule_from_spec(model.growth_rule), int(seed))
    elif model.kind != "graph-generator":
        raise ValueError(f"candidate {model.id} is a {model.kind} candidate, not a graph generator or growth rule")
    else:
        spec = {**model.generator_spec, "seed": int(seed)}
        check_spec(spec)
        g = build_from_spec(spec)
    fp = compute_fingerprint(g, seed=int(seed), n_null=n_null, n_boot=0)
    return {"candidate": model.id, "label": model.label, "kind": model.kind, "spec": spec, "n_nodes": g.n_nodes,
            "n_edges": g.n_edges, "directed": g.directed, "graph_hash": g.fingerprint(),
            "patterns": pattern_vector(fp)}
