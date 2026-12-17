"""Candidate models: equations found by discovery, stored as data and simulated safely.

A candidate is a **candidate (not a verified UNDE model)**. It is never added to
``unde.models.SPECS`` or the UNDE registry; there is no code path that promotes it.
Promotion is a manual process (docs/CANDIDATE_MODELS.md).

Kinds:

* ``algebraic``: ``target = f(inputs)`` (from D11);
* ``ode``: one right-hand side per state (from D12 or written by hand);
* ``network-ode``: per state a node term ``f(x_i)`` and a coupling term ``g(x_i, x_j)``
  summed over the neighbours (see :mod:`usde.simulation.ode`);
* ``graph-generator``: a fitted graph generator (from D16), stored as a generator spec
  (``{"generator", "args"}``) that :func:`usde.structure.generators.build_from_spec`
  rebuilds; it has no equations;
* ``growth-rule``: a growth rule (from D16's growth-rule discovery), stored as a spec
  (``{"process", "n", "m" | "n_edges", "weight", "variables"}``) whose weight is an
  expression tree; :func:`usde.structure.growth.rule_from_spec` rebuilds it.

Expressions are stored as validated tree dictionaries (:func:`usde.expressions.to_dict`)
and re-validated every time a candidate is loaded.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import Field, model_validator

from . import storage
from .expressions import Expr, ExpressionError, from_dict, to_infix, variables
from .schemas import Num, Record, utcnow

CANDIDATE_LABEL: Final = "candidate (not a verified UNDE model)"
CandidateKind = Literal["algebraic", "ode", "network-ode", "graph-generator", "growth-rule"]


class CandidateParameter(Record):
    name: str
    #: a number, one value per node (network-ode), or unknown
    value: float | list[float] | None = None
    low: Num = None
    high: Num = None
    unit: str | None = None
    note: str = ""


class CandidateModel(Record):
    id: str
    name: str = ""
    kind: CandidateKind
    #: algebraic: [target]; ode / network-ode: the states
    states: list[str]
    #: algebraic: the inputs
    inputs: list[str] = Field(default_factory=list)
    #: algebraic: {target: tree}; ode: {state: right-hand side}
    equations: dict[str, dict[str, Any]] = Field(default_factory=dict)
    #: network-ode: {state: node term f}, {state: coupling term g}
    node_terms: dict[str, dict[str, Any]] = Field(default_factory=dict)
    coupling_terms: dict[str, dict[str, Any]] = Field(default_factory=dict)
    parameters: list[CandidateParameter] = Field(default_factory=list)
    #: graph-generator: {"generator", "args", "seed"} (see usde.structure.generators.check_spec)
    generator_spec: dict[str, Any] = Field(default_factory=dict)
    #: growth-rule: see usde.structure.growth.GrowthRule.spec
    growth_rule: dict[str, Any] = Field(default_factory=dict)
    source_experiment: str | None = None
    source_candidate: str | None = None
    evidence_status: Literal["candidate"] = "candidate"
    label: Literal["candidate (not a verified UNDE model)"] = CANDIDATE_LABEL
    provenance: dict[str, Any] = Field(default_factory=dict)
    created: str = Field(default_factory=utcnow)

    @model_validator(mode="after")
    def _check(self) -> CandidateModel:
        validate(self)
        return self

    # ------------------------------------------------------------ helpers
    def trees(self) -> dict[str, Expr]:
        return {k: from_dict(v) for k, v in self.equations.items()}

    def node_trees(self) -> dict[str, Expr]:
        return {k: from_dict(v) for k, v in self.node_terms.items()}

    def coupling_trees(self) -> dict[str, Expr]:
        return {k: from_dict(v) for k, v in self.coupling_terms.items()}

    def param_values(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for p in self.parameters:
            if p.value is None:
                raise ExpressionError(f"parameter {p.name!r} has no value")
            out[p.name] = p.value
        return out

    def describe(self) -> dict[str, str]:
        """Infix text of every equation (display only)."""
        out: dict[str, str] = {}
        if self.kind == "graph-generator":
            args = ", ".join(f"{k}={v}" for k, v in self.generator_spec.get("args", {}).items())
            out["graph"] = f"{self.generator_spec.get('generator')}({args})"
        if self.kind == "growth-rule":
            from .structure.growth import describe_spec

            out["graph"] = describe_spec(self.growth_rule)
        for k, e in self.trees().items():
            out[f"d{k}/dt" if self.kind == "ode" else k] = to_infix(e)
        for k, e in self.node_trees().items():
            out[f"d{k}_i/dt (node)"] = to_infix(e)
        for k, e in self.coupling_trees().items():
            out[f"d{k}_i/dt (coupling, summed over j)"] = to_infix(e)
        return out


def validate(model: CandidateModel) -> None:
    """Check ids, names, trees and that every name in an equation is known."""
    storage.check_id(model.id, "candidate id")
    names = list(model.states) + list(model.inputs) + [p.name for p in model.parameters]
    if len(set(names)) != len(names):
        raise ExpressionError("states, inputs and parameters must have different names")
    for n in names:
        if not n.isidentifier() or n in ("t",) or n.endswith(("_i", "_j")):
            raise ExpressionError(f"invalid name {n!r}")
    params = {p.name for p in model.parameters}
    if model.kind != "graph-generator" and model.generator_spec:
        raise ExpressionError("only a graph-generator candidate has a generator spec")
    if model.kind != "growth-rule" and model.growth_rule:
        raise ExpressionError("only a growth-rule candidate has a growth rule")
    if model.kind == "growth-rule":
        if (model.equations or model.node_terms or model.coupling_terms or model.inputs or model.states
                or model.parameters):
            raise ExpressionError("a growth-rule candidate has a growth rule only")
        from .structure.growth import rule_from_spec

        try:
            rule_from_spec(model.growth_rule)
        except ValueError as e:
            raise ExpressionError(str(e)) from e
        return
    if model.kind == "graph-generator":
        if model.equations or model.node_terms or model.coupling_terms or model.inputs or model.states:
            raise ExpressionError("a graph-generator candidate has a generator spec and parameters only")
        from .structure.generators import check_spec

        try:
            check_spec(model.generator_spec)
        except ValueError as e:
            raise ExpressionError(str(e)) from e
        return
    if model.kind == "algebraic":
        if len(model.states) != 1 or set(model.equations) != set(model.states):
            raise ExpressionError("an algebraic candidate has one target and one equation for it")
        if model.node_terms or model.coupling_terms:
            raise ExpressionError("an algebraic candidate has no network terms")
        known = set(model.inputs) | params
    elif model.kind == "ode":
        if set(model.equations) != set(model.states):
            raise ExpressionError("an ode candidate needs exactly one equation per state")
        if model.node_terms or model.coupling_terms or model.inputs:
            raise ExpressionError("an ode candidate has no inputs and no network terms")
        known = set(model.states) | params | {"t"}
    else:
        if model.equations or model.inputs:
            raise ExpressionError("a network-ode candidate uses node_terms and coupling_terms only")
        if not set(model.node_terms) | set(model.coupling_terms) <= set(model.states):
            raise ExpressionError("network terms for unknown states")
        if not model.node_terms and not model.coupling_terms:
            raise ExpressionError("a network-ode candidate needs at least one term")
        known = set(model.states) | params | {"t"}
        pair = ({f"{s}_i" for s in model.states} | {f"{s}_j" for s in model.states} | params
                | {f"{p}_i" for p in params} | {f"{p}_j" for p in params} | {"t"})
        for k, d in model.coupling_terms.items():
            bad = variables(from_dict(d)) - pair
            if bad:
                raise ExpressionError(f"coupling term of {k!r} uses unknown names {sorted(bad)}")
        for k, d in model.node_terms.items():
            bad = variables(from_dict(d)) - known
            if bad:
                raise ExpressionError(f"node term of {k!r} uses unknown names {sorted(bad)}")
        return
    for k, d in model.equations.items():
        bad = variables(from_dict(d)) - known
        if bad:
            raise ExpressionError(f"equation for {k!r} uses unknown names {sorted(bad)}")


def new_id() -> str:
    return "cand-" + uuid.uuid4().hex[:12]


class CandidateNotFound(KeyError):
    pass


class CandidateStore:
    """Candidates as JSON files under ``<data root>/candidates/``."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = storage.data_root(root) / "candidates"
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, cand_id: str) -> Path:
        storage.check_id(cand_id, "candidate id")
        return self.root / f"{cand_id}.json"

    def save(self, model: CandidateModel) -> CandidateModel:
        model = CandidateModel.model_validate(model.model_dump())
        storage.atomic_write_json(self._path(model.id), model)
        return model

    def get(self, cand_id: str) -> CandidateModel:
        path = self._path(cand_id)
        if not path.exists():
            raise CandidateNotFound(cand_id)
        return CandidateModel.model_validate(storage.read_json(path))

    def list(self) -> list[CandidateModel]:
        out = [CandidateModel.model_validate(storage.read_json(p)) for p in sorted(self.root.glob("cand-*.json"))]
        out.sort(key=lambda c: c.created, reverse=True)
        return out

    def from_experiment(self, experiments: Any, exp_id: str, candidate_id: str | None = None,
                        name: str = "") -> CandidateModel:
        """Store one candidate equation of an experiment (default: the recommended one)."""
        from .expressions import free_constants, with_constants

        exp = experiments.get(exp_id)
        res = experiments.result(exp_id)
        if res.engine_id == "D16":
            want16 = candidate_id or res.recommended_id
            models = [dict(m) for m in res.details.get("candidate_models", [])]
            pick = next((m for m in models if m.get("id") == want16
                         or m.get("generator_spec", {}).get("generator") == want16
                         or m.get("growth_rule", {}).get("process") == want16), None)
            if pick is None:
                raise CandidateNotFound(f"experiment {exp_id} has no generator candidate {want16!r}"
                                        + ("" if models else " (no generator was fitted)"))
            pick.update(id=new_id(), name=name or pick.get("name", ""), source_experiment=exp_id,
                        source_candidate=(pick.get("generator_spec", {}).get("generator")
                                          or pick.get("growth_rule", {}).get("process")), created=utcnow())
            return self.save(CandidateModel.model_validate(pick))
        if res.engine_id == "D12" and "candidate_model" in res.details:
            cm = dict(res.details["candidate_model"])
            cm.update(id=new_id(), name=name or cm.get("name", ""), source_experiment=exp_id)
            return self.save(CandidateModel.model_validate(cm))
        want = candidate_id or res.recommended_id
        eq = next((c for c in res.candidates if c.id == want), None)
        if eq is None:
            raise CandidateNotFound(f"experiment {exp_id} has no candidate {want!r}")
        tree = from_dict(eq.expression)
        consts = free_constants(tree)
        # free constants become named parameters c0, c1, ... so they can be refitted or changed
        pnames = [f"c{k}" for k in range(len(consts))]
        inputs = sorted(variables(tree))
        clash = set(pnames) & set(inputs)
        if clash:
            pnames = [f"param_{k}" for k in range(len(consts))]
        placeholder = with_constants(tree, [float(k) for k in range(len(consts))])
        named = _consts_to_vars(placeholder, pnames)
        target = eq.lhs or exp.configuration.objective.target or "y"
        params = [CandidateParameter(name=n, value=float(v),
                                     low=next((p.low for p in eq.parameters if p.name == f"c{k}"), None),
                                     high=next((p.high for p in eq.parameters if p.name == f"c{k}"), None))
                  for k, (n, v) in enumerate(zip(pnames, consts, strict=True))]
        model = CandidateModel(id=new_id(), name=name or f"{target} = {eq.infix}", kind="algebraic",
                               states=[target], inputs=inputs, equations={target: _to_dict(named)},
                               parameters=params, source_experiment=exp_id, source_candidate=eq.id,
                               provenance={"engine": res.engine_id, "backend": eq.backend,
                                           "dataset": exp.configuration.dataset.model_dump()})
        return self.save(model)


def _to_dict(e: Expr) -> dict[str, Any]:
    from .expressions import to_dict

    return to_dict(e)


def _consts_to_vars(expr: Expr, names: list[str]) -> Expr:
    """Replace the k-th free constant (whose value was set to k) by the variable ``names[k]``."""
    from .expressions import Binary, Const, Unary, Var

    if isinstance(expr, Const):
        return Var(names[int(expr.value)]) if not expr.fixed else expr
    if isinstance(expr, Var):
        return expr
    if isinstance(expr, Unary):
        return Unary(expr.op, _consts_to_vars(expr.arg, names))
    assert isinstance(expr, Binary)
    return Binary(expr.op, _consts_to_vars(expr.left, names), _consts_to_vars(expr.right, names))
