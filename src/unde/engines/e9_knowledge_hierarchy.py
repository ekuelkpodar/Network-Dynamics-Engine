"""Engine E9, problem escalation in a knowledge-based hierarchy (L. Garicano,
'Hierarchies and the organization of knowledge in production', J. Polit.
Econ. 108 (2000) 874-904, Sections II-III).

Executes :class:`~unde.spec.KnowledgeHierarchyRule`.  Problems Z are drawn
from an exponential density with parameter ``lam`` (problems ordered from
most to least common).  Production workers know the interval [0, z_w);
layer i >= 1 of problem solvers knows [z_w + (i - 1) z_s, z_w + i z_s).  A
problem a production worker cannot solve is passed to layer 1, then to
layer 2 and so on, until someone knows it (Section II.B and Fig. 2), or
until the organization has no more layers.  Asking a layer costs it h
units of time, whether or not it knows the answer.

With ``knowledge = "optimal"`` the knowledge intervals are the optimum of
Section III.A for learning cost c and helping cost h,
z_s* = ln(lam/c - ln h)/lam (11), z_w* = z_s* + ln(h)/lam (12), with span of
control s = lam/c - ln h (13) and output per capita y* (14); with
``"given"`` they are the parameters ``worker_knowledge`` and
``solver_knowledge``.  Layer sizes follow the time constraint (7):
beta_i = h beta_0 exp(-lam (z_w + (i - 1) z_s)) for i >= 1, normalized to
sum one over the layers kept.

Each step draws one problem and passes it up; the run records the share of
problems solved on the production floor, the mean number of layers asked
(the delay d of Section III.B) and each layer's helping time per unit of
its members' time, which is one at the optimum.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import KnowledgeHierarchyRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("lam", "cost", "helping", "layers", "problems", "worker_knowledge",
         "solver_knowledge")
MAX_LAYERS = 200


def optimum(lam: float, c: float, h: float) -> dict[str, float]:
    """Section III.A optimum: z_s* (11), z_w* (12), span s (13), output y* (14), the
    frequency 1 - F(z_w) with which problem solvers are asked and the delay
    E d = 1 / (h (lam / c - ln h - 1)) (Proposition 5's proof)."""
    s = lam / c - math.log(h)
    z_s = math.log(s) / lam
    z_w = z_s + math.log(h) / lam
    return {
        "span": s, "z_s": z_s, "z_w": z_w,
        "output": 1.0 - (c / lam) * (1.0 + math.log(h * lam / c - h * math.log(h))),
        "asked": 1.0 / (h * s),
        "delay": 1.0 / (h * (s - 1.0)),
        "worker_share": (s - 1.0) / s,
        "interior": h * s > 1.0,
    }


def layers_needed(lam: float, c: float, h: float, delta: float) -> int:
    """Equation (15) as printed: the fewest layers L leaving a share delta of problems
    unsolved, L = ceil(-ln(delta h) / ln(lam/c - ln h))."""
    return math.ceil(-math.log(delta * h) / math.log(lam / c - math.log(h)))


def unsolved_after(lam: float, z_w: float, z_s: float, layers: int) -> float:
    """1 - F(z_w + L z_s): the share of problems that L layers of solvers leave unsolved."""
    return math.exp(-lam * (z_w + layers * z_s))


def output_per_capita(lam: float, c: float, h: float, z: NDArray[np.float64]) -> float:
    """Equation (8) for knowledge lengths z = (z_0, z_1, ..., z_L) (z_0 for production
    workers), truncated at the last layer given: net output per capita."""
    z = np.asarray(z, dtype=float)
    cum = np.cumsum(z)
    prev = np.concatenate([[0.0], cum[:-1]])
    num = (1.0 - math.exp(-lam * cum[-1])) - c * z[0] \
        - c * h * float(np.sum(z[1:] * np.exp(-lam * prev[1:])))
    den = 1.0 + h * float(np.sum(np.exp(-lam * cum[:-1])))
    return num / den


class KnowledgeHierarchyEngine(SteppedEngine):
    """Engine E9 for knowledge-based hierarchies (see the module docstring)."""

    code = "E9"
    default_max_steps = 10_000_000
    time_label = "Problems"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: KnowledgeHierarchyRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, KnowledgeHierarchyRule)
        c = self._values(params, rule)
        if c["lam"] <= 0 or c["cost"] <= 0 or c["helping"] <= 0:
            raise ValueError(f"{spec.id}: lambda, learning cost and helping cost must be "
                             "positive")
        if c["layers"] != int(c["layers"]) or not 0 <= c["layers"] <= MAX_LAYERS:
            raise ValueError(f"{spec.id}: layers of problem solvers must be a whole number "
                             f"in 0..{MAX_LAYERS}")
        if c["problems"] != int(c["problems"]) or not 1 <= c["problems"] <= 10_000_000:
            raise ValueError(f"{spec.id}: problems must be a whole number in 1..10,000,000")
        if rule.knowledge == "optimal":
            s = c["lam"] / c["cost"] - math.log(c["helping"])
            if s <= 1.0:
                raise ValueError(f"{spec.id}: the optimum needs lambda/c - ln h > 1")
            if c["helping"] * s <= 1.0:
                raise ValueError(f"{spec.id}: production workers would learn nothing "
                                 "(the interior optimum needs h (lambda/c - ln h) > 1)")
        elif c["worker_knowledge"] < 0 or c["solver_knowledge"] <= 0:
            raise ValueError(f"{spec.id}: knowledge intervals must be non-negative "
                             "(positive for problem solvers)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        c: dict[str, Any] = self._values(params, rule)
        lam, h, L = c["lam"], c["helping"], int(c["layers"])
        if rule.knowledge == "optimal":
            opt = optimum(lam, c["cost"], h)
            z_w, z_s = opt["z_w"], opt["z_s"]
        else:
            z_w, z_s = c["worker_knowledge"], c["solver_knowledge"]
        edges = z_w + z_s * np.arange(L + 1)  # upper ends of each level's knowledge
        rel = np.concatenate([[1.0], h * np.exp(-lam * edges[:-1])])  # beta_i / beta_0
        c.update(z_w=z_w, z_s=z_s, edges=edges, beta=rel / rel.sum())
        return c

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("solved on the floor", "solved by problem solvers", "unsolved",
                "mean layers asked")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        L = len(c["edges"]) - 1
        state.data.update(rng=generator(state.seed), level=np.zeros(L + 2, np.int64),
                          asked=np.zeros(L + 1, np.int64), layers_asked=0, n=0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        n = d["n"]
        if n == 0:
            return [0.0, 0.0, 0.0, 0.0]
        lv = d["level"]
        return [lv[0] / n, lv[1:-1].sum() / n, lv[-1] / n, d["layers_asked"] / n]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        z = d["rng"].exponential(1.0 / c["lam"])
        edges = c["edges"]
        k = int(np.searchsorted(edges, z, side="right"))  # level that knows Z (L+1: nobody)
        d["level"][k] += 1
        top = min(k, len(edges) - 1)  # layers 1..top are asked
        d["asked"][1:top + 1] += 1
        d["layers_asked"] += top
        d["n"] += 1
        state.time = float(d["n"])
        return "absorbed" if d["n"] >= int(c["problems"]) else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        n = max(d["n"], 1)
        lv = d["level"]
        beta = c["beta"]
        # helping time per member of layer i per unit of time: h * (problems reaching i per
        # production worker) / (beta_i / beta_0), with one problem per production worker
        load = [float(c["helping"] * d["asked"][i] / n * beta[0] / beta[i])
                for i in range(1, len(beta))]
        out: dict[str, Any] = {
            "problems": d["n"],
            "worker_knowledge": c["z_w"], "solver_knowledge": c["z_s"],
            "solved_on_floor": float(lv[0] / n),
            "asked_problem_solvers": float(1.0 - lv[0] / n),
            "solved_by_layer": [float(x / n) for x in lv[1:-1]],
            "unsolved": float(lv[-1] / n),
            "mean_layers_asked": float(d["layers_asked"] / n),
            "layer_shares": beta.tolist(),
            "spans_of_control": (beta[:-1] / beta[1:]).tolist() if beta.size > 1 else [],
            "helping_load": load,
            "output_per_capita": output_per_capita(
                c["lam"], c["cost"], c["helping"],
                np.concatenate([[c["z_w"]], np.full(len(beta) - 1, c["z_s"])])),
        }
        if state.compiled.rule.knowledge == "optimal":
            opt = optimum(c["lam"], c["cost"], c["helping"])
            out.update(theory_output=opt["output"], theory_span=opt["span"],
                       theory_asked=opt["asked"], theory_delay=opt["delay"])
        return out

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return max(1, int(state.compiled.data["problems"]) // max(n_frames, 1))
