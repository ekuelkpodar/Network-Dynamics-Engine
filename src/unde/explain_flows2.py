"""Explanations for the AC power flow equations (PM-150).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic
from .spec import ModelSpec, PowerFlowRule


def _power(rule: Any) -> bool:
    return isinstance(rule, PowerFlowRule)


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not _power(rule):
        return None
    return [
        "The network is an electricity grid in steady state: nodes are buses, links are lines. "
        "Every node has a voltage with a magnitude |V| and a phase angle θ.",
        "Power is fed in at some nodes and drawn at others. It comes in two kinds: active power "
        "P, which does work, and reactive power Q, which the alternating current swings back "
        "and forth. Both travel over the lines, and how much goes where depends on the voltages "
        "at the two ends of each line.",
        "At every node the power fed in must equal the power that leaves over its lines: "
        "P_i = Σ_k |V_i||V_k| (G_ik cos θ_ik + B_ik sin θ_ik) and "
        "Q_i = Σ_k |V_i||V_k| (G_ik sin θ_ik − B_ik cos θ_ik), where θ_ik is the angle "
        "difference and G + iB is the admittance matrix made from the lines.",
        "A line with link weight b (its susceptance, 1/x) and resistance r = (r/x)·x has the "
        "admittance 1/(r + ix). With r/x = 0 the lines lose nothing; otherwise part of the power "
        "is lost as heat in the lines.",
        "Three kinds of node. A node with a voltage set-point of 0 has its P and Q given; its "
        "voltage is solved for. A voltage-controlled node (a generator with a set-point) has "
        "its P and its voltage magnitude given; its angle is solved for and its Q is whatever "
        "holds the voltage. In every connected part one voltage-controlled node, the one with "
        "the largest P, is the slack node: its voltage is fixed (angle 0) and its P is whatever "
        "is needed to balance supply, demand and losses, which are not known in advance.",
        "The equations are nonlinear and are solved step by step: starting from |V| = 1 and "
        "θ = 0 everywhere, each step (one Newton iteration) corrects all unknown voltages at "
        "once. The run ends when no equation is off by more than the tolerance, usually after "
        "3 to 6 steps.",
        "If the load is too heavy for the lines the equations have no solution. The iteration "
        "then does not settle and the run ends at the step limit with converged = 0; the "
        "voltages shown are then not a solution. The source treats this as a part of the grid "
        "that cannot operate.",
        "Each step solves one large linear system. On very large networks whose system can "
        "neither be factorised within a fixed memory budget nor be solved iteratively the run "
        "stops with the reason 'size-limit'; grids of up to about 25,000 nodes and sparse "
        "random networks of 20,000 nodes have been run.",
        "For small angle differences, lossless lines and voltages near 1 the equations become "
        "the linear DC power flow (PM-149): P_i = Σ_k B_ik (θ_i − θ_k).",
        "Nothing is random and there is no initial condition to choose. The solution method "
        "and the stopping rule are this library's; the source states the equations and says "
        "only that they are solved iteratively. All quantities are in per unit: a voltage of 1 "
        "is the nominal voltage.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not this module's."""
    if not _power(rule):
        return None
    return [
        "largest mismatch: by how much the worst balance equation is still off. It falls "
        "faster and faster (roughly squaring at each step) when a solution exists.",
        "lowest voltage: the smallest voltage magnitude in the grid. Voltages sag under load; "
        "values far below 1 mean the grid is near the limit of what it can carry.",
        "largest angle difference: the largest phase-angle difference across a line, in "
        "radians. The DC approximation assumes it is small.",
        "converged (in the summary): 1 when the equations are met, 0 when the run stopped "
        "without a solution.",
        "total_loss, slack_power (in the summary): the power lost in the lines, and the active "
        "power the slack nodes had to supply. largest_flow is the largest line flow "
        "(|S_ik| + |S_ki|)/2, the quantity the source compares with a line's capacity.",
        "The per-node table of a single run gives voltage magnitude, angle, and the active and "
        "reactive power fed in at every node; the per-line table gives the flow, the power "
        "entering the line at each end, and the loss.",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to the limits of the equations."""
    if not _power(spec.rule):
        return []
    try:
        active = np.asarray(p["active"], np.float64)
        reactive = np.asarray(p["reactive"], np.float64)
        voltage = np.asarray(p["voltage"], np.float64)
        ratio = float(p["r_over_x"])
        if not (active.shape == reactive.shape == voltage.shape and active.ndim == 1):
            return []
        held = int(np.count_nonzero(voltage > 0))
        out = [f"{held} of {active.size} nodes are voltage-controlled; at the other "
               f"{active.size - held} the voltage is solved for. Given supply adds up to "
               f"{active[active > 0].sum():.4g} and demand to {-active[active < 0].sum():.4g}; the "
               "slack node makes up the difference and the losses."]
        out.append("r/x = 0: the lines lose no power, so supply equals demand in the solution."
                   if ratio == 0 else
                   f"r/x = {ratio:g}: each line loses r·|current|² as heat; see total_loss.")
        if getattr(graph, "kind", "none") == "static" and graph.weights is None:
            out.append("This network has no link weights: every line has susceptance 1. Such a "
                       "line can deliver at most 0.5 to a node whose voltage is not held (less "
                       "with reactive demand or resistance) and at most 1 between two nodes held "
                       "at voltage 1, so keep the powers well below that or give the lines "
                       "larger weights.")
        if (getattr(graph, "kind", "none") == "static" and graph.n_nodes == 2 and graph.n_edges == 1
                and active.size == 2 and held == 1):
            b = 1.0 if graph.weights is None else float(np.asarray(graph.weights)[0])
            load = int(np.flatnonzero(voltage == 0)[0])
            v0 = float(voltage[1 - load])
            try:
                vm, _ = analytic.power_flow_two_node_voltage(-active[load], -reactive[load], ratio / b,
                                                             1.0 / b, v0)
                out.append(f"Two nodes and one line: the exact solution has |V| = {vm:.6g} at node "
                           f"{load}. With lossless lines and no reactive demand the line could "
                           f"deliver at most {analytic.power_flow_two_node_limit(1.0 / b, v0):.4g}.")
            except ValueError:
                out.append("Two nodes and one line: the equations have no solution for this demand "
                           "(the line cannot deliver it); the run will end without converging.")
        return out
    except (ValueError, TypeError, KeyError, IndexError):
        return []
