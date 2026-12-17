"""Closed forms for the AC power flow equations (PM-150; equation numbers of
Cetinay, Soltan, Kuipers, Zussman, Van Mieghem 2018).  They are this
library's own solutions of the source's Eq. 1 for two nodes; the source
prints none.  :mod:`unde.analytic` re-exports the functions.
"""

from __future__ import annotations

import math

__all__ = ["power_flow_lossless_line_angle", "power_flow_two_node_limit", "power_flow_two_node_voltage"]


def power_flow_two_node_voltage(p_demand: float, q_demand: float, resistance: float, reactance: float,
                                v_slack: float = 1.0) -> tuple[float, float]:
    """Voltage magnitude and angle of a node that draws the power P + iQ
    through one line of impedance r + ix from a slack node held at the
    voltage ``v_slack`` (angle 0).

    Eq. 1 for the drawing node, V2 conj(V2) = v conj(V2) - (r + ix)(P - iQ),
    has the imaginary part Im V2 = -(xP - rQ)/v and the real part
    (Re V2)^2 - v Re V2 + (Im V2)^2 + rP + xQ = 0.  The larger root is
    returned (the operating point; the smaller one is the low-voltage
    solution).  Raises ``ValueError`` when the equation has no real root: the
    line cannot deliver that power.
    """
    if not v_slack > 0:
        raise ValueError("the slack voltage must be positive")
    imag = -(reactance * p_demand - resistance * q_demand) / v_slack
    disc = v_slack * v_slack - 4.0 * (imag * imag + resistance * p_demand + reactance * q_demand)
    if disc < 0:
        raise ValueError("no solution: the line cannot deliver this power")
    real = 0.5 * (v_slack + math.sqrt(disc))
    return math.hypot(real, imag), math.atan2(imag, real)


def power_flow_two_node_limit(reactance: float, v_slack: float = 1.0) -> float:
    """Largest active power a node can draw (with Q = 0) through one lossless
    line of reactance x from a slack node at ``v_slack``: v^2 / (2x), where
    the two roots of :func:`power_flow_two_node_voltage` meet."""
    if not (reactance > 0 and v_slack > 0):
        raise ValueError("the reactance and the slack voltage must be positive")
    return v_slack * v_slack / (2.0 * reactance)


def power_flow_lossless_line_angle(power: float, susceptance: float, v_from: float = 1.0,
                                   v_to: float = 1.0) -> float:
    """Angle difference across a lossless line that carries the active power
    P between two nodes whose voltage magnitudes are held: Eq. 2 with G = 0
    gives P = b |V_i||V_k| sin(theta_ik), so theta_ik = asin(P / (b |V_i||V_k|)).
    Raises ``ValueError`` when |P| exceeds b |V_i||V_k|, the most the line can
    carry.  For small P this is the DC power flow value P / b (Eq. 4)."""
    if not (susceptance > 0 and v_from > 0 and v_to > 0):
        raise ValueError("the susceptance and the voltages must be positive")
    ratio = power / (susceptance * v_from * v_to)
    if abs(ratio) > 1.0:
        raise ValueError("no solution: the line cannot carry this power")
    return math.asin(ratio)
