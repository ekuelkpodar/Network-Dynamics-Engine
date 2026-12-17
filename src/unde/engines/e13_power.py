"""Engine E13 for the AC power flow equations.

Executes :class:`~unde.spec.PowerFlowRule` (Cetinay, Soltan, Kuipers, Zussman,
Van Mieghem 2018, Section 2.1).  Every node (bus) i has a complex voltage
V_i = |V_i| exp(i theta_i).  With the admittance matrix Y = G + iB of the
network, the power fed into the network at node i is (their Eq. 1)

    S_i = P_i + i Q_i = V_i conj((Y V)_i),

that is (their Eqs. 2 and 3, with theta_ik = theta_i - theta_k)

    P_i = sum_k |V_i||V_k| (G_ik cos theta_ik + B_ik sin theta_ik),
    Q_i = sum_k |V_i||V_k| (G_ik sin theta_ik - B_ik cos theta_ik).

What is given and what is solved for (the source names the three kinds of
node in its Section 3.1 without setting the problem out; this is the reading
used here):

* a node whose voltage is not controlled: P_i and Q_i are given, |V_i| and
  theta_i are unknown;
* a voltage-controlled node: P_i and |V_i| are given, theta_i is unknown and
  Q_i follows;
* one slack node in every connected part: V_i is given (its set-point, angle
  0) and P_i, Q_i follow, so that the slack node makes up the losses.  The
  slack node is "the voltage-controlled node with the maximum power output"
  of its part (Section 3.1).

The network gives Y: a line between i and k with edge weight b (the
susceptance of PM-149, b = 1/x for a line of reactance x) and resistance
r = rho x has the series admittance y = 1 / (r + i x) = b (rho - i) / (1 + rho^2),
and Y_ik = -y, Y_ii = sum of the y of the lines at i.  With rho = 0 this is
Y = iB with exactly the B of the DC power flow equations.

The equations are nonlinear and are solved by Newton's method in the unknown
angles and magnitudes, from the flat start |V| = 1, theta = 0 (the point about
which the source linearises).  One step of the engine is one Newton iteration:
one linear system with the Jacobian, solved with a bounded amount of memory
(:func:`solve_linear`; a system too large for that ends the run with
"size-limit").  The run ends ("absorbed") when no equation is off by more than
the tolerance.  The method is this library's choice: the source says only
that the equations are solved iteratively (with MATPOWER) and that the
iteration may fail to converge, in which case no solution is reported here
either.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components, reverse_cuthill_mckee
from scipy.sparse.linalg import gmres, splu

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, PowerFlowRule
from .base import Compiled
from .e13_network_solver import edge_list
from .stepped import SteppedEngine, SteppedState

Arr = NDArray[np.float64]
Cplx = NDArray[np.complex128]
Idx = NDArray[np.int64]

#: systems with at most this many unknowns are always factorised (their factors
#: hold at most 2 x 3000^2 numbers, 144 MB)
DIRECT_LIMIT = 3000
#: largest number of entries the factors of a larger system may have at worst (400 MB)
FILL_BUDGET = 50_000_000
#: GMRES steps tried on a system that is not factorised
ITERATIVE_STEPS = 500
#: node states shown by an interface
SLACK, CONTROLLED, GIVEN = 0, 1, 2


# ---------------------------------------------------------------- kernels
def series_admittance(susceptance: Arr, resistance_ratio: float) -> Cplx:
    """y = 1 / (r + i x) of lines with reactance x = 1 / ``susceptance`` and
    resistance r = ``resistance_ratio`` times x."""
    rho = float(resistance_ratio)
    return np.asarray(susceptance * (rho - 1j) / (1.0 + rho * rho), np.complex128)


def admittance_matrix(n: int, eu: Idx, ev: Idx, y: Cplx) -> Any:
    """The admittance matrix of a network of lines with series admittances
    ``y`` and nothing else: Y_ik = -y_ik, Y_ii = sum over the lines at i of y."""
    rows = np.concatenate([eu, ev, eu, ev])
    cols = np.concatenate([ev, eu, eu, ev])
    data = np.concatenate([-y, -y, y, y])
    return sp.coo_array((data, (rows, cols)), shape=(n, n)).tocsr()


def injected_power(ybus: Any, v: Cplx) -> Cplx:
    """S_i = V_i conj((Y V)_i) at every node (the source's Eq. 1)."""
    return np.asarray(v * np.conj(ybus @ v), np.complex128)


def power_jacobians(ybus: Any, v: Cplx) -> tuple[Any, Any]:
    """Derivatives of S = V conj(Y V) with respect to the angles and to the
    magnitudes of the voltages, as two sparse complex matrices.

    With V = |V| exp(i theta): dV/dtheta = i V and dV/d|V| = V / |V|, hence
    dS/dtheta = i diag(V) conj(diag(Y V) - Y diag(V)) and
    dS/d|V| = diag(V) conj(Y diag(V/|V|)) + conj(diag(Y V)) diag(V/|V|).
    """
    current = ybus @ v
    dv = sp.diags_array(v)
    di = sp.diags_array(current)
    dn = sp.diags_array(v / np.abs(v))
    by_angle = 1j * (dv @ (di - ybus @ dv).conj())
    by_magnitude = dv @ (ybus @ dn).conj() + di.conj() @ dn
    return by_angle.tocsr(), by_magnitude.tocsr()


def mismatch(ybus: Any, v: Cplx, p: Arr, q: Arr, angle_free: Idx, magnitude_free: Idx) -> Arr:
    """By how much Eqs. 2 and 3 are off: P_i(V) - P_i at the nodes whose angle
    is unknown, then Q_i(V) - Q_i at the nodes whose magnitude is unknown."""
    s = injected_power(ybus, v)
    return np.concatenate([s.real[angle_free] - p[angle_free], s.imag[magnitude_free] - q[magnitude_free]])


class SystemTooLarge(RuntimeError):
    """The linear system of one Newton iteration is too large to factorise
    within the memory budget and the iterative method did not solve it."""


def solve_linear(matrix: Any, rhs: Arr) -> Arr:
    """Solve one Newton system with a bounded amount of memory.

    Sparse LU factorisation is exact and fast when the factors stay sparse
    (grids and other networks that can be cut into pieces through few nodes)
    but its factors fill in on large random networks, up to the full k x k
    for k unknowns.  It is therefore used when k is at most
    :data:`DIRECT_LIMIT`, or when the matrix can be reordered into a band so
    narrow that even the band's factors (at most k (3 w + 1) entries for
    half-width w) fit :data:`FILL_BUDGET`.  Otherwise the system is tried with
    GMRES (preconditioned by the diagonal, at most :data:`ITERATIVE_STEPS`
    steps); if the equations are then not met to a relative 1e-9,
    :class:`SystemTooLarge` is raised.  Raises ``RuntimeError`` when the
    matrix is singular.
    """
    singular = ("the power flow iteration cannot continue: its equations are singular at the "
                "present voltages (no solution was found)")
    k = rhs.size
    direct = k <= DIRECT_LIMIT
    if not direct:
        pattern = (abs(matrix) + abs(matrix).T).tocsr()
        order = reverse_cuthill_mckee(pattern, symmetric_mode=True)
        place = np.empty(k, np.int64)
        place[order] = np.arange(k)
        coo = pattern.tocoo()
        half_width = int(np.abs(place[coo.row] - place[coo.col]).max(initial=0))
        direct = k * (3 * half_width + 1) <= FILL_BUDGET
    if direct:
        try:
            x = splu(matrix).solve(rhs)
        except RuntimeError as exc:  # the factorisation met a zero pivot
            raise RuntimeError(singular) from exc
        if not np.all(np.isfinite(x)):
            raise RuntimeError(singular)
        return np.asarray(x, np.float64)
    diagonal = matrix.diagonal()
    if np.any(diagonal == 0.0) or not np.all(np.isfinite(diagonal)):
        raise RuntimeError(singular)
    scale = float(np.abs(rhs).max(initial=0.0))
    if scale == 0.0:
        return np.zeros(k)
    x, _ = gmres(matrix, rhs, M=sp.diags_array(1.0 / diagonal), rtol=1e-11, atol=0.0, restart=50,
                 maxiter=ITERATIVE_STEPS // 50)
    if not (np.all(np.isfinite(x)) and float(np.abs(matrix @ x - rhs).max()) <= 1e-9 * scale):
        raise SystemTooLarge(f"the network is too large for this solver: {k} unknowns that can "
                             "neither be factorised within the memory budget nor be solved "
                             "iteratively")
    return np.asarray(x, np.float64)


def newton_step(ybus: Any, v: Cplx, p: Arr, q: Arr, angle_free: Idx, magnitude_free: Idx) -> Cplx:
    """One Newton iteration on the unknown angles and magnitudes.

    Raises ``RuntimeError`` when the Jacobian is singular or the step is not
    finite: the iteration cannot go on from this point; and
    :class:`SystemTooLarge` when the system is too large (see :func:`solve_linear`).
    """
    f = mismatch(ybus, v, p, q, angle_free, magnitude_free)
    by_angle, by_magnitude = power_jacobians(ybus, v)
    jac = sp.block_array([
        [by_angle[angle_free][:, angle_free].real, by_magnitude[angle_free][:, magnitude_free].real],
        [by_angle[magnitude_free][:, angle_free].imag, by_magnitude[magnitude_free][:, magnitude_free].imag],
    ]).tocsc()
    dx = solve_linear(jac, -f)
    k = angle_free.size
    angle = np.angle(v)
    magnitude = np.abs(v)
    angle[angle_free] += dx[:k]
    magnitude[magnitude_free] += dx[k:]
    return np.asarray(magnitude * np.exp(1j * angle), np.complex128)


def choose_slack(label: NDArray[Any], controlled: NDArray[np.bool_], p: Arr) -> Idx:
    """The slack node of every connected part: its voltage-controlled node with
    the largest power output (the source's Section 3.1); the lowest-numbered
    one among equals.  -1 for a part without a voltage-controlled node."""
    n_parts = int(label.max()) + 1 if label.size else 0
    slack = np.full(n_parts, -1, np.int64)
    for i in np.flatnonzero(controlled):
        part = label[i]
        if slack[part] < 0 or p[i] > p[slack[part]]:
            slack[part] = i
    return slack


def line_flows(eu: Idx, ev: Idx, y: Cplx, v: Cplx) -> tuple[Cplx, Cplx]:
    """Apparent power entering every line at its two ends: S_ik = V_i conj(y
    (V_i - V_k)) at ``u`` and S_ki at ``v``.  Their sum is the loss on the line."""
    current = y * (v[eu] - v[ev])
    return (np.asarray(v[eu] * np.conj(current), np.complex128),
            np.asarray(-v[ev] * np.conj(current), np.complex128))


def angle_differences(eu: Idx, ev: Idx, v: Cplx) -> Arr:
    """theta_u - theta_v across every line, between -pi and pi."""
    return np.asarray(np.angle(v[eu] * np.conj(v[ev])), np.float64)


def solve_power_flow(ybus: Any, p: Any, q: Any, voltage: Any, slack: Any, *,
                     tolerance: float = 1e-8, max_iterations: int = 50,
                     start: Any = None) -> tuple[Cplx, bool, int]:
    """Solve Eqs. 2 and 3 for the voltages by Newton's method.

    ``voltage[i]`` is the set-point of a voltage-controlled node and 0 for a
    node with given P and Q; ``slack`` lists the slack nodes (angle 0, voltage
    at the set-point).  ``ybus`` may be any admittance matrix.  Returns the
    voltages, whether every equation is met to ``tolerance``, and the number
    of iterations done.  ``start`` is the first guess (default: the flat start).
    """
    p_ = np.asarray(p, np.float64)
    q_ = np.asarray(q, np.float64)
    vset = np.asarray(voltage, np.float64)
    is_slack = np.zeros(p_.size, np.bool_)
    is_slack[np.asarray(slack, np.int64)] = True
    angle_free = np.flatnonzero(~is_slack)
    magnitude_free = np.flatnonzero(vset == 0.0)
    v = (np.where(vset > 0, vset, 1.0).astype(np.complex128) if start is None
         else np.asarray(start, np.complex128).copy())
    for done in range(max_iterations + 1):
        f = mismatch(ybus, v, p_, q_, angle_free, magnitude_free)
        if float(np.abs(f).max(initial=0.0)) <= tolerance:
            return v, True, done
        if done == max_iterations:
            break
        v = newton_step(ybus, v, p_, q_, angle_free, magnitude_free)
    return v, False, max_iterations


# ---------------------------------------------------------------- engine
class PowerFlowEngine(SteppedEngine):
    """Engine E13 for :class:`~unde.spec.PowerFlowRule` (see the module docstring)."""

    code = "E13"
    #: Newton's method converges in a handful of iterations or not at all
    default_max_steps = 50
    time_label = "Iteration"
    substrate_kinds = ("static",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, PowerFlowRule)
        if not float(params[rule.tolerance]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.tolerance} must be greater than 0")
        sizes = {np.asarray(params[name]).size for name in (rule.active, rule.reactive, rule.voltage)}
        if len(sizes) != 1:
            raise ValueError(f"{spec.id}: {rule.active}, {rule.reactive} and {rule.voltage} must each "
                             "list one value per node")
        if not np.any(np.asarray(params[rule.voltage], np.float64) > 0.0):
            raise ValueError(f"{spec.id}: at least one node must be voltage-controlled (a positive "
                             f"entry of {rule.voltage}); 0 marks a node whose voltage is not controlled")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, PowerFlowRule)
        n = graph.n_nodes
        p = np.asarray(params[rule.active], np.float64)
        q = np.asarray(params[rule.reactive], np.float64)
        vset = np.asarray(params[rule.voltage], np.float64)
        if p.shape != (n,):
            raise ValueError(f"{spec.id}: {rule.active}, {rule.reactive} and {rule.voltage} must each "
                             f"list one value per node ({n}), got {p.size}")
        eu, ev, b = edge_list(graph)
        if np.any(b <= 0) or not np.all(np.isfinite(b)):
            raise ValueError(f"{spec.id}: line susceptances (link weights) must be positive")
        _, label = connected_components(graph.to_scipy(), directed=False)
        controlled = vset > 0.0
        slack = choose_slack(label, controlled, p)
        if np.any(slack < 0):
            part = int(np.flatnonzero(slack < 0)[0])
            node = int(np.flatnonzero(label == part)[0])
            raise ValueError(f"{spec.id}: every connected part of the network needs at least one "
                             f"voltage-controlled node (a positive entry of {rule.voltage}) to be its "
                             f"slack node; the part that holds node {node} has none")
        is_slack = np.zeros(n, np.bool_)
        is_slack[slack] = True
        y = series_admittance(b, float(params[rule.resistance_ratio]))
        codes = np.where(is_slack, SLACK, np.where(controlled, CONTROLLED, GIVEN)).astype(np.int8)
        return {"eu": eu, "ev": ev, "y": y, "ybus": admittance_matrix(n, eu, ev, y),
                "p": p, "q": q, "vset": vset, "slack": slack, "codes": codes,
                "angle_free": np.flatnonzero(~is_slack), "magnitude_free": np.flatnonzero(~controlled),
                "n_parts": int(slack.size), "tolerance": float(params[rule.tolerance])}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("slack node", "voltage-controlled node", "node with given power")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("largest mismatch", "lowest voltage", "largest angle difference")

    # ---- a run -----------------------------------------------------------
    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        cd = state.compiled.data
        state.codes = cd["codes"].copy()
        state.data["v"] = np.where(cd["vset"] > 0, cd["vset"], 1.0).astype(np.complex128)
        self._measure(state)

    def _measure(self, state: SteppedState) -> None:
        cd, d = state.compiled.data, state.data
        f = mismatch(cd["ybus"], d["v"], cd["p"], cd["q"], cd["angle_free"], cd["magnitude_free"])
        d["mismatch"] = float(np.abs(f).max(initial=0.0))
        if not np.isfinite(d["mismatch"]):
            raise RuntimeError("the power flow iteration diverged: the voltages are no longer finite "
                               "(no solution was found)")

    def _row(self, state: SteppedState) -> list[float]:
        cd, d = state.compiled.data, state.data
        return [d["mismatch"], float(np.abs(d["v"]).min(initial=np.inf)),
                float(np.abs(angle_differences(cd["eu"], cd["ev"], d["v"])).max(initial=0.0))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        cd, d = state.compiled.data, state.data
        state.time = float(state.step + 1)
        if d["mismatch"] <= cd["tolerance"]:
            return "absorbed"
        try:
            d["v"] = newton_step(cd["ybus"], d["v"], cd["p"], cd["q"], cd["angle_free"], cd["magnitude_free"])
        except SystemTooLarge:
            return "size-limit"
        self._measure(state)
        return "absorbed" if d["mismatch"] <= cd["tolerance"] else None

    # ---- output ----------------------------------------------------------
    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled, state.data
        cd = c.data
        v = d["v"]
        s = injected_power(cd["ybus"], v)
        s_from, s_to = line_flows(cd["eu"], cd["ev"], cd["y"], v)
        flow = 0.5 * (np.abs(s_from) + np.abs(s_to))
        given = cd["p"][cd["angle_free"]]
        return {"n_nodes": c.graph.n_nodes, "n_lines": int(cd["eu"].size), "n_parts": cd["n_parts"],
                "converged": int(d["mismatch"] <= cd["tolerance"]),
                "largest_mismatch": d["mismatch"],
                "total_demand": float(-given[given < 0].sum()),
                "total_supply": float(s.real[s.real > 0].sum()),
                "slack_power": float(s.real[cd["slack"]].sum()),
                "total_loss": float(s.real.sum()),
                "lowest_voltage": float(np.abs(v).min(initial=np.inf)),
                "highest_voltage": float(np.abs(v).max(initial=0.0)),
                "largest_angle_difference": float(np.abs(angle_differences(cd["eu"], cd["ev"], v)).max(initial=0.0)),
                "largest_flow": float(flow.max(initial=0.0))}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        cd, v = state.compiled.data, state.data["v"]
        s = injected_power(cd["ybus"], v)
        return {"final_state": state.codes.copy(), "voltage": np.abs(v), "angle": np.angle(v),
                "active_power": s.real.copy(), "reactive_power": s.imag.copy()}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        cd, v = state.compiled.data, state.data["v"]
        s_from, s_to = line_flows(cd["eu"], cd["ev"], cd["y"], v)
        return {"line_from": cd["eu"], "line_to": cd["ev"],
                "line_flow": 0.5 * (np.abs(s_from) + np.abs(s_to)),
                "active_from": s_from.real.copy(), "active_to": s_to.real.copy(),
                "reactive_from": s_from.imag.copy(), "reactive_to": s_to.imag.copy(),
                "loss": (s_from + s_to).real}
