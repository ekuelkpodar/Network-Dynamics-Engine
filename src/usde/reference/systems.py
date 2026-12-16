"""USDE reference systems: dynamical systems with known equations, for testing discovery.

These are **USDE reference systems**, not UNDE models: they are not in the UNDE
registry and carry no verification status there. Each is written as expression trees
(:mod:`usde.expressions`) and simulated with :mod:`usde.simulation`. Systems that UNDE
already implements are simulated by UNDE itself (see :mod:`usde.reference.unde_systems`).

The properties the tests check are derived in the docstrings below; no external
source was consulted for them in this work (they are standard results that follow
by differentiation).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from ..expressions import Expr, parse
from ..simulation.ode import NetworkTerms, Trajectory, integrate, network_rhs, ode_rhs

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ReferenceSystem:
    """A system with known equations. ``rhs`` (ode) or ``node``/``coupling`` (network-ode) as text,
    parsed once into expression trees; integer literals in the text are structure, every
    parameter is a named variable."""

    id: str
    name: str
    kind: Literal["ode", "network-ode"]
    states: tuple[str, ...]
    params: dict[str, float]
    y0: dict[str, float]
    t_end: float
    rhs: dict[str, str] = field(default_factory=dict)
    node: dict[str, str] = field(default_factory=dict)
    coupling: dict[str, str] = field(default_factory=dict)
    chaotic: bool = False
    notes: str = ""

    def trees(self) -> dict[str, Expr]:
        """The right-hand sides as expression trees (ode systems)."""
        names = set(self.states) | set(self.params) | {"t"}
        return {s: parse(self.rhs[s], variables=names) for s in self.states}

    def network_terms(self) -> dict[str, NetworkTerms]:
        names = set(self.states) | set(self.params) | {"t"}
        pair = ({f"{s}_i" for s in self.states} | {f"{s}_j" for s in self.states} | set(self.params)
                | {f"{p}_i" for p in self.params} | {f"{p}_j" for p in self.params} | {"t"})
        return {s: NetworkTerms(parse(self.node[s], variables=names) if self.node.get(s) else None,
                                parse(self.coupling[s], variables=pair) if self.coupling.get(s) else None)
                for s in self.states}


_SYSTEMS: list[ReferenceSystem] = [
    ReferenceSystem(
        "logistic", "Logistic growth", "ode", ("x",), {"r": 1.0, "K": 10.0}, {"x": 0.5}, 12.0,
        rhs={"x": "r*x*(1 - x/K)"},
        notes="Closed form x(t) = K / (1 + (K/x0 - 1) exp(-r t)). UNDE's Bass model (PM-024) with p = 0 "
              "is not used: UNDE starts Bass at F(0) = 0, which with p = 0 stays at 0."),
    ReferenceSystem(
        "lotka-volterra", "Lotka–Volterra predator–prey", "ode", ("x", "y"),
        {"alpha": 1.0, "beta": 0.5, "delta": 0.2, "gamma": 0.6}, {"x": 4.0, "y": 2.0}, 30.0,
        rhs={"x": "alpha*x - beta*x*y", "y": "delta*x*y - gamma*y"},
        notes="V = delta x - gamma ln x + beta y - alpha ln y is constant: dV/dt = (delta - gamma/x) x'"
              " + (beta - alpha/y) y' = (delta x - gamma)(alpha - beta y) + (beta y - alpha)(delta x - gamma) = 0."),
    ReferenceSystem(
        "lorenz-63", "Lorenz 1963", "ode", ("x", "y", "z"), {"sigma": 10.0, "rho": 28.0, "b": 8.0 / 3.0},
        {"x": 1.0, "y": 1.0, "z": 1.0}, 20.0,
        rhs={"x": "sigma*(y - x)", "y": "x*(rho - z) - y", "z": "x*y - b*z"}, chaotic=True,
        notes="Fixed points (0,0,0) and (±sqrt(b(rho-1)), ±sqrt(b(rho-1)), rho-1); the divergence of the "
              "vector field is -(sigma + 1 + b) everywhere."),
    ReferenceSystem(
        "van-der-pol", "Van der Pol oscillator", "ode", ("x", "v"), {"mu": 0.1}, {"x": 0.5, "v": 0.0}, 200.0,
        rhs={"x": "v", "v": "mu*(1 - x**2)*v - x"},
        notes="For small mu the limit cycle is close to x = 2 cos t (averaging: amplitude A obeys "
              "dA/dt = (mu A / 2)(1 - A^2/4))."),
    ReferenceSystem(
        "harmonic", "Undamped harmonic oscillator", "ode", ("x", "v"), {"omega": 2.0}, {"x": 1.0, "v": 0.0}, 20.0,
        rhs={"x": "v", "v": "-omega**2*x"},
        notes="x = cos(omega t) from x0 = 1, v0 = 0; E = v^2/2 + omega^2 x^2/2 is constant."),
    ReferenceSystem(
        "damped-harmonic", "Damped harmonic oscillator", "ode", ("x", "v"), {"omega": 2.0, "zeta": 0.1},
        {"x": 1.0, "v": 0.0}, 20.0,
        rhs={"x": "v", "v": "-omega**2*x - 2*zeta*omega*v"},
        notes="dE/dt = -2 zeta omega v^2 <= 0: the energy never increases."),
    ReferenceSystem(
        "km-sir", "Kermack–McKendrick SIR", "ode", ("S", "I", "R"), {"beta": 0.5, "gamma": 0.2},
        {"S": 0.99, "I": 0.01, "R": 0.0}, 120.0,
        rhs={"S": "-beta*S*I", "I": "beta*S*I - gamma*I", "R": "gamma*I"},
        notes="S + I + R is constant (= 1). With R0 = beta/gamma, d ln S / dR = -R0, so "
              "ln(S0/S_inf) = R0 (S0 + I0 - S_inf) when R starts at 0; with S0 = 1 this is "
              "s_inf = exp(-R0 (1 - s_inf)). If R0 S0 < 1, I decreases from the start."),
    ReferenceSystem(
        "km-seir", "Kermack–McKendrick SEIR", "ode", ("S", "E", "I", "R"), {"beta": 0.5, "sigma": 0.25, "gamma": 0.2},
        {"S": 0.99, "E": 0.0, "I": 0.01, "R": 0.0}, 200.0,
        rhs={"S": "-beta*S*I", "E": "beta*S*I - sigma*E", "I": "sigma*E - gamma*I", "R": "gamma*I"},
        notes="S + E + I + R is constant; ln(S0/S_inf) = R0 (S0 + E0 + I0 - S_inf) with R0 = beta/gamma."),
    ReferenceSystem(
        "graph-diffusion", "Diffusion on a graph", "network-ode", ("x",), {"D": 1.0}, {}, 10.0,
        coupling={"x": "D*(x_j - x_i)"},
        notes="dx/dt = -D L x with L the graph Laplacian. The sum of x is constant (each edge moves as much "
              "into one node as out of the other); on a connected graph x tends to the average of x0."),
]

SYSTEMS: dict[str, ReferenceSystem] = {s.id: s for s in _SYSTEMS}


def get(system_id: str) -> ReferenceSystem:
    try:
        return SYSTEMS[system_id]
    except KeyError:
        raise KeyError(f"unknown reference system {system_id!r}; known: {sorted(SYSTEMS)}") from None


def simulate(system_id: str, t: FloatArray | None = None, *, params: Mapping[str, Any] | None = None,
             y0: Mapping[str, Any] | None = None, graph: Any = None, n_points: int = 1001,
             rtol: float = 1e-10, atol: float = 1e-12) -> Trajectory:
    """Simulate a USDE reference system at the times ``t`` (default: ``n_points`` up to ``t_end``).

    A network-ode needs a UNDE ``StaticGraph`` and initial values per node (``y0[state]``
    an array); without ``y0`` the start is drawn from ``N(0, 1)`` with seed 0.
    """
    sysm = get(system_id)
    p = {**sysm.params, **(params or {})}
    times = np.linspace(0.0, sysm.t_end, n_points) if t is None else np.asarray(t, np.float64)
    prov = {"reference_system": sysm.id, "params": {k: (v if np.ndim(v) == 0 else "per-node") for k, v in p.items()},
            "label": "USDE reference system"}
    if sysm.kind == "ode":
        start = {**sysm.y0, **(y0 or {})}
        f = ode_rhs(sysm.trees(), sysm.states, p)
        return integrate(f, np.array([float(start[s]) for s in sysm.states]), times, sysm.states,
                         rtol=rtol, atol=atol, provenance=prov)
    if graph is None:
        raise ValueError(f"{system_id} is a network system: give a graph")
    n = int(graph.n_nodes)
    if y0 is None:
        rng = np.random.default_rng(0)
        y0 = {s: rng.normal(0.0, 1.0, n) for s in sysm.states}
    vec = np.concatenate([np.broadcast_to(np.asarray(y0[s], np.float64), (n,)) for s in sysm.states])
    f = network_rhs(sysm.network_terms(), sysm.states, p, graph)
    return integrate(f, vec, times, sysm.states, n_nodes=n, rtol=rtol, atol=atol,
                     provenance={**prov, "n_nodes": n, "n_edges": int(graph.n_edges)})


def logistic_closed_form(t: FloatArray, r: float, K: float, x0: float) -> FloatArray:
    return np.asarray(K / (1.0 + (K / x0 - 1.0) * np.exp(-r * np.asarray(t))))


def final_size(r0: float, s0: float = 1.0, i0: float = 0.0, tol: float = 1e-14) -> float:
    """The root S_inf in (0, S0) of ln(S0/S_inf) = R0 (S0 + I0 - S_inf), by bisection."""
    from scipy.optimize import brentq

    def g(s: float) -> float:
        return float(np.log(s0 / s) - r0 * (s0 + i0 - s))

    hi = s0 if i0 > 0 else s0 * (1.0 - 1e-9)
    if g(hi) >= 0:  # no epidemic: R0 S0 <= 1 and nobody infectious
        return s0
    return float(brentq(g, 1e-300, hi, xtol=tol))
