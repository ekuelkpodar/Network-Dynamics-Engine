"""C3 graph transport: conservative diffusion plus a separately budgeted reaction term.

On a graph with (symmetric, for undirected input) weights w_ij the Laplacian is L = D - W and
*pure diffusion* du/dt = -D_c L u conserves total mass sum_i u_i and leaves a constant state
unchanged; both hold only on a closed undirected graph, and only for the diffusion part.

A reaction term r(u) is a *source*, not transport: :func:`simulate` integrates the two and
returns a mass budget in which the transport part (exactly zero up to round-off) and the
cumulative reaction source are reported separately:

    mass(t) - mass(0) = transport_residual(t) + reaction_source(t).

This is a graph discretisation, not a continuum solver; a graph Laplacian approximates a PDE
only after a discretisation argument (mesh spacing, boundary conditions), which is out of
scope here. Graph diffusion and PM-031 agree by construction; PM-032's reaction-diffusion is
not re-implemented.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ..substrates.static import StaticGraph

Arr = NDArray[np.float64]


def laplacian(g: StaticGraph) -> sp.csr_array:
    """Combinatorial Laplacian L = D - W of an undirected graph (out-strength degrees)."""
    if g.directed:
        raise ValueError("conservative diffusion needs an undirected graph (use a symmetric weight matrix)")
    w = g.to_scipy()
    return sp.csr_array(sp.diags_array(np.asarray(w.sum(axis=1)).ravel()) - w)


def simulate(g: StaticGraph, u0: Arr, diffusivity: float, t_end: float, dt: float,
             reaction: Callable[[Arr], Arr] | None = None) -> dict[str, Arr]:
    """RK4 on du/dt = -D L u + r(u), with the mass budget split into transport and reaction."""
    u = np.asarray(u0, dtype=np.float64).copy()
    if u.shape != (g.n_nodes,):
        raise ValueError("u0 must have one value per node")
    if np.any(~np.isfinite(u)):
        raise ValueError("u0 has missing or non-finite values")
    if diffusivity < 0 or dt <= 0 or t_end <= 0:
        raise ValueError("need diffusivity >= 0, dt > 0 and t_end > 0")
    L = laplacian(g)
    n = round(t_end / dt)
    lam_max = float(np.max(np.asarray(abs(L).sum(axis=1)).ravel())) if g.n_nodes else 0.0
    if diffusivity * dt * lam_max > 2.78:
        raise ValueError("step too large for RK4 stability (D dt lambda_max > 2.78)")
    r = reaction or (lambda x: np.zeros_like(x))

    def parts(x: Arr) -> tuple[Arr, Arr]:
        return -diffusivity * (L @ x), r(x)

    mass = np.empty(n + 1)
    transport = np.zeros(n + 1)
    source = np.zeros(n + 1)
    mass[0] = u.sum()
    for k in range(n):
        d1, s1 = parts(u)
        d2, s2 = parts(u + dt / 2 * (d1 + s1))
        d3, s3 = parts(u + dt / 2 * (d2 + s2))
        d4, s4 = parts(u + dt * (d3 + s3))
        dd = dt / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
        ds = dt / 6 * (s1 + 2 * s2 + 2 * s3 + s4)
        u = u + dd + ds
        transport[k + 1] = transport[k] + dd.sum()
        source[k + 1] = source[k] + ds.sum()
        mass[k + 1] = u.sum()
    return {"t": np.arange(n + 1) * dt, "u": u, "mass": mass, "transport_residual": transport,
            "reaction_source": source, "budget_error": mass - mass[0] - transport - source}


def exact_diffusion(g: StaticGraph, u0: Arr, diffusivity: float, t: float) -> Arr:
    """u(t) = exp(-D L t) u0 by eigendecomposition (small graphs)."""
    lam, V = np.linalg.eigh(laplacian(g).toarray())
    return np.asarray(V @ (np.exp(-diffusivity * lam * t) * (V.T @ np.asarray(u0, dtype=np.float64))))
