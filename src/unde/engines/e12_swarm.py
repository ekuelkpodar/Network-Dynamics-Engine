"""An agent model of engine E12, registered in
:data:`unde.engines.e12_agent.MODELS` when this module is imported:

``swarmalators``  N oscillators that move in the plane (O'Keeffe, Hong,
Strogatz 2017, Eqs. 3-4 with A = B = 1 and identical units, v_i = omega_i = 0):

    dx_i/dt = (1/N) sum_{j != i} [ u_ij (1 + J cos(theta_j - theta_i)) - (x_j - x_i) / |x_j - x_i|^2 ],
    dtheta_i/dt = (K/N) sum_{j != i} sin(theta_j - theta_i) / |x_j - x_i|,

where u_ij is the unit vector from i to j.  With the ``linear`` attraction
kernel of the source's Fig. 3 and Methods, u_ij is replaced by x_j - x_i.

There is no network: every unit interacts with every other.  The equations are
deterministic; a realisation differs from another by its starting positions
(uniform in the square [-1, 1]^2) and phases (uniform in [-pi, pi]).  They are
integrated with Heun's method (the scheme the source names for its Figs. 6 and
8-10) with a fixed step; one step of the engine is one such step.  The work
per step grows as N^2.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e12_agent import MODELS, AgentModel, Params, _count
from .stepped import SteppedState, generator

Arr = NDArray[np.float64]


@njit(cache=True, nogil=True)
def swarmalator_rates(x: Arr, y: Arr, theta: Arr, j: float, k: float, linear: bool,
                      dx: Arr, dy: Arr, dtheta: Arr) -> None:
    """The right-hand sides of Eqs. 3 and 4 (A = B = 1, v = omega = 0), written
    into ``dx``, ``dy`` and ``dtheta``.  Each pair is visited once: what unit i
    feels from unit j is the opposite of what j feels from i."""
    n = x.size
    c = np.cos(theta)
    s = np.sin(theta)
    for i in range(n):
        dx[i] = 0.0
        dy[i] = 0.0
        dtheta[i] = 0.0
    for a in range(n):
        for b in range(a + 1, n):
            ex = x[b] - x[a]
            ey = y[b] - y[a]
            r2 = ex * ex + ey * ey
            if r2 == 0.0:
                continue  # two units at one point exert nothing on each other
            r = math.sqrt(r2)
            pull = 1.0 + j * (c[a] * c[b] + s[a] * s[b])
            f = (pull if linear else pull / r) - 1.0 / r2
            dx[a] += f * ex
            dy[a] += f * ey
            dx[b] -= f * ex
            dy[b] -= f * ey
            g = (s[b] * c[a] - c[b] * s[a]) / r
            dtheta[a] += g
            dtheta[b] -= g
    for i in range(n):
        dx[i] /= n
        dy[i] /= n
        dtheta[i] *= k / n


@njit(cache=True, nogil=True)
def _heun(x: Arr, y: Arr, theta: Arr, j: float, k: float, linear: bool, h: float, n_steps: int,
          work: Arr) -> float:
    """``n_steps`` steps of Heun's method, in place; returns the mean speed
    (rate of change of position) of the units at the start of the last step."""
    n = x.size
    dx0, dy0, dt0, dx1, dy1, dt1, tx, ty, tt = (work[0], work[1], work[2], work[3], work[4],
                                                work[5], work[6], work[7], work[8])
    speed = 0.0
    for _ in range(n_steps):
        swarmalator_rates(x, y, theta, j, k, linear, dx0, dy0, dt0)
        for i in range(n):
            tx[i] = x[i] + h * dx0[i]
            ty[i] = y[i] + h * dy0[i]
            tt[i] = theta[i] + h * dt0[i]
        swarmalator_rates(tx, ty, tt, j, k, linear, dx1, dy1, dt1)
        speed = 0.0
        for i in range(n):
            speed += math.sqrt(dx0[i] * dx0[i] + dy0[i] * dy0[i])
            x[i] += 0.5 * h * (dx0[i] + dx1[i])
            y[i] += 0.5 * h * (dy0[i] + dy1[i])
            theta[i] += 0.5 * h * (dt0[i] + dt1[i])
        speed /= n
    return speed


def swarmalator_order(x: Arr, y: Arr, theta: Arr) -> tuple[float, float]:
    """(S+, S-): S± = |mean_j exp(i (phi_j ± theta_j))| with phi_j the angle of
    unit j's position about the origin (the source's Eq. 12)."""
    phi = np.arctan2(y, x)
    return (float(abs(np.exp(1j * (phi + theta)).mean())),
            float(abs(np.exp(1j * (phi - theta)).mean())))


def _check(spec: ModelSpec, p: Params) -> None:
    if not -1.0 <= float(p["J"]) <= 1.0:
        raise ValueError(f"{spec.id}: J must lie between -1 and 1 (the attraction must stay positive)")
    if not float(p["time_step"]) > 0.0:
        raise ValueError(f"{spec.id}: time_step must be positive")


def _begin(state: SteppedState, init: InitSpec) -> None:
    rng = generator(state.seed)
    if init.mode == "values":
        if init.values is None or len(init.values) % 3 or len(init.values) < 6:
            raise ValueError("initial values: the x of every unit, then the y, then the phases "
                             "(three equal parts, at least two units)")
        x, y, theta = (np.array(part, np.float64) for part in np.split(np.asarray(init.values), 3))
    else:
        n = _count(init, "swarmalators")
        if n < 2:
            raise ValueError("at least two swarmalators are needed")
        pos = rng.uniform(-1.0, 1.0, (n, 2))
        x, y = pos[:, 0].copy(), pos[:, 1].copy()
        theta = rng.uniform(-math.pi, math.pi, n)
    state.data.update(x=x, y=y, theta=theta, theta0=theta.copy(), speed=0.0,
                      work=np.empty((9, x.size)))


def _step(state: SteppedState) -> str | None:
    d, p = state.data, state.compiled.params
    d["speed"] = _heun(d["x"], d["y"], d["theta"], float(p["J"]), float(p["K"]),
                       p["attraction"] == "linear", float(p["time_step"]), 1, d["work"])
    state.time = float(state.step + 1)
    return None


def _radius(x: Arr, y: Arr) -> float:
    return float(np.hypot(x - x.mean(), y - y.mean()).max())


def _row(state: SteppedState) -> list[float]:
    d = state.data
    plus, minus = swarmalator_order(d["x"], d["y"], d["theta"])
    coherence = float(abs(np.exp(1j * d["theta"]).mean()))
    return [max(plus, minus), coherence, _radius(d["x"], d["y"]), d["speed"]]


def _scalars(state: SteppedState) -> dict[str, Any]:
    d, p = state.data, state.compiled.params
    hist = np.asarray(state.rows, np.float64)
    late = hist[hist.shape[0] // 2:]
    plus, minus = swarmalator_order(d["x"], d["y"], d["theta"])
    return {"n_units": int(d["x"].size), "time": state.step * float(p["time_step"]),
            "S": max(plus, minus), "S_plus": plus, "S_minus": minus,
            "late_mean_S": float(late[:, 0].mean()), "phase_coherence": float(hist[-1, 1]),
            "radius": float(hist[-1, 2]), "mean_speed": float(hist[-1, 3]), "steps": state.step}


def _node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    return {"x": d["x"].copy(), "y": d["y"].copy(), "phase": np.angle(np.exp(1j * d["theta"])),
            "phase_change": d["theta"] - d["theta0"]}


MODELS["swarmalators"] = AgentModel(
    series=("S", "phase coherence", "radius", "mean speed"),
    check=_check, begin=_begin, step=_step, row=_row, scalars=_scalars, node=_node)
