"""Engine E4, chains of particles: the Frenkel-Kontorova model (PM-171).

Registers the system ``frenkel-kontorova`` with the differential-equation
engine.  Equation and section numbers are those of Braun and Kivshar,
'Nonlinear dynamics of the Frenkel-Kontorova model', Physics Reports 306, 1-108
(1998).

N atoms of unit mass sit in a sinusoidal substrate potential of period
a_s = 2 pi and are joined to their nearest neighbours by harmonic springs of
constant g (the dimensionless Hamiltonian of Eq. 2.11).  With x_n = n a_s + u_n
(Eq. 2.14) the displacement u_n of atom n obeys

    d2u_n/dt2 + eta du_n/dt + sin u_n - g (u_(n+1) + u_(n-1) - 2 u_n) = 0,

which is Eq. 2.13 for eta = 0 and the Langevin equation 5.7 without its random
force (temperature 0) otherwise.  The chain is closed on itself with the
boundary condition of Eq. 2.15: u_(n+N) = u_n - 2 pi p, where p is the number
of kinks minus the number of antikinks in the chain.  That number cannot change
during a run.

The state is (u_0 ... u_(N-1), du_0/dt ... du_(N-1)/dt), integrated by the
engine's DOP853 to its tolerances.  Nothing is random: every realisation of a
run is the same.

Starts (the parameter ``start``):

* ``kinks``  |p| kinks of the sine-Gordon equation (Eq. 2.31 with x measured
  in lattice sites, so that the kink width d is sqrt(g) sites), equally spaced,
  all moving at the same velocity v (in units of the sound velocity c, which
  is sqrt(g) sites per unit of time).  This is the usual start of the
  simulations the source describes (Sec. 2.4.1).  The profile is not a
  stationary state of the discrete chain: it sheds its excess as waves.
* ``breather``  the sine-Gordon breather of Eq. 2.36 with internal frequency
  Omega at the moment of its largest excursion (at rest).  Needs p = 0.
* ``wave``  a standing wave u_n = A cos(2 pi k n / N) at rest.  Needs p = 0.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeSystem

Vec = NDArray[np.float64]

TWO_PI = 2.0 * math.pi
#: most atoms in a chain (the work of a run is proportional to it)
MAX_ATOMS = 20_000
#: largest spring constant (the solver's step shrinks as 1 / sqrt(1 + 4 g))
MAX_COUPLING = 1.0e4
STARTS = ("kinks", "breather", "wave")
#: copies of the chain to either side that are summed over when a localised
#: profile is put on the closed chain
_IMAGES = 3


def fk_force(u: Vec, g: float, kinks: int) -> Vec:
    """-sin u_n + g (u_(n+1) + u_(n-1) - 2 u_n) on the closed chain with
    u_(n+N) = u_n - 2 pi ``kinks`` (Eqs. 2.13 and 2.15)."""
    right = np.roll(u, -1)
    right[-1] -= TWO_PI * kinks
    left = np.roll(u, 1)
    left[0] += TWO_PI * kinks
    return np.asarray(-np.sin(u) + g * (right + left - 2.0 * u), np.float64)


def fk_energy(u: Vec, v: Vec, g: float, kinks: int) -> tuple[float, float, float]:
    """Total, kinetic and spring energy of the closed chain (Eq. 2.11 with
    a_0 = a_s): the total is the sum of v_n^2 / 2 + (1 - cos u_n)
    + g (u_(n+1) - u_n)^2 / 2; the last term summed is the spring energy."""
    stretch = np.roll(u, -1) - u
    stretch[-1] -= TWO_PI * kinks
    kinetic = 0.5 * float(v @ v)
    spring = 0.5 * g * float(stretch @ stretch)
    return kinetic + float(np.sum(1.0 - np.cos(u))) + spring, kinetic, spring


def fk_kink_coordinate(u: Vec, kinks: int) -> float:
    """Mean position of the kinks in lattice sites, from Eq. 2.46 (the sum of
    the displacements, with the constant chosen so that a kink centred on
    atom X, or midway between two atoms at X, gives X).  For antikinks (``kinks`` < 0) the position is
    counted the same way.  It is not reduced modulo the length of the chain:
    a kink that has gone once around is N sites further.  0.0 without kinks."""
    if kinks == 0:
        return 0.0
    total = float(u.sum()) / TWO_PI
    if kinks > 0:
        return total / kinks - 0.5
    return u.size - 0.5 - total / (-kinks)


def sg_kink_chain(n: int, g: float, kinks: int, position: float, velocity: float) -> tuple[Vec, Vec]:
    """Displacements and velocities of |``kinks``| sine-Gordon kinks (Eq. 2.31)
    on the closed chain of ``n`` atoms: the first centred at ``position``
    (sites), the others N / |kinks| apart, all with ``velocity`` in units of c.
    A kink (sigma = +1) falls from 2 pi to 0 with growing n."""
    count = abs(kinks)
    u, v = np.zeros(n), np.zeros(n)
    if count == 0:
        return u, v
    sigma = 1.0 if kinks > 0 else -1.0
    gamma = 1.0 / math.sqrt(1.0 - velocity * velocity)
    width = math.sqrt(g) / gamma
    sites = np.arange(n, dtype=np.float64)
    centres = (position % n) + np.arange(count) * (n / count)
    for image in range(-_IMAGES, _IMAGES + 1):
        z = np.clip((sites[:, None] - centres[None, :] - image * n) / width, -700.0, 700.0)
        u += (4.0 * np.arctan(np.exp(-sigma * z))).sum(axis=1)
        v += (2.0 * sigma * gamma * velocity / np.cosh(z)).sum(axis=1)
    # every kink (antikink) of the copies to the right (left) adds 2 pi everywhere
    u -= TWO_PI * count * _IMAGES
    return u, v


def sg_breather_chain(n: int, g: float, position: float, frequency: float) -> Vec:
    """Displacements of the sine-Gordon breather of Eq. 2.36 with internal
    frequency ``frequency`` at its largest excursion, centred at ``position``
    on the closed chain of ``n`` atoms."""
    root = math.sqrt(1.0 - frequency * frequency)
    sites = np.arange(n, dtype=np.float64)
    u = np.zeros(n)
    for image in range(-_IMAGES, _IMAGES + 1):
        z = np.clip((sites - (position % n) - image * n) * root / math.sqrt(g), -700.0, 700.0)
        u += 4.0 * np.arctan(root / frequency / np.cosh(z))
    return u


def _whole(spec: ModelSpec, p: dict[str, Any], name: str) -> int:
    value = float(p[name])
    if value != int(value):
        raise ValueError(f"{spec.id}: {name} must be a whole number")
    return int(value)


def _prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    n, kinks, mode = _whole(spec, p, "atoms"), _whole(spec, p, "kinks"), _whole(spec, p, "mode")
    if not 3 <= n <= MAX_ATOMS:
        raise ValueError(f"{spec.id}: atoms must be between 3 and {MAX_ATOMS}")
    g, friction = float(p["coupling"]), float(p["friction"])
    if not 0.0 < g <= MAX_COUPLING:
        raise ValueError(f"{spec.id}: coupling must be above 0 and at most {MAX_COUPLING:g}")
    if friction < 0.0:
        raise ValueError(f"{spec.id}: friction must be 0 or more")
    if abs(kinks) > n // 2:
        raise ValueError(f"{spec.id}: kinks must be between -{n // 2} and {n // 2} (at most one for "
                         "every two atoms)")
    start = str(p["start"])
    if start not in STARTS:
        raise ValueError(f"{spec.id}: start must be one of {STARTS}")
    velocity, frequency = float(p["velocity"]), float(p["breather_frequency"])
    if start == "kinks":
        if kinks == 0:
            raise ValueError(f"{spec.id}: start 'kinks' needs kinks different from 0; for a chain "
                             "without kinks use start 'breather' or 'wave'")
        if not abs(velocity) < 1.0:
            raise ValueError(f"{spec.id}: velocity must be between -1 and 1 (it is in units of the "
                             "sound velocity)")
    elif kinks != 0:
        raise ValueError(f"{spec.id}: start {start!r} needs kinks = 0")
    if start == "breather" and not 0.0 < frequency < 1.0:
        raise ValueError(f"{spec.id}: breather_frequency must be above 0 and below 1 (inside the gap "
                         "of the wave spectrum)")
    if start == "wave" and not 0 <= mode <= n // 2:
        raise ValueError(f"{spec.id}: mode must be between 0 and {n // 2} (half the number of atoms)")
    return {"n": n, "g": g, "kinks": kinks, "friction": friction, "start": start,
            "position": float(p["position"]), "velocity": velocity, "frequency": frequency,
            "amplitude": float(p["amplitude"]), "mode": mode}


def _begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """The start named by ``start``, or the 2N values given (displacements,
    then velocities; the displacements are taken as they are, with the
    boundary condition of the parameter ``kinks``)."""
    n, g = shared["n"], shared["g"]
    if init.mode == "values":
        if init.values is None or len(init.values) != 2 * n:
            raise ValueError(f"initial values must be the {n} displacements followed by the {n} velocities")
        y = np.asarray(init.values, np.float64)
    elif init.mode != "random":  # "random" is the mode of a run that says nothing about its start
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    elif shared["start"] == "kinks":
        y = np.concatenate(sg_kink_chain(n, g, shared["kinks"], shared["position"], shared["velocity"]))
    elif shared["start"] == "breather":
        y = np.concatenate([sg_breather_chain(n, g, shared["position"], shared["frequency"]), np.zeros(n)])
    else:
        wave = shared["amplitude"] * np.cos(TWO_PI * shared["mode"] * np.arange(n) / n)
        y = np.concatenate([wave, np.zeros(n)])
    ctx = dict(shared)
    ctx["x0"] = fk_kink_coordinate(y[:n], shared["kinks"])
    ctx["e0"] = fk_energy(y[:n], y[n:], g, shared["kinks"])[0]
    return ctx, y


def _rhs(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    n = c["n"]
    u, v = y[:n], y[n:]
    out = np.empty_like(y)
    out[:n] = v
    out[n:] = fk_force(u, c["g"], c["kinks"]) - c["friction"] * v
    return out


def _series(y: Vec, c: dict[str, Any]) -> list[float]:
    n, kinks = c["n"], c["kinks"]
    u, v = y[:n], y[n:]
    energy, kinetic, spring = fk_energy(u, v, c["g"], kinks)
    # rate of change of the kink coordinate, in units of c = sqrt(g) sites per unit of time
    speed = float(v.sum()) / (TWO_PI * kinks * math.sqrt(c["g"])) if kinks else 0.0
    return [energy, kinetic, spring, fk_kink_coordinate(u, kinks), speed]


def _summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    return {"energy_change": float(arr[-1, 0] - c["e0"]),
            "distance_travelled": float(arr[-1, 3] - c["x0"]),
            "largest_kinetic_energy": float(arr[:, 1].max())}


def _events(y: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    n = c["n"]
    return {"site": np.arange(n, dtype=np.float64), "displacement": y[:n].copy(), "velocity": y[n:].copy()}


SYSTEMS["frenkel-kontorova"] = OdeSystem(
    "none", _rhs,
    ("energy", "kinetic_energy", "spring_energy", "kink_position", "kink_velocity"),
    _series, _begin, _prepare, summary=_summary, events=_events)

__all__ = ["MAX_ATOMS", "MAX_COUPLING", "STARTS", "fk_energy", "fk_force", "fk_kink_coordinate",
           "sg_breather_chain", "sg_kink_chain"]
