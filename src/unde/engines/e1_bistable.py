"""Engine E1, an activity field coupled to a conserved energy field on a square
lattice (self-organized bistability).

Executes :class:`~unde.spec.ActivityEnergyRule`: the Langevin equations of
di Santo, Burioni, Vezzani and Muñoz (2016), Eq. (2),

    d rho/dt = (a + omega E) rho - b rho^2 - c rho^3 + D lap(rho) + sigma sqrt(rho) xi,
    d E/dt   = D lap(rho),

for an activity rho(x, t) >= 0 and an energy E(x, t) on the sites of an L x L
lattice with unit spacing (lap is the lattice Laplacian over the four nearest
neighbours, xi a white noise independent on every site).

Integration follows the split-step scheme of Dornic, Chaté and Muñoz (2005),
which the source names: in each step of length dt, every site first takes a
draw from the exact solution of d rho = (alpha + beta rho) dt + sigma sqrt(rho) dW
with alpha = D (sum of the neighbours' activities) and beta = a + omega E - 4 D
held fixed, namely Gamma[2 alpha / sigma^2 + Poisson[lambda rho e^(beta dt)]] / lambda
with lambda = 2 beta / (sigma^2 (e^(beta dt) - 1)) (their Eq. 6); the result is
then carried through d rho/dt = -b rho^2 - c rho^3 for the same dt (one
Runge-Kutta step of order 4).  The energy moves by dt D lap(rho) with the
activity at the start of the step, which conserves it exactly in the bulk.
Activity can reach exactly zero, and the state with no activity is absorbing.

Two ensembles:

* ``self-organized``: open boundaries (no activity beyond the edge, so energy
  carried across the edge is lost).  Whenever all activity has died, a site
  chosen uniformly at random receives ``kick`` of both activity and energy
  and the equations are integrated until all activity has died again.  That
  is one avalanche, and one step of the engine.  Its size is the activity
  summed over sites and integrated over time, its duration the time it took.
* ``fixed-energy``: periodic boundaries, no driving; the total energy stays
  constant.  One step of the engine is one unit of time.

No input network: the lattice is part of the model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ActivityEnergyRule, ModelSpec
from .base import Compiled
from .rng import randint, seed_state
from .stepped import SteppedEngine, SteppedState
from .variates import gamma, poisson

#: largest lattice side accepted
MAX_SIDE = 1024
#: largest product of the step with the diffusion constant (the explicit energy step needs 4 D dt < 1)
MAX_STEP_DIFFUSION = 0.2


@njit(cache=True)
def sample_linear(r0, alpha, beta, s2, dt, rng):  # type: ignore[no-untyped-def]
    """A draw from the exact solution after time ``dt`` of
    d rho = (alpha + beta rho) dt + sigma sqrt(rho) dW started at ``r0``
    (``s2`` is sigma squared).  Without noise: the solution of the linear equation."""
    x = beta * dt
    growth = math.exp(x)
    # (e^x - 1) / beta, with its limit dt at beta = 0
    span = dt if abs(x) < 1e-12 else math.expm1(x) / beta
    if s2 <= 0.0:
        return r0 * growth + alpha * span
    lam = 2.0 / (s2 * span)
    shape = 2.0 * alpha / s2 + poisson(rng, lam * r0 * growth)
    return gamma(rng, shape) / lam


@njit(cache=True)
def _react(r, b, c, h):  # type: ignore[no-untyped-def]
    """One Runge-Kutta step of order 4 of d rho/dt = -b rho^2 - c rho^3."""
    k1 = -b * r * r - c * r * r * r
    x = r + 0.5 * h * k1
    k2 = -b * x * x - c * x * x * x
    x = r + 0.5 * h * k2
    k3 = -b * x * x - c * x * x * x
    x = r + h * k3
    k4 = -b * x * x - c * x * x * x
    r = r + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return r if r > 0.0 else 0.0


@njit(cache=True)
def field_step(rho, energy, new, box, a, b, c, w, diffusion, s2, dt, periodic, rng):  # type: ignore[no-untyped-def]
    """Advance both fields by ``dt``.  ``box`` = (i0, i1, j0, j1) bounds the sites
    that may be active (rows i0..i1-1, columns j0..j1-1) and is updated.
    Returns the summed activity after the step."""
    side = rho.shape[0]
    if periodic:
        i0, i1, j0, j1 = 0, side, 0, side
    else:
        i0, i1 = max(box[0] - 1, 0), min(box[1] + 1, side)
        j0, j1 = max(box[2] - 1, 0), min(box[3] + 1, side)
    total = 0.0
    n0, n1, m0, m1 = side, 0, side, 0
    for i in range(i0, i1):
        for j in range(j0, j1):
            if periodic:
                nb = (rho[(i + 1) % side, j] + rho[(i - 1) % side, j]
                      + rho[i, (j + 1) % side] + rho[i, (j - 1) % side])
            else:
                nb = 0.0
                if i > 0:
                    nb += rho[i - 1, j]
                if i < side - 1:
                    nb += rho[i + 1, j]
                if j > 0:
                    nb += rho[i, j - 1]
                if j < side - 1:
                    nb += rho[i, j + 1]
            r0 = rho[i, j]
            if r0 == 0.0 and nb == 0.0:
                new[i, j] = 0.0
                continue
            r = sample_linear(r0, diffusion * nb, a + w * energy[i, j] - 4.0 * diffusion, s2, dt, rng)
            r = _react(r, b, c, dt)
            new[i, j] = r
            energy[i, j] += dt * diffusion * (nb - 4.0 * r0)
            if r > 0.0:
                total += r
                n0, n1 = min(n0, i), max(n1, i + 1)
                m0, m1 = min(m0, j), max(m1, j + 1)
    for i in range(i0, i1):
        for j in range(j0, j1):
            rho[i, j] = new[i, j]
    if n1 == 0:
        n0, m0, m1 = 0, 0, 0
    box[0], box[1], box[2], box[3] = n0, n1, m0, m1
    return total


@njit(cache=True)
def _avalanche(rho, energy, new, box, a, b, c, w, diffusion, s2, dt, kick, rng):  # type: ignore[no-untyped-def]
    """Kick one random site and integrate until no activity is left.  Returns
    (mean energy after the kick, size, duration)."""
    side = rho.shape[0]
    i, j = randint(rng, side), randint(rng, side)
    rho[i, j] += kick
    energy[i, j] += kick
    before = energy.sum() / (side * side)
    box[0], box[1], box[2], box[3] = i, i + 1, j, j + 1
    total = kick
    size = 0.0
    steps = 0
    while total > 0.0:
        size += total * dt
        total = field_step(rho, energy, new, box, a, b, c, w, diffusion, s2, dt, False, rng)
        steps += 1
    return before, size, steps * dt


@njit(cache=True)
def _unit_of_time(rho, energy, new, box, a, b, c, w, diffusion, s2, dt, steps, rng):  # type: ignore[no-untyped-def]
    """``steps`` steps with periodic boundaries; stops early if the activity dies."""
    total = 1.0
    for _ in range(steps):
        total = field_step(rho, energy, new, box, a, b, c, w, diffusion, s2, dt, True, rng)
        if total == 0.0:
            break
    return total


class ActivityEnergyEngine(SteppedEngine):
    """Engine E1 for :class:`~unde.spec.ActivityEnergyRule`."""

    code = "E1"
    default_max_steps = 10_000_000
    time_label = "Step"
    substrate_kinds = ("none",)
    needs_max_time = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ActivityEnergyRule)
        side = float(params["side"])
        if side != int(side) or not 2 <= side <= MAX_SIDE:
            raise ValueError(f"{spec.id}: side must be a whole number between 2 and {MAX_SIDE}")
        dt, diffusion = float(params["dt"]), float(params["diffusion"])
        if not dt > 0:
            raise ValueError(f"{spec.id}: dt must be positive")
        if diffusion * dt > MAX_STEP_DIFFUSION:
            raise ValueError(f"{spec.id}: the step dt = {dt:g} is too long for the diffusion constant "
                             f"{diffusion:g}; lower dt to {MAX_STEP_DIFFUSION / diffusion:.3g} or less")
        if not float(params["c"]) > 0:
            raise ValueError(f"{spec.id}: c must be positive (it keeps the activity bounded)")
        if params[rule.ensemble] == "fixed-energy" and 1.0 / dt != round(1.0 / dt):
            raise ValueError(f"{spec.id}: in the fixed-energy ensemble one step is one unit of time, so "
                             "1 / dt must be a whole number")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ActivityEnergyRule)
        p = {k: float(params[k]) for k in ("a", "b", "c", "omega", "diffusion", "noise", "dt", "kick",
                                           "initial_energy", "initial_density")}
        return {**p, "side": int(params["side"]), "driven": params[rule.ensemble] == "self-organized"}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        if compiled.data["driven"]:
            return ("mean_energy", "size", "duration")
        return ("mean_density", "mean_energy")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        side = c["side"]
        density = 0.0 if c["driven"] else c["initial_density"]
        state.data.update(
            rng=seed_state(np.uint64(state.seed)), rho=np.full((side, side), density),
            energy=np.full((side, side), c["initial_energy"]), new=np.zeros((side, side)),
            box=np.array([0, side, 0, side], np.int64), sizes=[], durations=[], energies=[],
            last=(c["initial_energy"], 0.0, 0.0), densities=[density])

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        if c["driven"]:
            return [float(d["energy"].mean()), d["last"][1], d["last"][2]]
        return [float(d["rho"].mean()), float(d["energy"].mean())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        args = (d["rho"], d["energy"], d["new"], d["box"], c["a"], c["b"], c["c"], c["omega"],
                c["diffusion"], c["noise"] ** 2, c["dt"])
        state.time = float(state.step + 1)
        if c["driven"]:
            d["last"] = _avalanche(*args, c["kick"], d["rng"])
            d["energies"].append(d["last"][0])
            d["sizes"].append(d["last"][1])
            d["durations"].append(d["last"][2])
            return None
        total = _unit_of_time(*args, round(1.0 / c["dt"]), d["rng"])
        d["densities"].append(float(d["rho"].mean()))
        return "absorbed" if total == 0.0 else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        out: dict[str, Any] = {"side": c["side"], "mean_energy": float(d["energy"].mean())}
        if not c["driven"]:
            late = np.asarray(d["densities"][len(d["densities"]) // 2:], np.float64)
            out.update(mean_density=float(d["rho"].mean()), late_mean_density=float(late.mean()),
                       energy_drift=float(d["energy"].mean()) - c["initial_energy"])
            return out
        sizes = np.asarray(d["sizes"], np.float64)
        energies = np.asarray(d["energies"], np.float64)
        n = sizes.size
        late = energies[n // 2:]
        out.update(
            n_avalanches=int(n),
            mean_size=float(sizes.mean()) if n else math.nan,
            largest_size=float(sizes.max()) if n else math.nan,
            largest_duration=float(max(d["durations"])) if n else math.nan,
            late_mean_energy=float(late.mean()) if n else math.nan,
            late_min_energy=float(late.min()) if n else math.nan,
            late_max_energy=float(late.max()) if n else math.nan)
        return out

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        # the two fields, row by row
        fields = {"site_density": d["rho"].ravel().copy(), "site_energy": d["energy"].ravel().copy()}
        if not c["driven"]:
            return fields
        # energy: the mean energy per site when the avalanche starts, the kick included
        return {"size": np.asarray(d["sizes"], np.float64),
                "duration": np.asarray(d["durations"], np.float64),
                "energy": np.asarray(d["energies"], np.float64), **fields}
