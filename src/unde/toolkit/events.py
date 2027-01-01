"""C2 feedback and events: switching, resets and state feedback on generic toy plants.

:func:`hybrid` integrates dx/dt = f(t, x, mode) with SciPy's ``solve_ivp`` and terminal
events. At an event the integration stops, a *reset* maps (x, mode) to a new (x, mode), and
integration restarts from the event time. Simultaneous events are resolved deterministically:
the event with the lowest index in ``guards`` wins. ``max_events`` bounds the run; reaching it
is reported as the termination reason ``event-limit`` (Zeno behaviour, chattering).

The plants are deliberately generic (a room with a heater, a ball, a first-order plant). They
make no claim of fidelity to any aircraft, drone or vehicle in the source examples.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

Arr = NDArray[np.float64]
RHS = Callable[[float, Arr, int], Arr]
Guard = Callable[[float, Arr, int], float]
Reset = Callable[[float, Arr, int, int], tuple[Arr, int]]


@dataclass
class HybridRun:
    t: list[float] = field(default_factory=list)
    x: list[Arr] = field(default_factory=list)
    modes: list[int] = field(default_factory=list)
    events: list[tuple[float, int, int]] = field(default_factory=list)  # (time, guard index, new mode)
    termination: str = "time-limit"


def hybrid(f: RHS, guards: Sequence[tuple[Guard, int]], reset: Reset, x0: Sequence[float], mode0: int,
           t_end: float, *, max_events: int = 1000, rtol: float = 1e-10, atol: float = 1e-12,
           max_step: float = np.inf) -> HybridRun:
    """``guards`` is a list of (g, direction): an event fires when g crosses zero in that
    direction (+1 rising, -1 falling). ``reset(t, x, mode, guard_index)`` gives the new state."""
    run = HybridRun()
    t, x, mode = 0.0, np.asarray(x0, dtype=np.float64), int(mode0)
    run.t.append(t)
    run.x.append(x.copy())
    run.modes.append(mode)
    while t < t_end:
        evs = []
        for g, direction in guards:
            def ev(tt: float, xx: Arr, g: Guard = g, m: int = mode) -> float:
                return g(tt, xx, m)
            ev.terminal = True  # type: ignore[attr-defined]
            ev.direction = direction  # type: ignore[attr-defined]
            evs.append(ev)
        def rhs(tt: float, xx: Arr, m: int = mode) -> Arr:
            return f(tt, xx, m)

        sol = solve_ivp(rhs, (t, t_end), x, events=evs, rtol=rtol, atol=atol,
                        max_step=max_step, dense_output=False)
        if not sol.success:
            run.termination = f"solver-failure: {sol.message}"
            return run
        fired = [(te[0], i) for i, te in enumerate(sol.t_events) if len(te) and te[0] > t + 1e-12]
        if not fired:
            run.t.append(float(sol.t[-1]))
            run.x.append(sol.y[:, -1].copy())
            run.modes.append(mode)
            run.termination = "time-limit"
            return run
        te = min(tt for tt, _ in fired)
        idx = min(i for tt, i in fired if abs(tt - te) <= 1e-12)
        xe = sol.y_events[idx][0]
        x, mode = reset(te, xe, mode, idx)
        x = np.asarray(x, dtype=np.float64)
        t = float(te)
        run.events.append((t, idx, mode))
        run.t.append(t)
        run.x.append(x.copy())
        run.modes.append(mode)
        if len(run.events) >= max_events:
            run.termination = "event-limit"
            return run
    return run


# ----------------------------------------------------------------- thermostat
@dataclass(frozen=True)
class Thermostat:
    """dT/dt = -a (T - T_out) + h u, heater u in {0, 1}; on at T <= low, off at T >= high."""
    a: float = 0.5
    t_out: float = 10.0
    h: float = 10.0
    low: float = 19.0
    high: float = 21.0

    def __post_init__(self) -> None:
        if not self.low < self.high:
            raise ValueError("hysteresis needs low < high")
        if not self.t_out < self.low < self.high < self.t_out + self.h / self.a:
            raise ValueError("band must lie between T_out and the heated equilibrium T_out + h/a")

    def rhs(self, t: float, x: Arr, mode: int) -> Arr:
        return np.array([-self.a * (x[0] - self.t_out) + self.h * mode])

    def run(self, t0: float, t_end: float, heater_on: bool = False, **kw: Any) -> HybridRun:
        guards = [(lambda t, x, m: x[0] - self.low if m == 0 else 1.0, -1),
                  (lambda t, x, m: x[0] - self.high if m == 1 else -1.0, +1)]
        return hybrid(self.rhs, guards, lambda t, x, m, i: (x, 1 - m), [t0], int(heater_on), t_end, **kw)

    def time_to(self, start: float, target: float, heater_on: bool) -> float:
        """Closed-form time for T to go from ``start`` to ``target`` in one mode."""
        eq = self.t_out + (self.h / self.a if heater_on else 0.0)
        return math.log((start - eq) / (target - eq)) / self.a

    def period(self) -> float:
        return self.time_to(self.low, self.high, True) + self.time_to(self.high, self.low, False)


# ----------------------------------------------------------------- bouncing ball
def bouncing_ball(h0: float, restitution: float, g: float = 9.81, t_end: float = 5.0, **kw: Any) -> HybridRun:
    """Height and velocity; reset v -> -e v at the floor. Zeno: stops at ``max_events``."""
    if not 0 <= restitution < 1 or h0 <= 0:
        raise ValueError("need h0 > 0 and 0 <= e < 1")
    return hybrid(lambda t, x, m: np.array([x[1], -g]), [(lambda t, x, m: x[0], -1)],
                  lambda t, x, m, i: (np.array([0.0, -restitution * x[1]]), m), [h0, 0.0], 0, t_end, **kw)


def bounce_times(h0: float, restitution: float, g: float, n: int) -> list[float]:
    """Analytic floor-contact times: t1 = sqrt(2 h0 / g), then gaps 2 e^k v1 / g."""
    v1 = math.sqrt(2 * g * h0)
    t = v1 / g
    out = [t]
    for k in range(1, n):
        t += 2 * restitution ** k * v1 / g
        out.append(t)
    return out


# ----------------------------------------------------------------- state feedback
def pi_step_response(plant_gain: float, plant_tau: float, kp: float, ki: float, t_end: float = 30.0,
                     setpoint: float = 1.0, n: int = 3001) -> tuple[Arr, Arr]:
    """First-order plant tau y' = -y + K u with PI control u = kp e + ki int e, e = r - y."""
    def f(t: float, s: Arr) -> Arr:
        y, z = s
        e = setpoint - y
        u = kp * e + ki * z
        return np.array([(-y + plant_gain * u) / plant_tau, e])

    ts = np.linspace(0, t_end, n)
    sol = solve_ivp(f, (0, t_end), [0.0, 0.0], t_eval=ts, rtol=1e-9, atol=1e-12)
    return sol.t, sol.y[0]


def pi_is_stable(plant_gain: float, plant_tau: float, kp: float, ki: float) -> bool:
    """Closed-loop characteristic polynomial tau s^2 + (1 + K kp) s + K ki: Hurwitz iff all > 0."""
    return plant_tau > 0 and 1 + plant_gain * kp > 0 and plant_gain * ki > 0
