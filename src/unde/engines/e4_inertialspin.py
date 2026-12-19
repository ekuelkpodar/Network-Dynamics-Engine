"""Engine E4, the inertial spin model of collective motion (A. Cavagna et
al., "Flocking and turning: a new model for self-organized collective
motion", J. Stat. Phys. 158 (2015) 601-627).

Executes :class:`~unde.spec.InertialSpinRule` with no network: the
interaction network is built inside the engine, from the positions, by the
topological rule of Section V (each particle aligns with its first n_c
neighbours).  The time-discretised equations 54-56 are stepped exactly as
the source writes them, except that Eq. 55 prints ``v_i(t)`` where the
spin's own previous value belongs, which is plainly a misprint.

The flock starts polarised along x with every spin zero, and after a
settling time one particle is turned to a new direction along a ramp, as
Section V does, so that the turning wave can be followed through the
group.  The rank of each particle is the order in which its velocity
first falls below the source's threshold of 0.9 against the original
flight direction, and the distance the front has travelled by then is
(rank / density) ** (1/3), as in Fig. 4a.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import InertialSpinRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("count", "neighbours", "alignment", "inertia", "friction", "temperature", "speed", "density",
         "turn", "ramp", "spin0", "dt")
THRESHOLD = 0.9  # Section V: the cosine a particle must fall below to count as turning


class InertialSpinEngine(SteppedEngine):
    """Engine E4 for the inertial spin model (see the module docstring)."""

    code = "E4"
    default_max_steps = 600
    substrate_kinds = ("none",)
    time_label = "Time"

    def _values(self, params: dict[str, Any], rule: InertialSpinRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, InertialSpinRule)
        v = self._values(params, rule)
        if v["count"] < 8:
            raise ValueError(f"{spec.id}: at least eight particles are needed for a flock")
        if not 1 <= v["neighbours"] < v["count"]:
            raise ValueError(f"{spec.id}: each particle must interact with at least one and at most "
                             "all of the others")
        if v["alignment"] <= 0 or v["inertia"] <= 0 or v["speed"] <= 0 or v["density"] <= 0:
            raise ValueError(f"{spec.id}: alignment, inertia, speed and density must be positive")
        if v["friction"] < 0 or v["temperature"] < 0:
            raise ValueError(f"{spec.id}: friction and temperature must not be negative")
        if v["spin0"] < 0:
            raise ValueError(f"{spec.id}: the starting spin must not be negative")
        if v["dt"] <= 0 or v["ramp"] <= 0:
            raise ValueError(f"{spec.id}: the step and the turning ramp must be positive")
        period = 2 * math.pi / math.sqrt(v["alignment"] * v["neighbours"] / v["inertia"])
        if v["dt"] > period / 10:
            raise ValueError(f"{spec.id}: the step must cover the alignment oscillation of period "
                             f"{period:.3g} with at least ten points")
        if not rule.vicsek and v["friction"] and v["dt"] > 0.2 * v["inertia"] / v["friction"]:
            raise ValueError(f"{spec.id}: the step must be no longer than a fifth of the spin decay "
                             f"time chi / eta = {v['inertia'] / v['friction']:.3g}, since Eq. 55 "
                             "damps the spin with an explicit step")
        if rule.vicsek:
            if not v["friction"]:
                raise ValueError(f"{spec.id}: the overdamped limit of Eq. 40 needs a positive friction")
            turn_rate = v["alignment"] * v["neighbours"] / v["friction"]
            if v["dt"] > 0.1 / turn_rate:
                raise ValueError(f"{spec.id}: in the overdamped limit the step must be short against "
                                 f"the alignment time eta / (J n_c) = {1 / turn_rate:.3g}")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, InertialSpinRule)
        v = self._values(params, rule)
        n = round(v["count"])
        return {**v, "n": n, "nc": round(v["neighbours"]),
                "size": (n / v["density"]) ** (1 / 3), "vicsek": rule.vicsek}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("polarisation", "mean cosine with the start", "turning share", "flock diameter",
                "mean spin size")

    def _neighbours(self, pos: NDArray[Any], nc: int) -> NDArray[Any]:
        gap = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
        np.fill_diagonal(gap, np.inf)
        return np.asarray(np.argpartition(gap, nc - 1, axis=1)[:, :nc])

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        n, v0 = c["n"], c["speed"]
        pos = rng.random((n, 3)) * c["size"]
        vel = np.tile(np.array([v0, 0.0, 0.0]), (n, 1))
        vel = vel + rng.normal(0.0, 0.02 * v0, (n, 3))
        vel *= v0 / np.linalg.norm(vel, axis=1, keepdims=True)
        start = vel.mean(0)
        start /= np.linalg.norm(start)
        near = self._neighbours(pos, c["nc"])
        spacing = float(np.linalg.norm(pos[near] - pos[:, None, :], axis=2).mean())
        spin = np.tile(np.array([0.0, 0.0, c["spin0"]]), (n, 1))  # perpendicular to the flight
        state.data.update(pos=pos, vel=vel, spin=spin, start=start,
                          leader=int(rng.integers(n)), spacing=spacing, rng=rng,
                          first=np.full(n, -1, dtype=np.int64), diameter0=self._diameter(pos),
                          speed_error=0.0, spin_alignment=0.0)
        state.data["leader_vel"] = vel[state.data["leader"]].copy()

    def _diameter(self, pos: NDArray[Any]) -> float:
        return float(np.linalg.norm(pos.max(0) - pos.min(0)))

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        vel = d["vel"]
        cosines = vel @ d["start"] / c["speed"]
        return [float(np.linalg.norm(vel.mean(0)) / c["speed"]), float(cosines.mean()),
                float((d["first"] >= 0).mean()), self._diameter(d["pos"]),
                float(np.linalg.norm(d["spin"], axis=1).mean())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        dt, v0 = c["dt"], c["speed"]
        pos, vel, spin = d["pos"], d["vel"], d["spin"]
        near = self._neighbours(pos, c["nc"])
        force = c["alignment"] / v0**2 * vel[near].sum(1)  # F_i of Eq. 25
        if c["vicsek"]:  # Eq. 40, the overdamped limit
            turning = np.cross(np.cross(vel, force), vel) / c["friction"]
            vel = vel + turning * dt + v0 * self._noise(state) / c["friction"] * dt
            vel *= v0 / np.linalg.norm(vel, axis=1, keepdims=True)
        else:  # Eqs. 54-55
            spin = (spin + np.cross(vel, force) * dt - c["friction"] / c["inertia"] * spin * dt
                    + np.cross(vel, self._noise(state)) / v0 * dt)
            moved = vel + np.cross(d["spin"], vel) / c["inertia"] * dt
            vel = moved * (v0 / np.linalg.norm(moved, axis=1, keepdims=True))
            spin -= (spin * vel).sum(1, keepdims=True) * vel / v0**2  # keep v . s = 0
        time = (state.step + 1) * dt
        if time >= 2 * c["ramp"]:  # the initiator's ramp of Section V
            part = min(1.0, (time - 2 * c["ramp"]) / c["ramp"]) * c["turn"]
            cos, sin = math.cos(part), math.sin(part)
            spun = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
            vel[d["leader"]] = spun @ d["leader_vel"]
        d["pos"] = pos + vel * dt  # Eq. 56
        d["vel"], d["spin"] = vel, spin
        # the forced initiator does not follow the equations, so it is left out of these two
        others = np.ones(c["n"], dtype=bool)
        others[d["leader"]] = False
        sizes = np.linalg.norm(vel[others], axis=1)
        d["speed_error"] = max(d["speed_error"], float(np.abs(sizes - v0).max()) / v0)
        spins = np.linalg.norm(spin[others], axis=1)
        cosines = np.abs((spin[others] * vel[others]).sum(1)) / (v0 * np.maximum(spins, 1e-12))
        d["spin_alignment"] = max(d["spin_alignment"], float(cosines.max()))
        fresh = (d["first"] < 0) & (vel @ d["start"] / v0 < THRESHOLD)
        d["first"][fresh] = state.step
        state.time = time
        return None

    def _noise(self, state: SteppedState) -> NDArray[Any]:
        c = state.compiled.data
        if not c["temperature"] or not c["friction"]:
            return np.zeros((c["n"], 3))
        # Eq. 57: the d components of xi together have variance 2 d eta T / dt
        width = math.sqrt(2 * c["friction"] * c["temperature"] / c["dt"])
        return np.asarray(state.data["rng"].normal(0.0, width, (c["n"], 3)))

    def _front_speed(self, state: SteppedState) -> float:
        """Slope of the propagation curve of Fig. 4a, x = (rank / density)^(1/3)."""
        c, d = state.compiled.data, state.data
        turned = d["first"][d["first"] >= 0]
        if len(turned) < 0.2 * c["n"]:
            return float("nan")
        times = np.sort(turned) * c["dt"]
        rank = np.arange(1, len(times) + 1)
        reach = (rank / c["density"]) ** (1 / 3)
        middle = (rank > 0.1 * c["n"]) & (rank < 0.8 * c["n"])
        if middle.sum() < 5:
            return float("nan")
        slope, offset = np.polyfit(times[middle], reach[middle], 1)
        left = reach[middle] - (slope * times[middle] + offset)
        spread = reach[middle] - reach[middle].mean()
        d["front_fit"] = float(1 - (left**2).sum() / (spread**2).sum()) if spread.any() else float("nan")
        return float(slope)

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        vel, rows = d["vel"], np.asarray(state.rows, dtype=np.float64)
        settled = rows[: max(1, round(2 * c["ramp"] / c["dt"]))]
        predicted = math.sqrt(c["alignment"] * c["nc"] / c["inertia"]) * d["spacing"]
        speed = self._front_speed(state)
        return {"polarisation": float(np.linalg.norm(vel.mean(0)) / c["speed"]),
                "polarisation_before_the_turn": float(settled[:, 0].mean()),
                "turning_share": float((d["first"] >= 0).mean()),
                "front_speed": speed,
                "front_is_linear": d.get("front_fit", float("nan")),
                "predicted_front_speed": predicted,
                "spacing": d["spacing"],
                "spread_ratio": self._diameter(d["pos"]) / d["diameter0"],
                "damping_ratio": c["friction"] ** 2 / c["inertia"],
                "overdamped_threshold": c["alignment"] * c["nc"] * (d["spacing"] / c["size"]) ** 2,
                "largest_speed_error": d["speed_error"],
                "largest_spin_alignment": d["spin_alignment"],
                "spin_decay_time": 2 * c["inertia"] / c["friction"] if c["friction"] else math.inf}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"turning_rank": np.asarray(d["first"], dtype=np.float64),
                "cosine_with_the_start": np.asarray(d["vel"] @ d["start"] / state.compiled.data["speed"])}
