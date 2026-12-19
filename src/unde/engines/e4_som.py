"""Engine E4, the self-organizing map of T. Kohonen (Biological
Cybernetics 43 (1982) 59-69).

Executes :class:`~unde.spec.SelfOrganizingMapRule` with no network.  A
``rows`` by ``cols`` array of units each hold a weight vector; a unit
answers an input with the dot product of Eq. 1, the largest answer wins
(Eq. 2), and the winner and its neighbours rotate their weights towards
the input by Eq. 3,

    m_i(t + 1) = (m_i(t) + alpha x(t)) / || m_i(t) + alpha x(t) ||,

with the gain falling as 1/t (Simulation 1): alpha(t) = alpha_0 / (1 +
t / decay), since the source gives neither a starting gain nor the
constant of that fall.  The ring of units beyond
the nearest neighbours is moved as well when ``outer_gain`` is above
zero, which is the longer interaction range of Simulation 3; with
``winner_only`` set no neighbour is moved at all.

The default inputs are unit vectors drawn from a patch of the sphere in
three dimensions, as in Simulations 1 and 2; the source shows that patch
as a picture rather than a formula, so the patch used here, even in
azimuth and elevation, is a choice of this engine.  With ``frequency``
set the inputs are instead those of Simulation 4: a bank of
``resonators`` second-order filters of quality ``quality``, tuned at
random between ``resonator_low`` and ``resonator_high``, is driven by a
sinusoid drawn between ``train_low`` and ``train_high``, and each unit
sees ``inputs_per_unit`` of the filter outputs, chosen at random.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_som import order_measure, resonator_response
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SelfOrganizingMapRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("rows", "cols", "gain", "gain_decay", "outer_gain", "dimension", "resonators", "quality",
         "resonator_low", "resonator_high", "train_low", "train_high", "inputs_per_unit")


class SelfOrganizingMapEngine(SteppedEngine):
    """Engine E4 for the self-organizing map (see the module docstring)."""

    code = "E4"
    default_max_steps = 3000
    substrate_kinds = ("none",)
    time_label = "Training step"

    def _values(self, params: dict[str, Any], rule: SelfOrganizingMapRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SelfOrganizingMapRule)
        v = self._values(params, rule)
        for name in ("rows", "cols", "dimension", "resonators", "inputs_per_unit"):
            if v[name] < 1 or v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number, at least one")
        if v["rows"] * v["cols"] < 2:
            raise ValueError(f"{spec.id}: an array of one unit has nothing to order")
        if v["gain"] <= 0 or v["gain_decay"] <= 0:
            raise ValueError(f"{spec.id}: the gain and the steps it falls over must be positive")
        if not 0 <= v["outer_gain"] <= 1:
            raise ValueError(f"{spec.id}: the outer ring is moved by a fraction of the gain, so "
                             "that fraction lies in [0, 1]")
        if rule.frequency:
            if v["inputs_per_unit"] > v["resonators"]:
                raise ValueError(f"{spec.id}: a unit cannot take more inputs than there are "
                                 "resonators to take them from")
            if not 0 < v["resonator_low"] <= v["resonator_high"]:
                raise ValueError(f"{spec.id}: the resonators are tuned inside a positive range")
            if not 0 < v["train_low"] <= v["train_high"]:
                raise ValueError(f"{spec.id}: the training frequencies lie inside a positive range")
            if v["quality"] <= 0:
                raise ValueError(f"{spec.id}: the quality factor of the filters must be positive")
        elif v["dimension"] < 2:
            raise ValueError(f"{spec.id}: the spherical inputs need at least two dimensions")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SelfOrganizingMapRule)
        v = self._values(params, rule)
        rows, cols = int(v["rows"]), int(v["cols"])
        return {**v, "rows": rows, "cols": cols, "units": rows * cols,
                "dimension": int(v["dimension"]), "resonators": int(v["resonators"]),
                "taps": int(v["inputs_per_unit"]), "frequency": rule.frequency,
                "constant_gain": rule.constant_gain, "winner_only": rule.winner_only}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("winning unit", "order of the map", "neighbour similarity", "gain")

    # --- inputs -------------------------------------------------------
    def _signal(self, state: SteppedState) -> tuple[NDArray[np.float64], float]:
        """The next input vector, and the feature it stands for."""
        c, d = state.compiled.data, state.data
        rng = d["rng"]
        if c["frequency"]:
            freq = float(rng.uniform(c["train_low"], c["train_high"]))
            return self._frequency_signal(c, d, freq), freq
        # a patch of the sphere, even in azimuth and elevation
        azimuth = float(rng.uniform(-0.6, 0.6))
        elevation = float(rng.uniform(-0.6, 0.6))
        return self._sphere_signal(c, azimuth, elevation), azimuth

    @staticmethod
    def _sphere_signal(c: dict[str, Any], azimuth: float, elevation: float) -> NDArray[np.float64]:
        vector = np.zeros(c["dimension"], dtype=np.float64)
        vector[0] = np.cos(elevation) * np.cos(azimuth)
        vector[1] = np.cos(elevation) * np.sin(azimuth)
        if c["dimension"] > 2:
            vector[2] = np.sin(elevation)
        return np.asarray(vector / np.linalg.norm(vector), dtype=np.float64)

    @staticmethod
    def _frequency_signal(c: dict[str, Any], d: dict[str, Any],
                          frequency: float) -> NDArray[np.float64]:
        answers = resonator_response(frequency, d["resonant"], c["quality"])
        signal = answers[d["taps"]]                      # the taps each unit listens to
        norms = np.linalg.norm(signal, axis=1, keepdims=True)
        return np.asarray(signal / np.where(norms > 0, norms, 1.0), dtype=np.float64)

    # --- the array ----------------------------------------------------
    def _neighbours(self, c: dict[str, Any], winner: int) -> tuple[list[int], list[int]]:
        rows, cols = c["rows"], c["cols"]
        wr, wc = divmod(winner, cols)
        near, outer = [], []
        if c["winner_only"]:
            return [winner], []
        reach = 2 if c["outer_gain"] > 0 else 1
        for dr in range(-reach, reach + 1):
            for dc in range(-reach, reach + 1):
                r, col = wr + dr, wc + dc
                if not (0 <= r < rows and 0 <= col < cols):
                    continue
                index = r * cols + col
                if max(abs(dr), abs(dc)) <= 1:
                    near.append(index)
                else:
                    outer.append(index)
        return near, outer

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        units = c["units"]
        if c["frequency"]:
            resonant = rng.uniform(c["resonator_low"], c["resonator_high"], size=c["resonators"])
            taps = np.asarray([rng.choice(c["resonators"], size=c["taps"], replace=False)
                               for _ in range(units)])
            width = c["taps"]
        else:
            resonant, taps, width = np.zeros(0), None, c["dimension"]
        weights = rng.normal(size=(units, width))
        weights /= np.linalg.norm(weights, axis=1, keepdims=True)
        test = (np.linspace(c["train_low"], c["train_high"], 41) if c["frequency"]
                else np.linspace(-0.6, 0.6, 41))
        state.data.update(rng=rng, weights=weights, resonant=resonant, taps=taps,
                          steps=0, winner=0, gain=c["gain"], seen=[[] for _ in range(units)],
                          test_features=test)

    def _preferences(self, state: SteppedState) -> NDArray[np.float64]:
        """The feature each unit answers most strongly, as Table 1 is read.

        The array is swept with test inputs across the training range
        and each unit is given the input it answers most strongly to.
        """
        c, d = state.compiled.data, state.data
        weights = d["weights"]
        grid = d["test_features"]
        best = np.full(c["units"], -np.inf)
        prefs = np.full(c["units"], np.nan)
        for feature in grid:
            signal = (self._frequency_signal(c, d, float(feature)) if c["frequency"]
                      else self._sphere_signal(c, float(feature), 0.0))
            answers = (np.einsum("ij,ij->i", weights, signal) if signal.ndim == 2
                       else weights @ signal)
            better = answers > best
            best = np.where(better, answers, best)
            prefs = np.where(better, feature, prefs)
        return np.asarray(prefs, dtype=np.float64)

    def _order(self, state: SteppedState) -> float:
        prefs = self._preferences(state)
        known = prefs[~np.isnan(prefs)]
        if len(known) < 3:
            return float("nan")
        return abs(order_measure(known))

    def _similarity(self, state: SteppedState) -> float:
        """Mean dot product between the weights of neighbouring units."""
        c, d = state.compiled.data, state.data
        rows, cols, w = c["rows"], c["cols"], d["weights"]
        pairs = []
        for r in range(rows):
            for col in range(cols):
                here = r * cols + col
                if col + 1 < cols:
                    pairs.append(float(w[here] @ w[here + 1]))
                if r + 1 < rows:
                    pairs.append(float(w[here] @ w[here + cols]))
        return float(np.mean(pairs)) if pairs else float("nan")

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["winner"]), self._order(state), self._similarity(state), d["gain"]]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        signal, feature = self._signal(state)
        weights = d["weights"]
        answers = (np.einsum("ij,ij->i", weights, signal) if signal.ndim == 2
                   else weights @ signal)
        winner = int(np.argmax(answers))
        gain = (c["gain"] if c["constant_gain"]
                else c["gain"] / (1.0 + d["steps"] / c["gain_decay"]))
        near, outer = self._neighbours(c, winner)
        for group, share in ((near, 1.0), (outer, c["outer_gain"])):
            if not group or share == 0:
                continue
            rows = np.asarray(group)
            x = signal[rows] if signal.ndim == 2 else signal
            moved = weights[rows] + gain * share * x
            norms = np.linalg.norm(moved, axis=1, keepdims=True)
            weights[rows] = moved / np.where(norms > 0, norms, 1.0)
        d["seen"][winner].append(feature)
        d.update(weights=weights, winner=winner, gain=gain)
        d["steps"] += 1
        state.time = float(d["steps"])
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        prefs = self._preferences(state)
        known = prefs[~np.isnan(prefs)]
        order = abs(order_measure(known)) if len(known) > 2 else float("nan")
        turns = 0
        if len(known) > 2:
            signs = np.sign(np.diff(known))
            signs = signs[signs != 0]
            turns = int(np.count_nonzero(np.diff(signs) != 0))
        wins = np.asarray([len(got) for got in state.data["seen"]])
        return {"order_of_the_map": order,
                "turns_in_the_map": turns,
                "units_that_answered": int(np.count_nonzero(wins)),
                "silent_units": int(np.count_nonzero(wins == 0)),
                "neighbour_similarity": self._similarity(state),
                "lowest_preference": float(np.nanmin(prefs)) if len(known) else float("nan"),
                "highest_preference": float(np.nanmax(prefs)) if len(known) else float("nan"),
                "final_gain": state.data["gain"]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"preference": self._preferences(state),
                "weight_norm": np.linalg.norm(state.data["weights"], axis=1)}
