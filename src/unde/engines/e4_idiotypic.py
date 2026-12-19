"""Engine E4, the developing idiotypic immune network of R. J. De Boer
and A. S. Perelson (J. theor. Biol. 149 (1991) 381-424).

Executes :class:`~unde.spec.IdiotypicNetworkRule` with no network: the
clones and their connections are made by the engine itself.  Each clone
carries a B cell population, a free antibody concentration and a
gearing-up variable, and obeys Eqs. 1 to 5: the field on a clone is the
sum of the complementary antibodies weighted by affinity, the
activation f of that field is the log bell-shaped function that peaks
between the onset of proliferation and the onset of suppression, cells
proliferate at ``proliferation`` times that activation and die at
``cell_decay``, antibody is secreted at ``secretion`` times the cells
times the gearing up and is removed both at ``antibody_decay`` and at
``complex_decay`` times the field, and the gearing up follows the
activation at rate ``gearing``.

In the default form the engine grows a network: the bone marrow sends
``marrow_clones`` new clones a day, each a random bit string of
``string_length`` bits, and two clones interact when their aligned
strings are complementary over a run of at least ``threshold``
positions -- a low affinity at exactly that many, a high one beyond.
The network starts with maternal antibody alone, as many clones as the
reciprocal of the matching probability, at the most stimulating
concentration.  A clone leaves the network when it holds less than
``least_cells`` of a cell and less than ``least_antibody`` of antibody.

With ``two_clones`` set the engine instead runs the pair of
complementary clones of Figs. 3 and 5: a constant marrow supply of
``marrow`` cells a day to each, a maximum affinity between them, no
self-interaction, and the network started from the virgin state with
one of the two antibodies at the most stimulating concentration.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_idiotypic import activation, best_field, longest_run, match_probability
from ..run.config import InitSpec, StopSpec
from ..spec import IdiotypicNetworkRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("string_length", "threshold", "marrow_clones", "marrow", "proliferation",
         "cell_decay", "antibody_decay", "complex_decay", "secretion", "gearing", "onset",
         "suppression", "least_cells", "least_antibody", "step", "largest_network")


class IdiotypicNetworkEngine(SteppedEngine):
    """Engine E4 for the developing idiotypic network (see the module docstring)."""

    code = "E4"
    default_max_steps = 300
    substrate_kinds = ("none",)
    time_label = "Day"

    def _values(self, params: dict[str, Any], rule: IdiotypicNetworkRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, IdiotypicNetworkRule)
        v = self._values(params, rule)
        for name in ("string_length", "threshold", "largest_network"):
            if v[name] < 1 or v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number, at least one")
        if v["threshold"] > v["string_length"]:
            raise ValueError(f"{spec.id}: a run cannot be longer than the string")
        for name in ("proliferation", "cell_decay", "antibody_decay", "secretion", "gearing",
                     "onset", "suppression", "step"):
            if v[name] <= 0:
                raise ValueError(f"{spec.id}: {name} must be positive")
        if v["onset"] >= v["suppression"]:
            raise ValueError(f"{spec.id}: the onset of proliferation lies well below the onset "
                             "of suppression")
        if v["complex_decay"] < 0 or v["marrow"] < 0 or v["marrow_clones"] < 0:
            raise ValueError(f"{spec.id}: rates cannot be negative")
        if v["proliferation"] <= v["cell_decay"]:
            raise ValueError(f"{spec.id}: cells could never expand, since the source takes the "
                             "maximum net growth to be p - d_B")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, IdiotypicNetworkRule)
        v = self._values(params, rule)
        length, threshold = int(v["string_length"]), int(v["threshold"])
        return {**v, "string_length": length, "threshold": threshold,
                "largest_network": int(v["largest_network"]),
                "match": match_probability(length, threshold),
                "two_clones": rule.two_clones,
                "best": best_field(v["onset"], v["suppression"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("clones", "total antibody", "mean connectivity", "largest antibody population")

    # --- the shape space ----------------------------------------------
    def _affinities(self, c: dict[str, Any], strings: NDArray[np.int_],
                    fresh: NDArray[np.int_]) -> NDArray[np.float64]:
        """The affinity of one new string with every string in hand."""
        out = np.zeros(len(strings), dtype=np.float64)
        for index, other in enumerate(strings):
            run = longest_run(other, fresh)
            if run > c["threshold"]:
                out[index] = 1.0
            elif run == c["threshold"]:
                out[index] = 0.1
        return out

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        if c["two_clones"]:
            affinity = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
            cells = np.full(2, c["marrow"] / c["cell_decay"], dtype=np.float64)
            antibody = np.array([c["best"], 0.0], dtype=np.float64)
            gearing = np.zeros(2, dtype=np.float64)
            strings = np.zeros((2, c["string_length"]), dtype=np.int64)
        else:
            maternal = max(round(1.0 / c["match"]), 1)
            strings = np.zeros((0, c["string_length"]), dtype=np.int64)
            affinity = np.zeros((0, 0), dtype=np.float64)
            cells = np.zeros(0, dtype=np.float64)
            antibody = np.zeros(0, dtype=np.float64)
            gearing = np.zeros(0, dtype=np.float64)
            # maternal antibody: clones that do not match one another,
            # carrying antibody only
            for _ in range(maternal * 20):
                if len(strings) >= maternal:
                    break
                fresh = rng.integers(0, 2, size=c["string_length"])
                if len(strings) and np.any(self._affinities(c, strings, fresh) > 0):
                    continue
                strings = np.vstack([strings, fresh])
                grown = np.zeros((len(strings), len(strings)), dtype=np.float64)
                grown[:-1, :-1] = affinity
                affinity = grown
                cells = np.append(cells, 0.0)
                antibody = np.append(antibody, c["best"] * (1.0 + 0.1 * rng.normal()))
                gearing = np.append(gearing, 0.0)
        state.data.update(rng=rng, strings=strings, affinity=affinity, cells=cells,
                          antibody=np.maximum(antibody, 0.0), gearing=gearing, clock=0.0,
                          made=len(strings), left=0)

    # --- the equations --------------------------------------------------
    def _slopes(self, c: dict[str, Any], data: dict[str, Any]) -> tuple[
            NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        cells, antibody, gearing = data["cells"], data["antibody"], data["gearing"]
        field = data["affinity"] @ antibody if len(antibody) else antibody
        active = activation(field, c["onset"], c["suppression"])
        marrow = c["marrow"] if c["two_clones"] else 0.0
        return (marrow + cells * (c["proliferation"] * active - c["cell_decay"]),
                c["secretion"] * cells * gearing
                - antibody * (c["complex_decay"] * field + c["antibody_decay"]),
                c["gearing"] * (active - gearing))

    def _advance(self, c: dict[str, Any], data: dict[str, Any], span: float) -> None:
        """Integrate Eqs. 3 to 5 over ``span`` days in stable pieces."""
        taken = 0.0
        while taken < span - 1e-12:
            cell_slope, antibody_slope, gearing_slope = self._slopes(c, data)
            if not len(data["cells"]):
                return
            pace = max(float(np.max(np.abs(antibody_slope) / np.maximum(data["antibody"], 1.0))),
                       float(np.max(np.abs(cell_slope) / np.maximum(data["cells"], 1.0))),
                       float(np.max(np.abs(gearing_slope))) / 0.5,
                       1e-12)
            piece = min(span - taken, 0.05 / pace, 0.05)
            data["cells"] = np.maximum(data["cells"] + piece * cell_slope, 0.0)
            data["antibody"] = np.maximum(data["antibody"] + piece * antibody_slope, 0.0)
            data["gearing"] = np.clip(data["gearing"] + piece * gearing_slope, 0.0, 1.0)
            taken += piece

    def _add_clones(self, c: dict[str, Any], data: dict[str, Any], span: float) -> None:
        rng = data["rng"]
        count = rng.poisson(c["marrow_clones"] * span)
        for _ in range(int(count)):
            if len(data["cells"]) >= c["largest_network"]:
                break
            fresh = rng.integers(0, 2, size=c["string_length"])
            row = self._affinities(c, data["strings"], fresh)
            size = len(data["cells"]) + 1
            grown = np.zeros((size, size), dtype=np.float64)
            grown[:-1, :-1] = data["affinity"]
            grown[-1, :-1] = row
            grown[:-1, -1] = row
            data["affinity"] = grown
            data["strings"] = np.vstack([data["strings"], fresh])
            data["cells"] = np.append(data["cells"], 1.0)
            data["antibody"] = np.append(data["antibody"], 0.0)
            data["gearing"] = np.append(data["gearing"], 0.0)
            data["made"] += 1

    def _drop_clones(self, c: dict[str, Any], data: dict[str, Any]) -> None:
        keep = ~((data["cells"] < c["least_cells"]) & (data["antibody"] < c["least_antibody"]))
        if bool(np.all(keep)):
            return
        data["left"] += int(np.count_nonzero(~keep))
        data["cells"] = data["cells"][keep]
        data["antibody"] = data["antibody"][keep]
        data["gearing"] = data["gearing"][keep]
        data["strings"] = data["strings"][keep]
        data["affinity"] = data["affinity"][np.ix_(keep, keep)]

    def _connectivity(self, data: dict[str, Any]) -> float:
        if not len(data["cells"]):
            return float("nan")
        return float(np.mean((data["affinity"] > 0).sum(axis=1)))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        antibody = d["antibody"]
        return [float(len(d["cells"])), float(antibody.sum()), self._connectivity(d),
                float(antibody.max()) if len(antibody) else 0.0]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        span = c["step"]
        if not c["two_clones"]:
            self._add_clones(c, d, span)
        self._advance(c, d, span)
        if not c["two_clones"]:
            self._drop_clones(c, d)
        d["clock"] += span
        state.time = d["clock"]
        if not len(d["cells"]):
            return "every clone has left the network"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        antibody = d["antibody"]
        size = len(d["cells"])
        return {"matching_probability": float(c["match"]),
                "clones": int(size),
                "clones_made": int(d["made"]),
                "clones_lost": int(d["left"]),
                "mean_connectivity": self._connectivity(d),
                "connected_clones": int(np.count_nonzero((d["affinity"] > 0).sum(axis=1)))
                if size else 0,
                "total_antibody": float(antibody.sum()),
                "mean_antibody": float(antibody.mean()) if size else float("nan"),
                "largest_antibody": float(antibody.max()) if size else 0.0,
                "mean_cells": float(d["cells"].mean()) if size else float("nan")}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"antibody": np.asarray(d["antibody"], dtype=np.float64),
                "cells": np.asarray(d["cells"], dtype=np.float64),
                "gearing_up": np.asarray(d["gearing"], dtype=np.float64),
                "connections": np.asarray((d["affinity"] > 0).sum(axis=1), dtype=np.float64)
                if len(d["cells"]) else np.zeros(0)}
