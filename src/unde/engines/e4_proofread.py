"""Engine E4, the kinetic-proofreading scheme of J. J. Hopfield
(Proc. Nat. Acad. Sci. USA 71 (1974) 4135-4139).

Executes :class:`~unde.spec.KineticProofreadingRule` with no network.
The correct substrate C and the wrong one D are held at equal
concentrations, as the definition of the error fraction requires, and
each binds a recognition site to make the Michaelis complex Xc at rate
``on_rate``, falls off it at ``off_rate`` for C and ``off_rate / f0``
for D, is carried on to the driven intermediate Xc* at ``forward`` and
back at ``back`` (reaction 2 of Eq. 8, the step coupled to hydrolysis),
falls off Xc* at ``star_off`` for C and ``star_off / f0`` for D
(reaction 3, the rejection path) and is turned into product at
``product_rate`` (reaction 4).  With ``stages`` above one the driven
intermediate is followed by that many further intermediates, each of
which can break up by the same rejection path, which is the stacking of
driven stages the source describes.

Each step of the clock advances the kinetics by ``step`` of time, taken
implicitly because the rates span orders of magnitude; the
run reports the amounts of each intermediate, the products made of
either substrate, the error fraction, and how many driven steps were
spent per product, which is the hydrolysis per incorporation the source
proposes measuring.

With ``undriven`` set the back rate of the driven step is fixed by the
equilibrium constraint of Eq. 6 rather than being free, which is the
scheme of Eq. 4 before it is coupled to an energy source.  With
``no_rejection`` set the rejection path of reaction 3 is removed, which
is the pathway 1-2-4 the source says gives no advantage.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_proofread import equilibrium_ratio
from ..run.config import InitSpec, StopSpec
from ..spec import KineticProofreadingRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("f0", "on_rate", "off_rate", "star_on", "star_off", "forward", "back", "product_rate",
         "substrate", "enzyme", "stages", "step")


class KineticProofreadingEngine(SteppedEngine):
    """Engine E4 for kinetic proofreading (see the module docstring)."""

    code = "E4"
    default_max_steps = 20000
    substrate_kinds = ("none",)
    time_label = "Time"

    def _values(self, params: dict[str, Any], rule: KineticProofreadingRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, KineticProofreadingRule)
        v = self._values(params, rule)
        if not 0 < v["f0"] < 1:
            raise ValueError(f"{spec.id}: f0 = k_C / k_D is the discrimination one reading "
                             "affords, so it lies strictly between 0 and 1")
        for name in ("on_rate", "off_rate", "star_off", "forward", "product_rate", "substrate",
                     "enzyme", "step"):
            if v[name] <= 0:
                raise ValueError(f"{spec.id}: {name} must be positive")
        if v["back"] < 0 or v["star_on"] < 0:
            raise ValueError(f"{spec.id}: rate constants cannot be negative")
        if v["stages"] < 1 or v["stages"] != int(v["stages"]):
            raise ValueError(f"{spec.id}: there is at least one driven stage, a whole number of "
                             "them")
        if rule.undriven and v["star_on"] <= 0:
            raise ValueError(f"{spec.id}: the equilibrium constraint of Eq. 6 is empty when the "
                             "intermediate cannot be reached from free substrate, so star_on "
                             "must be positive in the undriven scheme")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, KineticProofreadingRule)
        v = self._values(params, rule)
        star_off = 0.0 if rule.no_rejection else v["star_off"]
        back = v["back"]
        if rule.undriven:
            back = v["forward"] / equilibrium_ratio(v["off_rate"], v["star_off"], v["star_on"],
                                                    v["on_rate"])
        return {**v, "stages": int(v["stages"]), "star_off": star_off, "back": back,
                "undriven": rule.undriven, "no_rejection": rule.no_rejection,
                "off": (v["off_rate"], v["off_rate"] / v["f0"]),
                "star": (star_off, star_off / v["f0"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("correct product", "wrong product", "error fraction", "driven steps per product")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        # amounts[substrate, stage]: stage 0 is the Michaelis complex Xc
        state.data.update(amounts=np.zeros((2, c["stages"] + 1), dtype=np.float64),
                          product=np.zeros(2, dtype=np.float64),
                          driven=np.zeros(2, dtype=np.float64), clock=0.0)

    def _system(self, c: dict[str, Any], which: int) -> tuple[NDArray[np.float64],
                                                               NDArray[np.float64]]:
        """The linear system dx/dt = A x + b for one substrate, x being
        the Michaelis complex and the driven intermediates in order."""
        size = c["stages"] + 1
        matrix = np.zeros((size, size), dtype=np.float64)
        source = np.zeros(size, dtype=np.float64)
        off, star_off = c["off"][which], c["star"][which]
        source[0] = c["on_rate"] * c["substrate"] * c["enzyme"]
        source[1] = c["star_on"] * c["substrate"] * c["enzyme"]
        matrix[0, 0] -= off
        for stage in range(c["stages"]):
            matrix[stage, stage] -= c["forward"]
            matrix[stage + 1, stage] += c["forward"]
            matrix[stage + 1, stage + 1] -= c["back"]
            matrix[stage, stage + 1] += c["back"]
            matrix[stage + 1, stage + 1] -= star_off
        matrix[c["stages"], c["stages"]] -= c["product_rate"]
        return matrix, source

    def _rates(self, c: dict[str, Any], amounts: NDArray[np.float64]) -> tuple[
            NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """The change in each amount, the product made and the driven
        steps taken, per unit time."""
        change = np.zeros_like(amounts)
        product = np.zeros(2, dtype=np.float64)
        driven = np.zeros(2, dtype=np.float64)
        for which in (0, 1):
            matrix, source = self._system(c, which)
            row = amounts[which]
            change[which] = matrix @ row + source
            product[which] = c["product_rate"] * row[c["stages"]]
            driven[which] = sum(c["forward"] * row[stage] - c["back"] * row[stage + 1]
                                for stage in range(c["stages"]))
        return change, product, driven

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        correct, wrong = float(d["product"][0]), float(d["product"][1])
        error = wrong / correct if correct > 0 else float("nan")
        per = (float(d["driven"].sum()) / (correct + wrong)) if correct + wrong > 0 else float("nan")
        return [correct, wrong, error, per]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        step = c["step"]
        amounts = d["amounts"]
        # the rates span several orders of magnitude, so the step is
        # taken implicitly, which is stable whatever the step size
        for which in (0, 1):
            matrix, source = self._system(c, which)
            size = matrix.shape[0]
            amounts[which] = np.linalg.solve(
                np.eye(size) - step * matrix, amounts[which] + step * source)
        d["amounts"] = np.maximum(amounts, 0.0)
        _, product, driven = self._rates(c, d["amounts"])
        d["product"] = d["product"] + step * product
        d["driven"] = d["driven"] + step * driven
        d["clock"] += step
        state.time = d["clock"]
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        change, product, driven = self._rates(c, d["amounts"])
        flow = float(product[0])
        error = float(product[1] / flow) if flow > 0 else float("nan")
        return {"error_fraction": error,
                "error_fraction_in_units_of_f0": error / c["f0"] if np.isfinite(error) else error,
                "correct_product": float(d["product"][0]),
                "wrong_product": float(d["product"][1]),
                "correct_rate": flow,
                "wrong_rate": float(product[1]),
                "driven_steps_per_correct_product": (float(driven[0]) / flow if flow > 0
                                                     else float("nan")),
                "driven_steps_per_wrong_product": (float(driven[1]) / float(product[1])
                                                   if product[1] > 0 else float("nan")),
                "settled": float(np.max(np.abs(change))),
                "back_rate_used": float(c["back"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"correct_intermediates": np.asarray(state.data["amounts"][0], dtype=np.float64),
                "wrong_intermediates": np.asarray(state.data["amounts"][1], dtype=np.float64)}
