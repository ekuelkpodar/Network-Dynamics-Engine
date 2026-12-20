"""Engine E4, the hierarchical predictive-coding network of R. P. N. Rao
and D. H. Ballard (Nature Neuroscience 2 (1999) 79-87).

Executes :class:`~unde.spec.PredictiveCodingRule` with no network.
``modules`` level-1 modules each see a ``patch`` by ``patch`` window of
the image, the windows offset by ``offset`` pixels, and each holds
``level1_units`` responses r with a basis U; one level-2 module holds
``level2_units`` responses r_h with a basis U_h and predicts the
responses of all the level-1 modules at once (Eq. 3), so its receptive
field spans every window.  One step of the clock is one training input:
the responses are brought to the stationary point of Eq. 7, and then
both bases take one step of the learning rule of Eq. 9, whose rate is
divided by ``learning_decay`` after every ``inputs_per_decay`` inputs.

The error-detecting neurons of a level-1 module carry the top-down
residual r - r_td, and the length-tuning curves of Fig. 3c are measured
at the end of a run by showing the trained network a dark bar of
growing length centred on the middle module.  With ``no_feedback`` set
the prediction from level 2 is removed when those curves are measured,
which is the removal of feedback of Fig. 5a; training always has the
feedback, since the source removes it from a network already trained.  With
``lateral`` set the responses are integrated in time from Eq. 8 instead
of being solved for, Eq. 8 being Eq. 7 written with the lateral weights
W = U^T U.

The source trains on five photographs it reproduces only as figures, so
this engine draws its own images: ``lines_per_image`` straight edges of
random orientation and position on an ``image_size`` canvas, filtered
with a difference-of-Gaussians operator as the source filters its
photographs.  Those images carry the long-range correlation along a
dominant orientation that the source measures in natural images, which
is what the endstopping result rests on, but they are a choice, as are
the width of the Gaussian window on the input arbor and the step size
of the learning rule, none of which the source gives.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

from ..analytic_predcode import (
    basis_gradient,
    endstopping,
    lateral_gradient,
    learning_rate,
    optimisation_function,
    response_fixed_point,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, PredictiveCodingRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("level1_units", "level2_units", "patch", "modules", "offset", "noise", "top_noise",
         "prior1", "prior2", "weight_decay", "learning_rate", "learning_decay",
         "inputs_per_decay", "learning_step", "rate", "window_width", "image_size",
         "lines_per_image", "images")

#: The bar lengths of the length-tuning curves of Figs. 3c and 5a.
LENGTHS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 18, 22, 26)


def _difference_of_gaussians(image: NDArray[np.float64]) -> NDArray[np.float64]:
    """The centre-surround operator the source applies to its images."""
    return np.asarray(gaussian_filter(image, 1.0) - gaussian_filter(image, 2.0),
                      dtype=np.float64)


class PredictiveCodingEngine(SteppedEngine):
    """Engine E4 for predictive coding (see the module docstring)."""

    code = "E4"
    default_max_steps = 4000
    substrate_kinds = ("none",)
    time_label = "Training input"

    def _values(self, params: dict[str, Any], rule: PredictiveCodingRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, PredictiveCodingRule)
        v = self._values(params, rule)
        for name in ("level1_units", "level2_units", "patch", "modules", "offset",
                     "inputs_per_decay", "image_size", "lines_per_image", "images"):
            if v[name] < 1 or v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number, at least one")
        for name in ("noise", "top_noise", "learning_rate", "learning_step", "rate",
                     "window_width"):
            if v[name] <= 0:
                raise ValueError(f"{spec.id}: {name} must be positive")
        if v["prior1"] < 0 or v["prior2"] < 0 or v["weight_decay"] < 0:
            raise ValueError(f"{spec.id}: the prior and weight-decay constants of Eq. 5 are "
                             "positive constants, so they cannot be negative")
        if v["learning_decay"] < 1:
            raise ValueError(f"{spec.id}: the learning rate is divided by this factor, so it is "
                             "at least one")
        span = v["patch"] + (v["modules"] - 1) * v["offset"]
        if span > v["image_size"] - 1:
            raise ValueError(f"{spec.id}: the modules span {span:.0f} pixels, which does not fit "
                             "inside the image")
        if v["offset"] > v["patch"]:
            raise ValueError(f"{spec.id}: windows offset by more than their width leave gaps, "
                             "while the source overlaps them")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, PredictiveCodingRule)
        v = self._values(params, rule)
        whole = {k: int(v[k]) for k in ("level1_units", "level2_units", "patch", "modules",
                                        "offset", "inputs_per_decay", "image_size",
                                        "lines_per_image", "images")}
        return {**v, **whole, "feedback": not rule.no_feedback, "lateral": rule.lateral}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("optimisation function", "level 1 residual", "level 2 residual", "learning rate")

    # --- images -------------------------------------------------------
    @staticmethod
    def _image(c: dict[str, Any], rng: Any) -> NDArray[np.float64]:
        """One training image: straight edges of random orientation."""
        size = c["image_size"]
        rows, cols = np.mgrid[0:size, 0:size]
        image = np.zeros((size, size), dtype=np.float64)
        for _ in range(c["lines_per_image"]):
            angle = float(rng.uniform(0.0, np.pi))
            x0, y0 = rng.uniform(0.0, size, size=2)
            distance = np.abs(-np.sin(angle) * (cols - x0) + np.cos(angle) * (rows - y0))
            image += float(rng.choice([-1.0, 1.0])) * np.exp(-distance ** 2)
        filtered = _difference_of_gaussians(image)
        return np.asarray(filtered / (np.std(filtered) + 1e-12), dtype=np.float64)

    @staticmethod
    def _bar(c: dict[str, Any], length: int) -> NDArray[np.float64]:
        """A dark bar of the given length, centred on the image."""
        size = c["image_size"]
        rows, cols = np.mgrid[0:size, 0:size]
        middle = size // 2
        start = middle - length // 2
        inside = (cols >= start) & (cols < start + length)
        image = -np.exp(-(rows - middle) ** 2.0) * inside
        return _difference_of_gaussians(np.asarray(image, dtype=np.float64))

    @staticmethod
    def _window(c: dict[str, Any]) -> NDArray[np.float64]:
        """The Gaussian weighting profile of the input dendritic arbor."""
        patch = c["patch"]
        grid = np.arange(patch) - (patch - 1) / 2.0
        y, x = np.meshgrid(grid, grid, indexing="ij")
        return np.asarray(np.exp(-(x ** 2 + y ** 2) / (2.0 * c["window_width"] ** 2)).ravel(),
                          dtype=np.float64)

    def _patches(self, c: dict[str, Any], window: NDArray[np.float64],
                 image: NDArray[np.float64], row: int, col: int) -> list[NDArray[np.float64]]:
        patch, offset = c["patch"], c["offset"]
        return [np.asarray(image[row:row + patch,
                                 col + index * offset:col + index * offset + patch].ravel()
                           * window, dtype=np.float64)
                for index in range(c["modules"])]

    # --- inference ----------------------------------------------------
    def _infer(self, c: dict[str, Any], data: dict[str, Any],
               inputs: list[NDArray[np.float64]],
               feedback: bool) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
        """Bring the responses of both levels to the stationary point of
        Eq. 7, or integrate Eq. 8 towards it when ``lateral`` is set."""
        bases, top = data["bases"], data["top"]
        responses = [np.zeros(c["level1_units"]) for _ in range(c["modules"])]
        high = np.zeros(c["level2_units"])
        units = c["level1_units"]
        for _ in range(60):
            prediction = top @ high if feedback else np.zeros(c["modules"] * units)
            moved = 0.0
            for index in range(c["modules"]):
                piece = prediction[index * units:(index + 1) * units]
                if c["lateral"]:
                    before = responses[index]
                    after = before + c["learning_step"] * lateral_gradient(
                        inputs[index], bases[index], before, piece, c["rate"], c["noise"],
                        c["top_noise"], c["prior1"])
                else:
                    after = response_fixed_point(inputs[index], bases[index], piece, c["noise"],
                                                 c["top_noise"], c["prior1"], feedback)
                    before = responses[index]
                moved = max(moved, float(np.max(np.abs(after - before))))
                responses[index] = after
            joined = np.concatenate(responses)
            if feedback:
                after_high = response_fixed_point(joined, top, np.zeros(c["level2_units"]),
                                                 c["top_noise"], 1.0, c["prior2"], False)
                moved = max(moved, float(np.max(np.abs(after_high - high))))
                high = after_high
            if moved < 1e-10 and not c["lateral"]:
                break
        return responses, high

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        bases = [rng.normal(size=(c["patch"] ** 2, c["level1_units"])) * 0.1
                 for _ in range(c["modules"])]
        top = rng.normal(size=(c["modules"] * c["level1_units"], c["level2_units"])) * 0.1
        images = [self._image(c, rng) for _ in range(c["images"])]
        state.data.update(rng=rng, bases=bases, top=top, images=images,
                          window=self._window(c), steps=0,
                          energy=float("nan"), residual1=float("nan"),
                          residual2=float("nan"), rate=c["learning_rate"])

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [d["energy"], d["residual1"], d["residual2"], d["rate"]]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        rng, window = d["rng"], d["window"]
        image = d["images"][int(rng.integers(len(d["images"])))]
        reach = c["patch"] + (c["modules"] - 1) * c["offset"]
        row = int(rng.integers(0, c["image_size"] - c["patch"]))
        col = int(rng.integers(0, c["image_size"] - reach))
        inputs = self._patches(c, window, image, row, col)
        # the source removes the feedback from the trained network, so
        # training itself always has it
        responses, high = self._infer(c, d, inputs, True)
        joined = np.concatenate(responses)
        prediction = d["top"] @ high
        rate = learning_rate(c["learning_rate"], d["steps"], c["inputs_per_decay"],
                             c["learning_decay"])
        for index in range(c["modules"]):
            d["bases"][index] = d["bases"][index] + c["learning_step"] * basis_gradient(
                inputs[index], d["bases"][index], responses[index], rate, c["noise"],
                c["weight_decay"])
        d["top"] = d["top"] + c["learning_step"] * basis_gradient(
            joined, d["top"], high, rate, c["top_noise"], c["weight_decay"])
        middle = c["modules"] // 2
        units = c["level1_units"]
        d["energy"] = optimisation_function(
            inputs[middle], d["bases"][middle], responses[middle],
            prediction[middle * units:(middle + 1) * units], c["noise"], c["top_noise"],
            c["prior1"], c["weight_decay"])
        d["residual1"] = float(np.linalg.norm(inputs[middle]
                                              - d["bases"][middle] @ responses[middle])
                               / (np.linalg.norm(inputs[middle]) + 1e-12))
        d["residual2"] = float(np.linalg.norm(joined - prediction)
                               / (np.linalg.norm(joined) + 1e-12))
        d["rate"] = rate
        d["steps"] += 1
        state.time = float(d["steps"])
        return None

    # --- the length-tuning probe --------------------------------------
    def _tuning(self, state: SteppedState) -> NDArray[np.float64]:
        """The response of every error-detecting neuron of the middle
        module to a bar of each length of :data:`LENGTHS`."""
        c, d = state.compiled.data, state.data
        middle = c["modules"] // 2
        units = c["level1_units"]
        half = c["patch"] // 2
        centre = c["image_size"] // 2
        curve = np.empty((len(LENGTHS), units), dtype=np.float64)
        for index, length in enumerate(LENGTHS):
            image = self._bar(c, length)
            inputs = self._patches(c, d["window"], image, centre - half,
                                   centre - half - middle * c["offset"])
            responses, high = self._infer(c, d, inputs, c["feedback"])
            prediction = (d["top"] @ high if c["feedback"]
                          else np.zeros(c["modules"] * units))
            curve[index] = np.abs(responses[middle]
                                  - prediction[middle * units:(middle + 1) * units])
        return curve

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        curve = self._tuning(state)
        degrees = endstopping(curve, np.asarray(LENGTHS))
        peaks = np.asarray([LENGTHS[index] for index in curve.argmax(axis=0)])
        return {"endstopped_neurons": int(np.count_nonzero(degrees > 50.0)),
                "neurons_measured": int(curve.shape[1]),
                "median_endstopping": float(np.median(degrees)),
                "strongest_endstopping": float(degrees.max()),
                "mean_preferred_length": float(np.mean(peaks)),
                "level_1_residual": d["residual1"],
                "level_2_residual": d["residual2"],
                "optimisation_function": d["energy"],
                "final_learning_rate": d["rate"],
                "basis_size": float(np.mean(np.abs(d["bases"][c["modules"] // 2]))) }

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """The length-tuning curve of Fig. 3c, averaged over neurons."""
        curve = self._tuning(state)
        return {"bar_length": np.asarray(LENGTHS, dtype=np.float64),
                "error_response": np.asarray(curve.mean(axis=1), dtype=np.float64)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        middle = state.compiled.data["modules"] // 2
        basis = state.data["bases"][middle]
        return {"receptive_field_size": np.linalg.norm(basis, axis=0)}
