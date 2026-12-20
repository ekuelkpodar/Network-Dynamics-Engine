"""Verification of PM-434, the hierarchical predictive-coding network of
R. P. N. Rao and D. H. Ballard, Nature Neuroscience 2 (1999) 79-87.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from unde import simulate
from unde.analytic_predcode import (
    lateral_gradient,
    oriented_correlation,
    response_fixed_point,
    response_gradient,
)
from unde.engines.e4_predcode import PredictiveCodingEngine
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-434")
DEFAULTS: dict[str, float] = {param.name: param.default for param in MODEL.params}


def _run(steps: int, seed: int, variant: str | None = None, **changes: float) -> Any:
    return simulate(MODEL, None, {**DEFAULTS, **changes}, seed=seed, max_steps=steps,
                    variant=variant)


def _pieces(seed: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(40, 8)) * 0.3
    image = rng.normal(size=40)
    prediction = rng.normal(size=8) * 0.1
    return image, basis, prediction


def test_the_fixed_point_is_where_equation_7_stops() -> None:
    """Eq. 7 comes to rest at the solution of the linear system, and
    integrating it from zero arrives there."""
    image, basis, prediction = _pieces()
    rest = response_fixed_point(image, basis, prediction, 1.0, 10.0, 1.0)
    gradient = response_gradient(image, basis, rest, prediction, 0.5, 1.0, 10.0, 1.0)
    assert np.max(np.abs(gradient)) < 1e-12
    walked = np.zeros_like(rest)
    for _ in range(20000):
        walked = walked + 0.05 * response_gradient(image, basis, walked, prediction,
                                                   0.5, 1.0, 10.0, 1.0)
    assert walked == pytest.approx(rest, abs=1e-9)


def test_the_lateral_form_is_the_same_dynamics() -> None:
    """Eq. 8 is Eq. 7 rewritten with lateral weights W = U^T U."""
    image, basis, prediction = _pieces(5)
    rng = np.random.default_rng(6)
    for _ in range(5):
        response = rng.normal(size=basis.shape[1])
        direct = response_gradient(image, basis, response, prediction, 0.5, 1.0, 10.0, 1.0)
        lateral = lateral_gradient(image, basis, response, prediction, 0.5, 1.0, 10.0, 1.0)
        assert lateral == pytest.approx(direct, abs=1e-12)
    # and the engine's lateral variant settles at the same responses
    solved = _run(60, seed=7)
    walked = _run(60, seed=7, variant="lateral-weights")
    assert walked.scalars["level_1_residual"] == pytest.approx(
        solved.scalars["level_1_residual"], rel=0.25)


def test_learning_lowers_the_optimisation_function() -> None:
    """Eq. 9 is gradient descent on E of Eq. 5, so E falls as the
    network is trained, and the level-1 residual falls with it."""
    result = _run(2000, seed=8)
    energy = np.asarray(result.series["optimisation function"], dtype=float)
    residual = np.asarray(result.series["level 1 residual"], dtype=float)
    early = slice(1, 21)
    late = slice(-200, None)
    assert np.mean(energy[late]) < 0.5 * np.mean(energy[early])
    assert np.mean(residual[late]) < np.mean(residual[early])


def test_error_neurons_are_endstopped() -> None:
    """Figs. 3c and 5b: the response of an error-detecting neuron rises
    with the length of a bar and then falls away once the bar passes the
    classical receptive field, in a good number of the 32 neurons."""
    result = _run(4000, seed=0)
    assert result.scalars["neurons_measured"] == 32
    assert result.scalars["endstopped_neurons"] >= 4
    assert result.scalars["strongest_endstopping"] > 90.0
    assert result.scalars["mean_preferred_length"] < DEFAULTS["patch"]
    curve = np.asarray(result.events["error_response"], dtype=float)
    lengths = np.asarray(result.events["bar_length"], dtype=float)
    assert curve[0] < 0.5 * curve.max()                    # little answer to the shortest bar
    assert lengths[int(curve.argmax())] <= 22.0


def test_weighting_the_prediction_sharpens_endstopping() -> None:
    """The mechanism of Fig. 5: Eq. 7 weighs the top-down residual by
    1 / sigma_td^2, so a smaller sigma_td^2 makes the prediction from
    level 2 both more accurate and more able to suppress the error."""
    strong = _run(3000, seed=0, top_noise=1.0)
    weak = _run(3000, seed=0, top_noise=100.0)
    assert strong.scalars["level_2_residual"] < 0.5 * weak.scalars["level_2_residual"]
    assert strong.scalars["endstopped_neurons"] > weak.scalars["endstopped_neurons"]
    assert strong.scalars["median_endstopping"] > weak.scalars["median_endstopping"]


def test_correlations_run_along_the_dominant_orientation() -> None:
    """Fig. 4: in images with extended oriented structure the
    correlation along the dominant orientation of a patch stays high out
    to 50 pixels, which it does not in white noise (Fig. 4c)."""
    compiled = {"image_size": 300, "lines_per_image": 4}
    rng = np.random.default_rng(21)
    image = PredictiveCodingEngine._image(compiled, rng)
    distances = np.asarray([5, 10, 20, 35, 50], dtype=np.int64)
    along, across = oriented_correlation(image, distances, 150, seed=2)
    assert np.all(along > across)
    assert along[-1] > 0.05
    noise = rng.normal(size=(300, 300))
    flat_along, flat_across = oriented_correlation(noise, distances, 150, seed=2)
    assert np.max(np.abs(flat_along[1:])) < 0.1
    assert np.max(np.abs(flat_across[1:])) < 0.1
