"""Closed forms for the hierarchical predictive-coding network of
R. P. N. Rao and D. H. Ballard, "Predictive coding in the visual cortex:
a functional interpretation of some extra-classical receptive-field
effects", Nature Neuroscience 2 (1999) 79-87.

Equation numbers are those of the paper's Methods.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def optimisation_function(image: NDArray[np.float64], basis: NDArray[np.float64],
                          response: NDArray[np.float64], prediction: NDArray[np.float64],
                          noise: float, top_noise: float, prior: float,
                          decay: float) -> float:
    """Eq. 5 for one module: E = E1 + g(r) + h(U) with the Gaussian
    priors g(r) = prior * sum r_i^2 and h(U) = decay * sum U_ij^2."""
    bottom = image - basis @ response
    top = response - prediction
    return float(bottom @ bottom / noise + top @ top / top_noise
                 + prior * float(response @ response)
                 + decay * float(np.sum(basis * basis)))


def response_gradient(image: NDArray[np.float64], basis: NDArray[np.float64],
                      response: NDArray[np.float64], prediction: NDArray[np.float64],
                      rate: float, noise: float, top_noise: float,
                      prior: float) -> NDArray[np.float64]:
    """Eq. 7 in the linear case: dr/dt for one module.

    ``g'(r) = 2 prior r`` for the Gaussian prior the endstopping
    simulations use.
    """
    bottom = basis.T @ (image - basis @ response)
    return np.asarray(rate / noise * bottom
                      + rate / top_noise * (prediction - response)
                      - rate * 2.0 * prior * response, dtype=np.float64)


def lateral_gradient(image: NDArray[np.float64], basis: NDArray[np.float64],
                     response: NDArray[np.float64], prediction: NDArray[np.float64],
                     rate: float, noise: float, top_noise: float,
                     prior: float) -> NDArray[np.float64]:
    """Eq. 8, the same dynamics written with lateral weights W = U^T U."""
    lateral = basis.T @ basis
    return np.asarray(rate / noise * (basis.T @ image)
                      + rate / top_noise * (prediction - response)
                      - rate * 2.0 * prior * response
                      - rate / noise * (lateral @ response), dtype=np.float64)


def response_fixed_point(image: NDArray[np.float64], basis: NDArray[np.float64],
                         prediction: NDArray[np.float64], noise: float,
                         top_noise: float, prior: float,
                         feedback: bool = True) -> NDArray[np.float64]:
    """The stationary point of Eq. 7 in the linear case, where

    (U^T U / noise + (1 / top_noise + 2 prior) I) r
        = U^T I / noise + prediction / top_noise.

    Without feedback the top-down term is absent on both sides.
    """
    units = basis.shape[1]
    weight = (1.0 / top_noise if feedback else 0.0)
    matrix = basis.T @ basis / noise + (weight + 2.0 * prior) * np.eye(units)
    rhs = basis.T @ image / noise + (prediction / top_noise if feedback else 0.0)
    return np.asarray(np.linalg.solve(matrix, rhs), dtype=np.float64)


def basis_gradient(image: NDArray[np.float64], basis: NDArray[np.float64],
                   response: NDArray[np.float64], rate: float, noise: float,
                   decay: float) -> NDArray[np.float64]:
    """Eq. 9: the Hebbian learning rule for the basis matrix."""
    residual = image - basis @ response
    return np.asarray(rate / noise * np.outer(residual, response) - rate * decay * basis,
                      dtype=np.float64)


def learning_rate(initial: float, inputs: int, per_step: int, factor: float) -> float:
    """The source divides k2 by ``factor`` after every ``per_step`` inputs."""
    if per_step < 1 or factor <= 0:
        raise ValueError("the decay interval and factor must be positive")
    return float(initial / factor ** (inputs // per_step))


def endstopping(curve: NDArray[np.float64], lengths: NDArray[np.int_],
                plateau_from: int = 18) -> NDArray[np.float64]:
    """The degree of endstopping of Fig. 5b, per neuron, in per cent.

    ``(peak - plateau) / peak * 100``, the plateau being the mean
    response to bars longer than ``plateau_from`` pixels.
    """
    peak = curve.max(axis=0)
    plateau = curve[np.asarray(lengths) >= plateau_from].mean(axis=0)
    return np.asarray(100.0 * (peak - plateau) / np.maximum(peak, 1e-12), dtype=np.float64)


def oriented_energy(patch: NDArray[np.float64], orientations: int = 8) -> NDArray[np.float64]:
    """The oriented energy of Fig. 4: the squared answers of quadrature
    pairs of Gabor filters, one per orientation."""
    size = patch.shape[0]
    grid = np.arange(size) - (size - 1) / 2.0
    y, x = np.meshgrid(grid, grid, indexing="ij")
    envelope = np.exp(-(x ** 2 + y ** 2) / (2.0 * (size / 4.0) ** 2))
    out = np.empty(orientations, dtype=np.float64)
    for index in range(orientations):
        angle = np.pi * index / orientations
        phase = 2.0 * np.pi * (x * np.cos(angle) + y * np.sin(angle)) / (size / 2.0)
        even = float(np.sum(patch * envelope * np.cos(phase)))
        odd = float(np.sum(patch * envelope * np.sin(phase)))
        out[index] = even ** 2 + odd ** 2
    return out


def oriented_correlation(image: NDArray[np.float64], distances: NDArray[np.int_],
                         samples: int, seed: int = 0) -> tuple[NDArray[np.float64],
                                                               NDArray[np.float64]]:
    """Fig. 4b: the correlation along the dominant orientation of a local
    patch, against the correlation at right angles to it.

    Random locations are drawn, the dominant orientation of the patch
    around each is taken as the one of largest oriented energy, and the
    product of the centre value with the value at each distance is
    averaged along that direction and along the one at right angles to
    it.
    """
    rng = np.random.default_rng(seed)
    rows, cols = image.shape
    reach = int(np.max(distances))
    patch = 16
    along = np.zeros(len(distances), dtype=np.float64)
    across = np.zeros(len(distances), dtype=np.float64)
    taken = 0
    guard = reach + patch
    while taken < samples:
        row = int(rng.integers(guard, rows - guard))
        col = int(rng.integers(guard, cols - guard))
        window = image[row - patch // 2:row + patch // 2, col - patch // 2:col + patch // 2]
        # the filters of oriented_energy vary along the angle, so the
        # structure they answer to runs at right angles to it
        angle = np.pi * int(np.argmax(oriented_energy(window))) / 8.0
        edge = (float(np.cos(angle)), float(-np.sin(angle)))     # rows, cols
        normal = (float(np.sin(angle)), float(np.cos(angle)))
        centre = float(image[row, col])
        for index, distance in enumerate(distances):
            # along the dominant orientation, and at right angles to it
            step = float(distance)
            for sign, target in ((edge, along), (normal, across)):
                dr, dc = round(step * sign[0]), round(step * sign[1])
                # the mean of the three pixels across the direction, so
                # that rounding to whole pixels does not step off a
                # narrow feature at the longer distances
                wr, wc = round(sign[1]), round(sign[0])
                nearby = [float(image[row + dr + offset * wr, col + dc - offset * wc])
                          for offset in (-1, 0, 1)]
                target[index] += centre * float(np.mean(nearby))
        taken += 1
    scale = samples * float(np.var(image))
    return along / scale, across / scale
