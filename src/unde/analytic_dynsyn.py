"""Closed forms for the spiking network with depressive synapses of
A. Levina, J. M. Herrmann and T. Geisel, "Dynamical synapses causing
self-organized criticality in neural networks", Nature Physics 3 (2007)
857-860 (read from arXiv:0712.1003v1).

Time is counted in units of the external drive interval tau, so the
synaptic recovery time is tau_J = nu * N steps.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.special import gammaln


def synapse_recovery(j_start: float, elapsed: float, alpha: float, u: float,
                     tau_j: float) -> float:
    """Eq. 6: the strength of a synapse ``elapsed`` steps after a spike."""
    if u <= 0 or tau_j <= 0:
        raise ValueError("u and tau_J must be positive")
    return float(alpha / u * (1.0 - (1.0 - u * j_start / alpha) * np.exp(-elapsed / tau_j)))


def mean_strength(alpha: float, u: float, mean_isi: float, nu: float, n: int) -> float:
    """Eq. 7: the mean synaptic strength for a mean inter-spike interval."""
    if not 0 < u <= 1:
        raise ValueError("u is a fraction of the available transmitter")
    decay = float(np.exp(-mean_isi / (nu * n)))
    return float(alpha / u * (1.0 - decay) / (1.0 - (1.0 - u) * decay))


def mean_avalanche_size(a0: float, n: int) -> float:
    """The mean of Eq. 11, <L> = N / (N - (N - 1) a0)."""
    if a0 >= 1.0:
        return float("inf")
    return float(n / (n - (n - 1) * a0))


def avalanche_pmf(sizes: NDArray[np.int_] | NDArray[np.float64], a0: float,
                  n: int) -> NDArray[np.float64]:
    """Eq. 11, the avalanche-size distribution of a static network.

    Taken from C. W. Eurich, M. Herrmann and U. Ernst, Phys. Rev. E 66
    (2002) 066137, which the source cites for it.
    """
    size = np.asarray(sizes, dtype=np.float64)
    if a0 <= 0 or a0 >= 1:
        raise ValueError("the static strength a0 lies strictly between 0 and 1")
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = ((size - 2.0) * np.log(size)
                 + gammaln(n) - gammaln(size) - gammaln(n - size + 1.0)
                 + (size - 1.0) * np.log(a0 / n)
                 + (n - size - 1.0) * np.log1p(-size * a0 / n))
        out = np.exp(log_p) * n * (1.0 - a0) / (n - (n - 1) * a0)
    return np.asarray(np.where(np.isfinite(out), out, 0.0), dtype=np.float64)


def mean_isi(a0: float, n: int, external_input: float, theta: float = 1.0) -> float:
    """Eq. 12: the mean inter-spike interval at a mean strength a0 = u <J>.

    A neuron gains ``(a0 <L> + I_ext) / N`` per avalanche -- the input of
    the ``<L>`` spikes of the avalanche, and the external input it
    receives with probability 1/N -- so it needs ``<kappa> = theta N /
    (a0 <L> + I_ext)`` avalanches to reach threshold, and the mean
    inter-avalanche interval of Eq. 10 is ``theta / I_ext``.
    """
    if external_input <= 0:
        raise ValueError("the external input must be positive")
    gain = a0 * mean_avalanche_size(a0, n) + external_input
    return float(theta / external_input * theta * n / gain)


def self_consistent(alpha: float, u: float, nu: float, n: int,
                    external_input: float) -> tuple[float, float]:
    """Eqs. 3: the simultaneous solution of Eqs. 7 and 12.

    Returns the mean inter-spike interval and the mean strength
    ``a0 = u <J>`` at the fixed point.
    """

    def gap(isi: float) -> float:
        a0 = min(u * mean_strength(alpha, u, isi, nu, n), 1.0 - 1e-12)
        return mean_isi(a0, n, external_input) - isi

    isi = float(brentq(gap, 1.0, 1e12, xtol=1e-6, rtol=1e-12))
    return isi, min(u * mean_strength(alpha, u, isi, nu, n), 1.0)


def limit_interval(alpha: float, u: float, nu: float) -> float:
    """Case (d) of Eq. 4: <isi> / N in the limit of a large network.

    ``c = -nu (ln(alpha - 1) - ln(alpha - 1 + u))``, the unique solution
    for alpha > 1, where u <J> tends to the critical value 1.
    """
    if alpha <= 1:
        raise ValueError("the limit is derived for alpha > 1")
    return float(-nu * (np.log(alpha - 1.0) - np.log(alpha - 1.0 + u)))


def power_law_fit(sizes: NDArray[np.int_], n: int) -> tuple[float, float]:
    """The best-matching power law of Figs. 2 and 3.

    A straight line is fitted by least squares to log10 P(L) against
    log10 L over the sizes seen up to the system size; the exponent and
    the mean-squared deviation from that line are returned.
    """
    counts = np.bincount(np.asarray(sizes, dtype=np.int64), minlength=n + 1)[1:n + 1]
    seen = np.flatnonzero(counts > 0)
    if seen.size < 3:
        return float("nan"), float("nan")
    x = np.log10(seen + 1.0)
    y = np.log10(counts[seen] / counts.sum())
    design = np.vstack([x, np.ones_like(x)]).T
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    deviation = float(np.mean((y - design @ coefficients) ** 2))
    return float(coefficients[0]), deviation
