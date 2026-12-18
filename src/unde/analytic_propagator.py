"""Trade superposition ('propagator') model of price changes (J.-P. Bouchaud,
Y. Gefen, M. Potters and M. Wyart, 'Fluctuations and response in financial
markets: the subtle nature of "random" price changes', Quantitative Finance
4 (2004); arXiv cond-mat/0307332; results for PM-420).

Eq. (12): p_n = sum_(n'<n) G0(n - n') eps_n' ln V_n' + sum eta_n'.  Eq. (7):
sign autocorrelation C0(l) = C0 / l^gamma.  Eq. (22): G0(l) = Gamma0 l0^beta
/ (l0 + l)^beta.  Eq. (17): the average response R_t(l); Eq. (15): the
diffusion for independent signs; Eq. (23): beta_c = (1 - gamma) / 2;
Eq. (24): the prefactor of l^(1 - beta - gamma) in R_t(l).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.special import gamma as gamma_fn

__all__ = [
    "bp_beta_critical",
    "bp_diffusion_independent",
    "bp_effective_number",
    "bp_prefactor",
    "bp_propagator",
    "bp_response",
    "bp_sign_correlation",
    "bp_signs",
]

Floats = NDArray[np.float64]


def bp_propagator(lag: Floats | int, gamma0: float, l0: float, beta: float) -> Floats:
    """Eq. (22): G0(l) = Gamma0 l0^beta / (l0 + l)^beta for l >= 1, 0 below."""
    lag = np.asarray(lag, np.float64)
    out: Floats = np.where(lag >= 1, gamma0 * l0**beta / (l0 + np.maximum(lag, 1.0)) ** beta, 0.0)
    return out


def bp_sign_correlation(lag: Floats | int, c0: float, gam: float) -> Floats:
    """Eq. (7): C0(l) = C0 / l^gamma for l >= 1, 1 at l = 0."""
    lag = np.asarray(lag, np.float64)
    out: Floats = np.where(lag >= 1, c0 / np.maximum(lag, 1.0) ** gam, 1.0)
    return out


def bp_response(lags: NDArray[np.int64], g0: Floats, c1: Floats, mean_log_v: float = 1.0) -> Floats:
    """Eq. (17) summed exactly: R_t(l) = <ln V> G0(l) + sum_(0<n<l) G0(l - n)
    C1(n) + sum_(n>0) [G0(l + n) - G0(n)] C1(n), with G0 and C1 given on
    0, 1, ..., M (the last sum stops where the arrays end)."""
    m = len(g0) - 1
    out = np.zeros(len(lags))
    n = np.arange(1, m + 1)
    for k, ell in enumerate(lags):
        inside = n[n < ell]
        tail = n[n + ell <= m]
        out[k] = (mean_log_v * g0[ell] + float((g0[ell - inside] * c1[inside]).sum())
                  + float(((g0[ell + tail] - g0[tail]) * c1[tail]).sum()))
    return out


def bp_diffusion_independent(ell: int, g0: Floats, mean_log2_v: float = 1.0, d_eta: float = 0.0) -> float:
    """Eq. (15): D_t(l) for independent signs, the second sum stopping where
    G0 (given on 0..M) ends."""
    m = len(g0) - 1
    n = np.arange(1, ell + 1)
    tail = np.arange(1, m - ell + 1)
    return float(mean_log2_v * (float((g0[n] ** 2).sum()) + float(((g0[ell + tail] - g0[tail]) ** 2).sum()))
                 + d_eta * ell)


def bp_beta_critical(gam: float) -> float:
    """Eq. (23): beta_c = (1 - gamma) / 2."""
    return (1.0 - gam) / 2.0


def bp_prefactor(beta: float, gam: float) -> float:
    """Eq. (24) without <ln V> Gamma0 C0: Gamma(1 - gamma) / (Gamma(beta)
    Gamma(2 - beta - gamma)) [pi / sin(pi beta) - pi / sin(pi (1 - beta -
    gamma))]."""
    return float(gamma_fn(1 - gam) / (gamma_fn(beta) * gamma_fn(2 - beta - gam))
                 * (np.pi / np.sin(np.pi * beta) - np.pi / np.sin(np.pi * (1 - beta - gam))))


def bp_effective_number(c0: float, gam: float, horizon: int) -> float:
    """Eq. (8): N_e ~ 1 + C0 horizon^(1 - gamma) / (1 - gamma)."""
    return float(1.0 + c0 * float(horizon) ** (1.0 - gam) / (1.0 - gam))


def bp_signs(n: int, c0: float, gam: float, rng: np.random.Generator) -> Floats:
    """Trade signs with autocorrelation C0 / l^gamma (Eq. 7): the signs of a
    stationary Gaussian sequence with correlation rho(l) = sin(pi C0 l^-gamma
    / 2), since sign correlation = (2 / pi) arcsin rho.  The Gaussian
    sequence comes from circulant embedding (negative eigenvalues of the
    embedding, if any, are set to zero)."""
    m = 2 * n
    lag = np.minimum(np.arange(m), m - np.arange(m))
    rho = np.where(lag == 0, 1.0, np.sin(np.pi / 2 * c0 / np.maximum(lag, 1) ** gam))
    lam = np.clip(np.fft.fft(rho).real, 0.0, None)
    z = rng.normal(size=m) + 1j * rng.normal(size=m)
    x = np.fft.fft(np.sqrt(lam / m) * z).real[:n]
    out: Floats = np.where(x >= 0, 1.0, -1.0)
    return out
