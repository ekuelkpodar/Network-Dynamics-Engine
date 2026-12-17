"""Closed-form results for two models run by engine E5 without a network: the
reinforced Poisson process (PM-143) and the Hawkes intensity process
(PM-145).  The functions are re-exported by :mod:`unde.analytic`.

Each function names the equation of its source, or says that it follows from
the implemented rule and is not printed in the source.  Equation numbers of
PM-143 are those of the published AAAI text (Shen, Wang, Song, Barabási
2014); the arXiv preprint numbers some of them differently.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import digamma, gammaln, ndtr, zeta

Floats = NDArray[np.float64]

__all__ = [
    "hip_branching_factor", "hip_endogenous_response", "hip_impulse_response", "hip_intensity",
    "hip_kernel_sum", "rpp_bayes_prediction", "rpp_bayes_prediction_variance", "rpp_exposure",
    "rpp_fit_prior", "rpp_fitness_estimate", "rpp_forecast", "rpp_log_likelihood",
    "rpp_log_likelihood_gradient", "rpp_posterior", "rpp_prediction", "rpp_prior_gradient",
    "rpp_prior_log_likelihood", "rpp_relaxation_cdf",
]


# --------------------------------------------------- reinforced Poisson process
def rpp_relaxation_cdf(t: Any, mu: float, sigma: float) -> Any:
    """F(t), the integral from 0 to t of the log-normal relaxation function of
    Shen et al. 2014, Eq. 16: Phi((ln t - mu) / sigma)."""
    age = np.asarray(t, np.float64)
    with np.errstate(divide="ignore"):
        return ndtr((np.log(age) - mu) / sigma)


def rpp_exposure(times: Any, horizon: float, mu: float, sigma: float, m: float) -> float:
    """X = (m + n) F(T) - sum of F(t_i) over the n events up to the time T
    (Shen et al. 2014, defined below Eq. 10): the integral over [0, T] of the
    rate divided by the fitness."""
    t = np.asarray(times, np.float64)
    return float((m + t.size) * rpp_relaxation_cdf(horizon, mu, sigma) - rpp_relaxation_cdf(t, mu, sigma).sum())


def rpp_log_likelihood(times: Any, horizon: float, fitness: float, mu: float, sigma: float,
                       m: float) -> float:
    """Logarithm of the likelihood of the event times ``times`` in [0, T]
    (Shen et al. 2014, Eq. 5) with the log-normal relaxation function."""
    t = np.asarray(times, np.float64)
    n = t.size
    tau = (np.log(t) - mu) / sigma
    log_f = -np.log(math.sqrt(2.0 * math.pi) * sigma * t) - 0.5 * tau * tau
    return float(n * math.log(fitness) + np.log(m + np.arange(n)).sum() + log_f.sum()
                 - fitness * rpp_exposure(t, horizon, mu, sigma, m))


def rpp_log_likelihood_gradient(times: Any, horizon: float, fitness: float, mu: float, sigma: float,
                                m: float) -> tuple[float, float]:
    """Derivatives of :func:`rpp_log_likelihood` with respect to mu and sigma
    (Shen et al. 2014, Eqs. 17 and 18)."""
    t = np.asarray(times, np.float64)
    n = t.size
    tau = (np.log(t) - mu) / sigma
    end = (math.log(horizon) - mu) / sigma

    def phi(x: Any) -> Any:
        return np.exp(-0.5 * np.square(x)) / math.sqrt(2.0 * math.pi)

    d_mu = ((tau - fitness * phi(tau)).sum() + fitness * (n + m) * phi(end)) / sigma
    d_sigma = ((tau * tau - fitness * tau * phi(tau)).sum() + fitness * (n + m) * end * phi(end) - n) / sigma
    return float(d_mu), float(d_sigma)


def rpp_fitness_estimate(times: Any, horizon: float, mu: float, sigma: float, m: float) -> float:
    """Maximum-likelihood fitness from the events up to T, the relaxation
    function being known: n / X (Shen et al. 2014, Eq. 6)."""
    n = np.asarray(times).size
    x = rpp_exposure(times, horizon, mu, sigma, m)
    return n / x if x > 0.0 else math.nan


def rpp_prediction(n_observed: float, t: Any, horizon: float, fitness: float, mu: float, sigma: float,
                   m: float) -> Any:
    """Expected count at the time t >= T given n events by T:
    (m + n) exp(fitness (F(t) - F(T))) - m (Shen et al. 2014, Eq. 8).  With
    the true fitness this is the exact conditional mean of the process."""
    y = rpp_relaxation_cdf(t, mu, sigma) - rpp_relaxation_cdf(horizon, mu, sigma)
    return (m + n_observed) * np.exp(fitness * y) - m


def rpp_posterior(times: Any, horizon: float, mu: float, sigma: float, m: float, alpha: float,
                  beta: float) -> tuple[float, float]:
    """Shape and rate of the gamma posterior of the fitness given the events
    up to T and a gamma prior with shape alpha and rate beta:
    (alpha + n, beta + X) (Shen et al. 2014, Eq. 10)."""
    return alpha + np.asarray(times).size, beta + rpp_exposure(times, horizon, mu, sigma, m)


def rpp_bayes_prediction(n_observed: float, exposure: float, t: float, horizon: float, mu: float,
                         sigma: float, m: float, alpha: float, beta: float) -> float:
    """Posterior mean of the count at the time t >= T:
    (m + n) ((beta + X) / (beta + X - Y))^(alpha + n) - m with Y = F(t) - F(T)
    (Shen et al. 2014, Eq. 11).  Infinite when beta + X <= Y."""
    y = float(rpp_relaxation_cdf(t, mu, sigma) - rpp_relaxation_cdf(horizon, mu, sigma))
    rate = beta + exposure
    if rate <= y:
        return math.inf
    return float((m + n_observed) * math.exp(-(alpha + n_observed) * math.log1p(-y / rate)) - m)


def rpp_bayes_prediction_variance(n_observed: float, exposure: float, t: float, horizon: float, mu: float,
                                  sigma: float, m: float, alpha: float, beta: float) -> float:
    """Posterior variance of the prediction of Eq. 8 at the time t:
    (m + n)^2 [((beta + X) / (beta + X - 2 Y))^(alpha + n) - ((beta + X) / (beta + X - Y))^(2 (alpha + n))].
    Printed in the arXiv preprint of the source only (arXiv:1401.0778v1,
    Eq. 12); it is the spread due to the unknown fitness, not that of the
    count itself.  Infinite when beta + X <= 2 Y."""
    y = float(rpp_relaxation_cdf(t, mu, sigma) - rpp_relaxation_cdf(horizon, mu, sigma))
    rate = beta + exposure
    if rate <= 2.0 * y:
        return math.inf
    shape = alpha + n_observed
    second = math.exp(-shape * math.log1p(-2.0 * y / rate))
    first = math.exp(-2.0 * shape * math.log1p(-y / rate))
    return float((m + n_observed) ** 2 * (second - first))


def rpp_forecast(times: Any, horizon: float, t: float, mu: float, sigma: float, m: float, alpha: float,
                 beta: float) -> dict[str, float]:
    """Everything the source derives from the events up to T about the count
    at the time t: the number of events, the fitness estimate of Eq. 6, the
    prediction of Eq. 8 with that estimate, and the prediction of Eq. 11 with
    the standard deviation of :func:`rpp_bayes_prediction_variance`."""
    n = int(np.asarray(times).size)
    x = rpp_exposure(times, horizon, mu, sigma, m)
    fitness = rpp_fitness_estimate(times, horizon, mu, sigma, m)
    plain = float(rpp_prediction(n, t, horizon, fitness, mu, sigma, m)) if math.isfinite(fitness) else math.nan
    return {"events_at_observation": float(n), "estimated_fitness": fitness, "predicted_events": plain,
            "bayes_predicted_events": rpp_bayes_prediction(n, x, t, horizon, mu, sigma, m, alpha, beta),
            "bayes_prediction_sd": math.sqrt(rpp_bayes_prediction_variance(n, x, t, horizon, mu, sigma,
                                                                           m, alpha, beta))}


def rpp_prior_log_likelihood(counts: Any, exposures: Any, alpha: float, beta: float) -> float:
    """The part of the logarithmic likelihood of Shen et al. 2014, Eq. 12 that
    depends on the prior: the sum over items, with n events and exposure X,
    of alpha ln beta - ln Gamma(alpha) + ln Gamma(alpha + n) - (alpha + n) ln(beta + X)."""
    n = np.asarray(counts, np.float64)
    x = np.asarray(exposures, np.float64)
    return float(np.sum(alpha * math.log(beta) - gammaln(alpha) + gammaln(alpha + n)
                        - (alpha + n) * np.log(beta + x)))


def rpp_prior_gradient(counts: Any, exposures: Any, alpha: float, beta: float) -> tuple[float, float]:
    """Derivatives of :func:`rpp_prior_log_likelihood` with respect to alpha
    and beta (Shen et al. 2014, Eqs. 14 and 13), written with the latent
    fitness (alpha + n) / (beta + X) of Eq. 15."""
    n = np.asarray(counts, np.float64)
    x = np.asarray(exposures, np.float64)
    latent = (alpha + n) / (beta + x)
    d_alpha = (n.size * (math.log(beta) - digamma(alpha)) + np.log(latent / (alpha + n)).sum()
               + digamma(alpha + n).sum())
    d_beta = n.size * alpha / beta - latent.sum()
    return float(d_alpha), float(d_beta)


def rpp_fit_prior(counts: Any, exposures: Any, start: tuple[float, float] = (1.0, 1.0)) -> tuple[float, float]:
    """The prior parameters (alpha, beta) that maximise Eq. 12 of Shen et al.
    2014 for items with the given event counts and exposures (relaxation
    functions taken as known).  The source names the gradients and no
    particular optimiser; this one is L-BFGS on ln alpha and ln beta."""
    def objective(z: Floats) -> tuple[float, Floats]:
        a, b = math.exp(z[0]), math.exp(z[1])
        d_a, d_b = rpp_prior_gradient(counts, exposures, a, b)
        return -rpp_prior_log_likelihood(counts, exposures, a, b), np.array([-d_a * a, -d_b * b])

    found = minimize(objective, np.log(np.asarray(start, np.float64)), jac=True, method="L-BFGS-B",
                     bounds=[(-20.0, 20.0)] * 2, options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 1000})
    return float(math.exp(found.x[0])), float(math.exp(found.x[1]))


# ----------------------------------------------------- Hawkes intensity process
def hip_intensity(promotion: Any, steps: int, sensitivity: float, kernel_scale: float, kernel_cutoff: float,
                  kernel_exponent: float, shock: float = 0.0, background: float = 0.0) -> Floats:
    """xi[0 .. steps]: xi[t] = gamma 1[t = 0] + eta 1[t > 0] + mu s[t]
    + C sum over lags 1..t of xi[t - lag] (lag + c)^-(1 + theta) (Rizoiu et
    al. 2017, Eqs. 4 and 5; written out in their appendix, Eq. 34).  ``promotion``
    is s[0], s[1], ... and counts as 0 beyond its end."""
    from .engines.e5_intensity import convolve_history, power_kernel

    n = int(steps) + 1
    seen = np.zeros(n, np.float64)
    given = np.atleast_1d(np.asarray(promotion, np.float64))[:n]
    seen[: given.size] = given
    drive = sensitivity * seen + background
    drive[0] += shock - background
    return convolve_history(drive, power_kernel(np.arange(1, n + 1), kernel_scale, kernel_cutoff,
                                                kernel_exponent))


def hip_impulse_response(steps: int, kernel_scale: float, kernel_cutoff: float, kernel_exponent: float) -> Floats:
    """The response to one unit of outside drive at step 0, for ``steps``
    time steps (Rizoiu et al. 2017, Eq. 7)."""
    from .engines.e5_intensity import impulse_response

    return impulse_response(steps, kernel_scale, kernel_cutoff, kernel_exponent)


def hip_endogenous_response(kernel_scale: float, kernel_cutoff: float, kernel_exponent: float,
                            steps: int = 10_000) -> float:
    """The endogenous response: the impulse response summed over ``steps``
    time steps, 10,000 in the source (Rizoiu et al. 2017, Sec. 2.5).  Above
    the critical point it grows with the number of steps and can be infinite
    in floating point."""
    with np.errstate(over="ignore"):
        return float(hip_impulse_response(steps, kernel_scale, kernel_cutoff, kernel_exponent).sum())


def hip_branching_factor(kernel_scale: float, kernel_cutoff: float, kernel_exponent: float) -> float:
    """n = C / (theta c^theta), the integral of the kernel over continuous
    time: the mean number of events one event causes directly (Rizoiu et al.
    2017, appendix Sec. 1.3)."""
    return float(kernel_scale / (kernel_exponent * kernel_cutoff ** kernel_exponent))


def hip_kernel_sum(kernel_scale: float, kernel_cutoff: float, kernel_exponent: float) -> float:
    """C times the sum over lags 1, 2, ... of (lag + c)^-(1 + theta), which is
    C zeta(1 + theta, 1 + c) with the Hurwitz zeta function.  Not printed in
    the source: it is what takes the place of the branching factor in the
    discrete recursion, whose impulse response sums to 1 / (1 - this) when it
    is below 1 and grows without bound when it is above."""
    return float(kernel_scale * zeta(1.0 + kernel_exponent, 1.0 + kernel_cutoff))
