"""Observation models: exact incidence, delays that conserve mass, likelihoods against scipy.stats, seeded draws."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from usde.observation import (
    ObservationModel,
    apply_delay,
    expected,
    gamma_delay_weights,
    log_likelihood,
    observe,
    sample,
    with_values,
)


def _latent() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    t = np.linspace(0.0, 200.0, 2001)
    s = 1.0 / (1.0 + np.exp((t - 30.0) / 4.0)) * 0.9 + 0.1  # decreasing from ~1 to 0.1
    i = 0.05 * np.exp(-((t - 35.0) / 10.0) ** 2)
    return t, {"S": s, "I": i, "R": 1.0 - s - i}


def test_usde_observation_incidence_is_the_exact_drop_in_s() -> None:
    t, lat = _latent()
    om = ObservationModel(quantity="incidence", population=1000.0, noise="none")
    t_obs = np.arange(1.0, 201.0)
    mu = expected(lat, t, om, t_obs=t_obs)
    s_at = np.interp(t_obs, t, lat["S"])
    s_before = np.interp(t_obs - 1.0, t, lat["S"])
    np.testing.assert_allclose(mu, (s_before - s_at) * 1000.0, rtol=1e-12, atol=1e-12)
    # summed daily incidence = cumulative incidence at the end
    assert mu.sum() == pytest.approx((lat["S"][0] - lat["S"][-1]) * 1000.0, rel=1e-12)


def test_usde_observation_incidence_from_a_cumulative_flow_and_weekly_sums() -> None:
    t = np.linspace(0.0, 70.0, 701)
    c = 0.002 * t**2  # cumulative flow
    lat = {"C": c, "I": np.zeros_like(t)}
    daily = ObservationModel(quantity="incidence", population=1.0, noise="none")
    weekly = ObservationModel(quantity="incidence", population=1.0, noise="none", step=7.0)
    d = expected(lat, t, daily, t_obs=np.arange(1.0, 71.0))
    w = expected(lat, t, weekly, t_obs=np.arange(7.0, 71.0, 7.0))
    np.testing.assert_allclose(d, 0.002 * (np.arange(1.0, 71.0) ** 2 - np.arange(0.0, 70.0) ** 2), rtol=1e-9)
    np.testing.assert_allclose(w, d.reshape(10, 7).sum(axis=1), rtol=1e-9)
    cum = expected(lat, t, ObservationModel(quantity="cumulative", population=1.0, noise="none"),
                   t_obs=np.array([10.0, 70.0]))
    np.testing.assert_allclose(cum, [0.2, 9.8], rtol=1e-12)


def test_usde_observation_levels_scale_with_population_and_rho() -> None:
    t, lat = _latent()
    a = expected(lat, t, ObservationModel(quantity="prevalence", population=500.0, noise="none"))
    b = expected(lat, t, ObservationModel(quantity="prevalence", population=500.0, rho=0.25, noise="none"))
    np.testing.assert_allclose(a, lat["I"] * 500.0)
    np.testing.assert_allclose(b, 0.25 * a)
    c = expected(lat, t, ObservationModel(quantity="removed", population=2.0, noise="none"), params={"rho": 0.5})
    np.testing.assert_allclose(c, lat["R"])


def test_usde_observation_delays_shift_and_conserve_mass() -> None:
    t, lat = _latent()
    t_obs = np.arange(1.0, 201.0)
    base = ObservationModel(quantity="incidence", population=1000.0, noise="none")
    fixed = base.model_copy(update={"delay": "fixed", "delay_lag": 5.0})
    gam = base.model_copy(update={"delay": "gamma", "delay_mean": 6.0, "delay_sd": 3.0})
    m0 = expected(lat, t, base, t_obs=t_obs)
    mf = expected(lat, t, fixed, t_obs=t_obs)
    mg = expected(lat, t, gam, t_obs=t_obs)
    # a fixed lag shifts the series by exactly the lag
    np.testing.assert_allclose(mf[5:], m0[:-5], rtol=1e-9, atol=1e-9)
    # neither delay creates or destroys cases (the epidemic is over long before t = 200 minus the delay tail)
    assert mf.sum() == pytest.approx(m0.sum(), rel=1e-6)
    assert mg.sum() == pytest.approx(m0.sum(), rel=1e-6)
    # the gamma delay moves the peak later by roughly its mean
    assert 3.0 < float(t_obs[np.argmax(mg)] - t_obs[np.argmax(m0)]) < 9.0


def test_usde_observation_gamma_weights() -> None:
    w = gamma_delay_weights(6.0, 3.0, 0.1)
    assert w.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(w >= 0)
    mean = float(np.sum(np.arange(w.size) * 0.1 * w))
    assert mean == pytest.approx(6.0, abs=0.05)
    # a delay on a non-uniform grid is refused
    om = ObservationModel(quantity="prevalence", population=1.0, noise="none", delay="gamma", delay_mean=2.0,
                          delay_sd=1.0)
    with pytest.raises(ValueError, match="uniform"):
        apply_delay(np.ones(3), np.array([0.0, 1.0, 3.0]), om)


def test_usde_observation_likelihoods_match_scipy() -> None:
    rng = np.random.default_rng(0)
    mu = rng.uniform(0.5, 50.0, 40)
    y = rng.poisson(mu).astype(float)
    pois = ObservationModel(population=1.0, noise="poisson")
    assert log_likelihood(y, mu, pois) == pytest.approx(float(stats.poisson.logpmf(y, mu).sum()), rel=1e-12)
    k = 3.5
    nb = ObservationModel(population=1.0, noise="negative-binomial", dispersion=k)
    ref = float(stats.nbinom.logpmf(y, k, k / (k + mu)).sum())
    assert log_likelihood(y, mu, nb) == pytest.approx(ref, rel=1e-10)
    assert log_likelihood(y, mu, nb.model_copy(update={"dispersion": 1.0}), {"dispersion": k}) == \
        pytest.approx(ref, rel=1e-10)
    gl = ObservationModel(population=1.0, noise="gaussian-log", sd=0.3)
    ref = float(stats.norm.logpdf(np.log1p(y), np.log1p(mu), 0.3).sum())
    assert log_likelihood(y, mu, gl) == pytest.approx(ref, rel=1e-12)
    none = ObservationModel(noise="none")
    sd = float(np.sqrt(np.mean((y - mu) ** 2)))
    assert log_likelihood(y, mu, none) == pytest.approx(float(stats.norm.logpdf(y, mu, sd).sum()), rel=1e-10)
    # missing observations are skipped
    y2 = y.copy()
    y2[3] = np.nan
    keep = np.isfinite(y2)
    assert log_likelihood(y2, mu, pois) == pytest.approx(float(stats.poisson.logpmf(y[keep], mu[keep]).sum()))


def test_usde_observation_samplers_are_seeded_and_unbiased() -> None:
    mu = np.full(20_000, 12.0)
    for om in (ObservationModel(population=1.0, noise="poisson"),
               ObservationModel(population=1.0, noise="negative-binomial", dispersion=2.0)):
        a = sample(mu, om, np.random.default_rng(5))
        b = sample(mu, om, np.random.default_rng(5))
        np.testing.assert_array_equal(a, b)
        assert a.mean() == pytest.approx(12.0, rel=0.02)
    nb = sample(mu, ObservationModel(population=1.0, noise="negative-binomial", dispersion=2.0),
                np.random.default_rng(1))
    assert nb.var() == pytest.approx(12.0 + 12.0**2 / 2.0, rel=0.05)
    t, lat = _latent()
    om = ObservationModel(quantity="prevalence", population=1000.0, noise="poisson")
    np.testing.assert_array_equal(observe(lat, t, om, np.random.default_rng(3)),
                                  observe(lat, t, om, np.random.default_rng(3)))
    np.testing.assert_allclose(observe(lat, t, om), lat["I"] * 1000.0)


def test_usde_observation_model_validation() -> None:
    with pytest.raises(ValueError, match="population"):
        ObservationModel(noise="poisson")
    with pytest.raises(ValueError, match="dispersion"):
        ObservationModel(population=1.0, noise="negative-binomial")
    with pytest.raises(ValueError, match="sd"):
        ObservationModel(noise="gaussian-log")
    with pytest.raises(ValueError):
        ObservationModel(population=1.0, rho=1.5)
    with pytest.raises(ValueError):
        ObservationModel(population=1.0, extra_field=1)  # type: ignore[call-arg]
    om = ObservationModel(population=1.0, noise="negative-binomial", fit_dispersion=True, fit_rho=True)
    assert with_values(om, {"rho": 0.4, "dispersion": 7.0}).dispersion == 7.0
    with pytest.raises(ValueError):
        with_values(om, {"beta": 1.0})
