"""Expansion evaluation benchmarks: A1, A5, B4, B5, C4, C5."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from unde.toolkit.result import rng
from usde.evaluation import generators as gen
from usde.evaluation import observation as obs
from usde.evaluation import recovery, temporal
from usde.evaluation import spatial_events as se
from usde.evaluation import uncertainty as unc


# ------------------------------------------------------------------ A5
def test_power_law_exponent_recovered_and_beats_linear_on_unseen_radii():
    r = recovery.benchmark(seed=0)
    assert r.values["exponent"] == pytest.approx(1.5, abs=4 * r.values["exponent_se"] + 1e-9)
    assert r.errors["exponent_error"] < 0.02
    assert r.values["rmse_power_law_test"] < 0.2 * r.values["rmse_linear_test"]


def test_noise_free_exponent_is_exact():
    r, T = recovery.kepler_data(30, 0.5, 3.0, seed=4)
    k, c, _ = recovery.log_slope(r, T)
    assert k == pytest.approx(1.5, abs=1e-12) and c == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError):
        recovery.log_slope(np.array([-1.0, 1.0]), np.array([1.0, 1.0]))


def test_d11_recovers_the_power_law_as_a_candidate_only():
    r = recovery.benchmark(seed=0, use_d11=True)
    d11 = r.values["d11"]
    assert "r**1.5" in d11["equation"].replace(" ", "")
    assert d11["evidence_status"] == "candidate"          # never auto-promoted
    assert d11["rmse_test"] < r.values["rmse_linear_test"]


# ------------------------------------------------------------------ B4
def test_bootstrap_interval_coverage_on_independent_trials():
    def trial(g):
        x = g.normal(3.0, 2.0, 40)
        return unc.bootstrap_ci(x, n_boot=400, rng=g), 3.0
    res = unc.coverage_check(trial, n_trials=300, seed=11)
    assert abs(res["coverage"] - 0.95) < 4 * 0.0126          # binomial SE at 95 % for 300 trials


def test_block_bootstrap_covers_dependent_mean_where_naive_fails():
    def block(g):
        return unc.block_bootstrap_ci(unc.ar1(400, 0.8, g), block=20, n_boot=300, rng=g), 0.0

    def naive(g):
        return unc.bootstrap_ci(unc.ar1(400, 0.8, g), n_boot=300, rng=g), 0.0
    cb = unc.coverage_check(block, 200, seed=5)["coverage"]
    cn = unc.coverage_check(naive, 200, seed=5)["coverage"]
    assert cb > 0.85 and cn < 0.7


def test_exact_binomial_interval_and_birthday():
    lo, hi = unc.clopper_pearson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** 0.1)
    assert unc.birthday_exact(23) == pytest.approx(0.507297, abs=1e-6)
    g = rng(0, 208)
    sims = np.array([len(set(g.integers(0, 365, 23))) < 23 for _ in range(20000)])
    lo, hi = unc.clopper_pearson(int(sims.sum()), len(sims), 0.999)
    assert lo <= unc.birthday_exact(23) <= hi


# ------------------------------------------------------------------ B5
def test_default_single_split_matches_d27_rule():
    t = np.arange(20.0)
    (w,) = temporal.windows(t, 0.75)
    assert w.train_end == 15 and w.test_end == 20          # ceil(0.75 * 20)


def test_expanding_windows_are_contiguous_and_end_on_the_d27_split():
    ws = temporal.windows(np.arange(100.0), 0.8, n_windows=4)
    assert [w.train_end for w in ws] == [20, 40, 60, 80]
    assert all(a.test_end == b.train_end for a, b in itertools.pairwise(ws))
    assert ws[-1].test_end == 100


def test_grouped_timestamps_split_together_and_unordered_data_refused():
    t = np.repeat(np.arange(10.0), 3)
    (w,) = temporal.windows(t, 0.7)
    assert w.train_end == 7                                 # cut on distinct times
    with pytest.raises(ValueError, match="sorted"):
        temporal.windows(np.array([3.0, 1.0, 2.0]), 0.7)


def test_changing_future_values_leaves_past_predictions_unchanged():
    t, y = temporal.regime_series(120, rng(1, 336))
    f = {"ar": temporal.ar_forecaster(3), "persistence": temporal.persistence}
    base = temporal.evaluate(t, y, f, split=0.8, n_windows=3)
    y2 = y.copy()
    y2[96:] += 100.0                                        # only the last window's test block
    moved = temporal.evaluate(t, y2, f, split=0.8, n_windows=3)
    for k in f:
        assert base[k][0] == moved[k][0]                    # window 1: train < 48, test < 72
        assert base[k][1] == moved[k][1]                    # window 2: train < 72, test < 96
        assert base[k][-1]["rmse"] != moved[k][-1]["rmse"]


def test_ar_beats_persistence_per_window_and_missing_values_reported():
    g = rng(2, 379)
    t = np.arange(300.0)
    y = np.sin(2 * np.pi * t / 12) * 3 + g.normal(0, 0.3, 300)
    y[[10, 50, 250]] = np.nan
    res = temporal.evaluate(t, y, {"ar": temporal.ar_forecaster(3), "persistence": temporal.persistence},
                            split=0.9, n_windows=3)
    assert len(res["ar"]) == 3
    assert sum(w["n_missing"] for w in res["ar"]) == 1
    assert all(a["rmse"] < p["rmse"] for a, p in zip(res["ar"], res["persistence"], strict=True))


# ------------------------------------------------------------------ C4
def test_frequency_recovered_under_noise_and_missing_samples():
    fs, n = 50.0, 2000
    t = np.arange(n) / fs
    x = obs.signal(t, 1.7)
    y, info = obs.measure(x, 1.0, rng(3, 15), missing=0.05)
    est = obs.dominant_frequency(y, fs)
    assert est["frequency"] == pytest.approx(1.7, abs=est["resolution"])
    assert est["n_interpolated"] == info["n_missing"] > 0


def test_causal_filter_beats_raw_on_held_out_and_ignores_the_future():
    fs, n = 100.0, 3000
    t = np.arange(n) / fs
    x = obs.signal(t, 0.5)
    y, _ = obs.measure(x, 1.0, rng(4, 367))
    f = obs.causal_lowpass(y, 5.0, fs)
    err = obs.heldout_error(x, y, f, start=2000)
    assert err["rmse_filtered"] < 0.5 * err["rmse_raw"]
    y2 = y.copy()
    y2[2500:] = 0.0
    assert np.array_equal(obs.causal_lowpass(y2, 5.0, fs)[:2500], f[:2500])


def test_causal_filter_lag_is_a_bias_not_noise():
    fs = 100.0
    t = np.arange(3000) / fs
    x = obs.signal(t, 0.5)
    lagged = obs.heldout_error(x, x, obs.causal_lowpass(x, 2.0, fs), start=2000)["rmse_filtered"]
    assert lagged > 0.3          # noise-free input: the whole error is phase lag


# ------------------------------------------------------------------ C5
EXT = (1.0, 1.0, 10.0)


def test_independent_events_do_not_prefer_clustering():
    g = rng(5, 334)
    c = se.count_table(se.poisson_events(200.0, EXT, g), 4, 4, 5, EXT)
    wins = [se.holdout_compare(c, r, b)["preferred"] for r, b in [(0, 0), (5, 2), (15, 4)]]
    assert wins == ["poisson"] * 3


def test_clustered_events_prefer_the_clustered_model_on_held_out_cells():
    g = rng(6, 339)
    c = se.count_table(se.clustered_events(8.0, 25.0, 0.04, 0.2, EXT, g), 4, 4, 5, EXT)
    res = se.holdout_compare(c, 5, 2)
    assert res["preferred"] == "negbin" and res["dispersion_alpha"] > 0.2
    with pytest.raises(ValueError):
        se.count_table(np.array([[0.1, np.nan, 1.0]]), 2, 2, 2, EXT)


# ------------------------------------------------------------------ A1
def test_graph_measures_separate_random_from_spatial():
    er = gen.make("erdos_renyi", 300, 6.0, 11)
    rgg = gen.make("random_geometric", 300, 6.0, 11)
    assert gen.clustering(rgg) > 5 * gen.clustering(er)
    assert 0 < gen.giant_fraction(rgg) <= 1 and gen.giant_fraction(er) > 0.9


@pytest.mark.slow
def test_d16_recognises_random_and_spatial_graphs_on_held_out_seeds():
    rows = [gen.run_case(t, s, n=150) for t in ("erdos_renyi", "random_geometric") for s in (101, 102)]
    cm = gen.confusion(rows)
    assert cm["erdos_renyi"] == {"erdos_renyi": 2}
    assert cm["random_geometric"] == {"random_geometric": 2}


@pytest.mark.slow
def test_without_the_spatial_family_d16_rejects_spatial_graphs():
    opts = {**gen.QUICK, "generators": ["erdos_renyi", "barabasi_albert", "watts_strogatz", "random_regular",
                                        "power_law_configuration_es", "stochastic_block_model"]}
    rows = [gen.run_case("random_geometric", s, n=150, options=opts) for s in (101, 102)]
    assert gen.rejection_rate(rows, "random_geometric") == 1.0
