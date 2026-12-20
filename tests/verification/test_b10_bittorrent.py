"""PM-406, the BitTorrent fluid model.

Checked against D. Qiu and R. Srikant, 'Modeling and performance
analysis of BitTorrent-like peer-to-peer networks', ACM SIGCOMM
Computer Communication Review 34 (2004) 367-378.
"""

from __future__ import annotations

import math

import numpy as np

from unde import simulate
from unde.analytic_bittorrent import (
    bittorrent_dies,
    bittorrent_download_time,
    bittorrent_efficiency,
    bittorrent_eigenvalues,
    bittorrent_equilibrium,
    bittorrent_jacobian,
    bittorrent_noise,
    bittorrent_piece_miss,
    bittorrent_rate,
    bittorrent_upload_limited,
    bittorrent_variance,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-406")
ARRIVAL, UPLOAD, DOWNLOAD, ABORT, LEAVE, ETA = 20.0, 2.0, 6.0, 0.1, 4.0, 0.985


def test_the_swarm_settles_where_the_formula_says() -> None:
    """Eq. 5: the run runs to the equilibrium the closed form gives."""
    rate = bittorrent_rate(DOWNLOAD, UPLOAD, ETA, LEAVE)
    assert abs(rate - 1.0 / ((1.0 / UPLOAD - 1.0 / LEAVE) / ETA)) < 1e-9
    downloaders, seeds = bittorrent_equilibrium(ARRIVAL, ABORT, rate, LEAVE)
    run = simulate(M, None, {}, seed=1, max_steps=400)
    assert abs(run.scalars["downloaders"] - downloaders) < 1e-3
    assert abs(run.scalars["seeds"] - seeds) < 1e-3
    assert abs(run.scalars["seeds"] - ARRIVAL / (LEAVE * (1.0 + ABORT / rate))) < 1e-9
    # Little's law on the swarm, as the source applies it
    assert abs(run.scalars["measured_download_time"] - run.scalars["download_time"]) < 1e-4


def test_the_download_time_does_not_depend_on_the_arrival_rate() -> None:
    """The source's first insight from Eq. 6: T = 1/(theta + beta), with no lambda in it."""
    rate = bittorrent_rate(DOWNLOAD, UPLOAD, ETA, LEAVE)
    expected = bittorrent_download_time(ABORT, rate)
    times = []
    for arrival in (2.0, 20.0, 200.0, 2000.0):
        run = simulate(M, None, {"arrival": arrival}, seed=1, max_steps=400)
        times.append(run.scalars["measured_download_time"])
        assert abs(run.scalars["downloaders"] / arrival - expected) < 1e-3
    assert float(np.ptp(times)) < 1e-3
    # better sharing is quicker, and seeds that leave sooner are slower
    better = simulate(M, None, {"efficiency": 1.0}, seed=1, max_steps=400)
    assert better.scalars["download_time"] < expected
    impatient = simulate(M, None, {"seed_departure": 8.0}, seed=1, max_steps=400)
    assert impatient.scalars["download_time"] > expected


def test_which_bandwidth_is_the_bottleneck() -> None:
    """1/beta = max{1/c, (1/eta)(1/mu - 1/gamma)}: past a point a faster link buys nothing."""
    assert bittorrent_upload_limited(DOWNLOAD, UPLOAD, ETA, LEAVE)
    run = simulate(M, None, {}, seed=1, max_steps=400)
    assert run.scalars["upload_limited"]
    slow = simulate(M, None, {"download": 2.5}, seed=1, max_steps=400)
    assert not slow.scalars["upload_limited"]
    assert slow.scalars["download_time"] > run.scalars["download_time"]
    # once the sharing binds, a faster download link changes nothing at all
    faster = simulate(M, None, {"download": 60.0}, seed=1, max_steps=400)
    assert abs(faster.scalars["download_time"] - run.scalars["download_time"]) < 1e-12
    # and seeds that stay longer than a peer can upload put the download link back in charge
    patient = simulate(M, None, {"seed_departure": 1.0}, seed=1, max_steps=400)
    assert not patient.scalars["upload_limited"]
    assert abs(patient.scalars["effective_rate"] - DOWNLOAD) < 1e-12


def test_a_swarm_without_sharing_dies_when_its_seeds_leave_quickly() -> None:
    """With eta = 0 and gamma > mu the seeds decay at least as fast as exp((mu - gamma) t)."""
    assert bittorrent_dies(0.0, UPLOAD, LEAVE)
    assert not bittorrent_dies(0.0, UPLOAD, 1.0)
    dying = simulate(M, None, {"efficiency": 0.0}, seed=1, max_steps=2000)
    assert dying.scalars["swarm_dies"]
    seeds = np.asarray(dying.series["seeds"])
    assert seeds[-1] < 1e-6 * max(seeds[0], 1e-12)
    times = np.asarray(dying.t)
    keep = (seeds > 1e-12) & (times > 0.2)
    decay = float(np.polyfit(times[keep], np.log(seeds[keep]), 1)[0])
    assert decay <= UPLOAD - LEAVE + 1e-6
    # with slow seeds the same swarm survives on the seeds alone and is download limited
    alive = simulate(M, None, {"efficiency": 0.0, "seed_departure": 1.0}, seed=1, max_steps=2000)
    assert not alive.scalars["swarm_dies"]
    assert abs(alive.scalars["effective_rate"] - DOWNLOAD) < 1e-12


def test_the_sharing_efficiency_of_equation_seven() -> None:
    """Eq. 7 and the sum behind it: a few hundred pieces already give an eta close to one."""
    assert abs(bittorrent_piece_miss(400) - math.log(400) / 400) < 0.002
    assert abs(bittorrent_efficiency(400, 1) - 0.985) < 0.001
    assert bittorrent_efficiency(400, 4) > bittorrent_efficiency(400, 1)
    assert bittorrent_efficiency(400, 40) > 0.9999
    assert bittorrent_efficiency(400, 0) == 0.0
    run = simulate(M, None, {}, seed=1, max_steps=400, variant="piece-sharing")
    assert run.scalars["sharing_efficiency"] > 0.9999
    assert run.scalars["downloaders"] < simulate(M, None, {}, seed=1,
                                                 max_steps=400).scalars["downloaders"]


def test_the_equilibrium_is_locally_stable() -> None:
    """Eqs. 8-11: both Jacobians have eigenvalues with strictly negative real parts."""
    for limited in (True, False):
        jacobian = bittorrent_jacobian(ABORT, UPLOAD, ETA, LEAVE, DOWNLOAD, limited)
        values = bittorrent_eigenvalues(jacobian)
        assert float(np.max(values.real)) < 0.0
        # the characteristic polynomials the source writes down
        trace, determinant = float(np.trace(jacobian)), float(np.linalg.det(jacobian))
        if limited:
            assert abs(-trace - (UPLOAD * ETA + ABORT + LEAVE - UPLOAD)) < 1e-12
            assert abs(determinant - (UPLOAD * ETA * LEAVE + ABORT * (LEAVE - UPLOAD))) < 1e-12
        else:
            assert abs(-trace - (ABORT + LEAVE + DOWNLOAD)) < 1e-12
            assert abs(determinant - (ABORT + DOWNLOAD) * LEAVE) < 1e-12
    run = simulate(M, None, {}, seed=1, max_steps=400)
    assert run.scalars["locally_stable"] and run.scalars["slowest_decay"] < 0.0
    # a swarm started far from the equilibrium comes back to it
    far = simulate(M, None, {"start_downloaders": 200.0, "start_seeds": 0.0}, seed=1,
                   max_steps=400)
    assert abs(far.scalars["downloaders"] - run.scalars["downloaders"]) < 1e-3


def test_the_fluctuation_matches_its_lyapunov_variance() -> None:
    """Eqs. 12-14: the wander about the fluid model has the covariance the Lyapunov equation
    gives."""
    rate = bittorrent_rate(DOWNLOAD, UPLOAD, ETA, LEAVE)
    jacobian = bittorrent_jacobian(ABORT, UPLOAD, ETA, LEAVE, DOWNLOAD, True)
    noise = bittorrent_noise(ABORT, rate)
    assert noise.shape == (2, 4)
    covariance = bittorrent_variance(jacobian, noise)
    residual = jacobian @ covariance + covariance @ jacobian.T + noise @ noise.T
    assert float(np.abs(residual).max()) < 1e-10
    run = simulate(M, None, {}, seed=5, max_steps=20000, variant="fluctuations")
    downloaders = np.asarray(run.series["downloaders"])[4000:]
    seeds = np.asarray(run.series["seeds"])[4000:]
    assert abs(float(downloaders.var()) - run.scalars["downloader_variance"]) < \
        0.3 * run.scalars["downloader_variance"]
    assert abs(float(seeds.var()) - run.scalars["seed_variance"]) < 0.3 * run.scalars[
        "seed_variance"]
    assert abs(float(downloaders.mean()) - run.scalars["predicted_downloaders"]) < 0.5
