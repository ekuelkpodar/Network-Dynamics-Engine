"""Verification of unslotted ALOHA random access (PM-281) against Abramson
(1970): collisions by hand, conservation of packets, the exact share of a
Poisson stream that gets through, the source's Eq. (2) between channel
traffic and channel utilization, the collapse above 1/2e, and the numbers
the source prints.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import unde
import unde.analytic as an
from unde.engines.e1_aloha import MAX_BACKLOG, advance, overlapping
from unde.engines.rng import seed_state

TAU = 0.034


def _params(load: float, spread: float, users: int = 300) -> dict[str, float]:
    """Parameters that offer ``load`` new packets per packet duration."""
    return {"users": users, "message_rate": load / (users * TAU), "packet_duration": TAU,
            "retransmission_spread": spread}


def test_collisions_by_hand() -> None:
    # packets of duration 1 starting at these times; two packets overlap when their starts are
    # less than 1 apart (the source's Fig. 2 and its 'pessimistic assumption': both are lost)
    starts = np.array([0.0, 2.0, 2.5, 4.0, 5.0, 5.9, 6.8, 9.0])
    #                  ok   lost lost ok   lost lost lost ok
    # (4.0 and 5.0 are exactly 1 apart: the first has ended; 5.0-5.9 and 5.9-6.8 overlap)
    assert overlapping(starts, 1.0).tolist() == [False, True, True, False, True, True, True, False]
    assert overlapping(np.array([3.0]), 1.0).tolist() == [False]
    with pytest.raises(ValueError, match="increasing"):
        overlapping(np.array([1.0, 0.5]), 1.0)

    # the kernel on the same instants: a heap of pending starts, no new packets (next one at infinity)
    heap = np.empty(64)
    heap[:8] = starts    # increasing order is a valid heap
    reals = np.array([math.inf, -math.inf])
    ints = np.array([8, 0, 0, 0, 0, 0], np.int64)   # 8 pending; no earlier packet to settle
    ok = advance(heap, reals, ints, seed_state(np.uint64(1)), 9.5, 1.0, 1.0, 1e9)
    assert ok
    size, _fate, messages, sent, delivered, lost = ints.tolist()
    # the three undisturbed packets are through except the last, which is still on the air at 9.5;
    # the five lost ones wait to be repeated (far in the future, with this spread)
    assert (sent, delivered, lost, size, messages) == (8, 2, 5, 5, 0)
    assert advance(heap, reals, ints, seed_state(np.uint64(1)), 10.0, 1.0, 1.0, 1e9)
    assert ints[4] == 3    # at time 10 the packet started at 9 has ended undisturbed


def test_packets_are_conserved() -> None:
    for load, spread in ((0.05, 50.0), (0.12, 200.0), (0.3, 20.0)):
        run = unde.simulate("PM-281", None, _params(load, spread), seed=4, max_time=30_000 * TAU)
        s = run.scalars
        # every new packet is delivered, waits to be sent again, or is the one packet on the air
        undecided = s["messages"] - s["packets_delivered"] - s["packets_waiting"]
        assert undecided in (0, 1)
        # every transmission was delivered, lost, or is that one packet
        assert s["packets_sent"] - s["packets_delivered"] - s["packets_lost"] == undecided
        assert run.stop_reason == ("size-limit" if s["packets_waiting"] > MAX_BACKLOG else "time-limit")
        # the recorded series add up to the totals (steps of 1000 packet durations)
        steps = np.diff(run.t) / TAU
        assert round(float(run.series[run_series(run, "utilization")][1:] @ steps)) == s["packets_delivered"]
        assert round(float(run.series[run_series(run, "traffic")][1:] @ steps)) == s["packets_sent"]


def run_series(run: object, word: str) -> str:
    return next(name for name in run.series if word in name)  # type: ignore[attr-defined]


def test_poisson_stream_delivers_the_share_exp_minus_2g() -> None:
    """With a retransmission delay far beyond the end of the run no repeat ever
    comes back, so the packets on the channel are a Poisson stream of rate G
    per packet duration.  A packet of such a stream is undisturbed when no
    other starts within one duration before or after it: probability
    exp(-2G), exactly (the step of the source that leads to its Eq. 1)."""
    for load in (0.1, 0.3):
        ens = unde.ensemble("PM-281", None, _params(load, 1e12), n=24, seed=6, max_time=100_000 * TAU)
        share = ens.scalars["packets_delivered"] / ens.scalars["packets_sent"]
        se = float(share.std(ddof=1) / math.sqrt(share.size))
        exact = math.exp(-2.0 * load)
        assert abs(float(share.mean()) - exact) < 5.0 * se, (load, share.mean(), exact, se)
        assert se < 0.003
        # and the traffic is the offered load: nothing is repeated
        assert np.all(ens.scalars["packets_sent"] == ens.scalars["messages"])


@pytest.mark.parametrize("load", [0.05, 0.10, 0.15])
def test_utilization_follows_equation_2(load: float) -> None:
    """Eq. (2): utilization = traffic x exp(-2 traffic).  The source derives
    it by treating all packet starts as a Poisson stream, 'reasonably close'
    when 'the retransmission delay is large compared to tau', and reports
    excellent agreement of two simulations 'for values of the channel
    utilization less than 0.15'.

    Measured here, eight runs of 2 million packet durations each: with delays
    up to 1000 durations the utilization is 0.0 to 0.2 per cent below Eq. (2)
    (standard error of the mean 0.04 per cent); with delays up to 200
    durations 0.1, 0.4 and 1.3 per cent below.  The bound of 0.5 per cent is
    the first of these plus five standard errors."""
    ens = unde.ensemble("PM-281", None, _params(load, 1000.0), n=8, seed=3, max_time=2e6 * TAU)
    assert np.all(ens.scalars["packets_waiting"] < 500)
    traffic, utilization = ens.scalars["traffic"], ens.scalars["utilization"]
    formula = traffic * np.exp(-2.0 * traffic)
    deviation = utilization / formula - 1.0
    se = float(deviation.std(ddof=1) / math.sqrt(deviation.size))
    assert se < 0.001
    assert abs(float(deviation.mean())) < 0.005, (load, deviation.mean(), se)
    # everything offered is carried, and the traffic is the smaller root of Eq. (2)
    assert abs(float(utilization.mean()) / load - 1.0) < 0.005
    assert abs(float(traffic.mean()) / an.aloha_traffic(load) - 1.0) < 0.01
    # with shorter delays repeats meet each other again more often and Eq. (2) is less exact
    # (the source's condition 'large compared to tau'); visible above the noise from 0.10 on
    if load >= 0.10:
        short = unde.ensemble("PM-281", None, _params(load, 200.0), n=8, seed=3, max_time=2e6 * TAU)
        g = short.scalars["traffic"]
        worse = short.scalars["utilization"] / (g * np.exp(-2.0 * g)) - 1.0
        se_both = math.hypot(se, float(worse.std(ddof=1) / math.sqrt(worse.size)))
        assert float(worse.mean()) < float(deviation.mean()) - 3.0 * se_both
        assert abs(float(worse.mean())) < 0.02


def test_channel_collapses_above_one_over_2e() -> None:
    """'The traffic on the channel becomes unstable at r tau = 1/2e and the
    average number of retransmissions becomes unbounded.'"""
    capacity = an.aloha_capacity()
    for load in (0.2, 0.3):
        assert load > capacity
        ens = unde.ensemble("PM-281", None, _params(load, 1000.0), n=6, seed=9, max_time=2e6 * TAU)
        # the backlog passes every bound: all runs end at the size limit
        assert np.all(ens.scalars["packets_waiting"] > MAX_BACKLOG)
        # by then the channel carries next to nothing and every delivery costs many transmissions
        assert np.all(ens.scalars["late_utilization"] < 0.5 * capacity)
        assert np.all(ens.scalars["sent_per_delivered"] > 20.0)
        # no stretch of the run carried more than the capacity allows, apart from noise:
        # 1000 packet durations at utilization 0.184 hold 184 packets, standard deviation about 14
    run = unde.simulate("PM-281", None, _params(0.3, 1000.0), seed=9, max_time=2e6 * TAU)
    assert run.stop_reason == "size-limit"
    assert float(run.series[run_series(run, "utilization")].max()) < capacity + 5 * 0.014
    # just below the capacity the channel still carries the load for a long time
    under = unde.simulate("PM-281", None, _params(0.17, 1000.0), seed=9, max_time=5e5 * TAU)
    assert under.stop_reason == "time-limit" and abs(under.scalars["utilization"] - 0.17) < 0.003


def test_numbers_printed_in_the_source() -> None:
    # 'the channel utilization reaches a maximum value of 1/2e = 0.186.  For this value of r tau
    # the channel traffic is equal to 0.5.'  1/(2e) is 0.1839; the printed 0.186 is a misprint
    # (the source's own k_max below needs 0.1839).
    assert an.aloha_capacity() == pytest.approx(1.0 / (2.0 * math.e))
    assert round(an.aloha_capacity(), 3) == 0.184
    assert an.aloha_utilization(0.5) == pytest.approx(an.aloha_capacity())
    grid = np.linspace(0.0, 3.0, 3001)
    assert grid[np.argmax(grid * np.exp(-2.0 * grid))] == pytest.approx(0.5)
    # Eq. (3): with lambda = 1/60 per second and tau = 34 milliseconds, k_max = 324
    # (324.6: the largest whole number of users below the capacity)
    assert math.floor(an.aloha_max_users(1.0 / 60.0, 0.034)) == 324
    assert math.floor(0.186 * 60.0 / 0.034) == 328    # what the printed 0.186 would give instead
    # the defaults of the model are the source's numbers
    spec = unde.models.get("PM-281")
    assert spec.param("packet_duration").default == 0.034
    assert spec.param("message_rate").default == pytest.approx(1.0 / 60.0)
    assert an.aloha_traffic(0.0) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="above"):
        an.aloha_traffic(0.19)
