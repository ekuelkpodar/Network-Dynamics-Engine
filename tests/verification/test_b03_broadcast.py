"""Verification of PM-456 Broadcast storm (broadcast-storm rule of engine
E1).

Source: S.-Y. Ni, Y.-C. Tseng, Y.-S. Chen, J.-P. Sheu, 'The broadcast storm
problem in a mobile ad hoc network', Proc. MobiCom '99, 151-162 (1999).
Lengths are in transmission radii (the source's unit of 500 m).
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np

from unde import simulate
from unde.analytic_broadcast import bs_contention_free, bs_distance_for_coverage, bs_eac, bs_eac1


@cache
def _run(variant: str | None, size: float, **kw: Any) -> dict[str, Any]:
    return simulate("PM-456", None, seed=1, variant=variant, L=size, max_steps=100, **kw).scalars


def test_expected_additional_coverage() -> None:
    """Section 2.2.1 and Fig. 3: a rebroadcast adds on average 41% of new
    area, a host that heard two copies about 19%, and after more than four
    copies under 5%; the distance threshold matched to EAC(2) = 0.187 is
    147 m for a 500 m radius."""
    assert abs(bs_eac1() - 0.41) < 0.005
    eac = [bs_eac(k, 400, 1000) for k in range(1, 7)]
    assert abs(eac[0] - 0.41) < 0.02 and 0.18 < eac[1] < 0.21
    assert np.all(np.diff(eac) < 0) and eac[4] < 0.05
    assert abs(500 * bs_distance_for_coverage(0.187) - 147) < 1


def test_contention_grows_with_the_number_of_receivers() -> None:
    """Section 2.2.2 and Fig. 4: two receivers contend with probability about
    59%; with six or more receivers, the chance that all of them contend is
    over 0.8; n - 1 contention-free hosts are impossible."""
    cf2 = bs_contention_free(2, 4000)
    assert abs(cf2[0] - 0.59) < 0.03 and cf2[1] == 0
    for n in (6, 8):
        cf = bs_contention_free(n, 3000)
        assert cf[0] > 0.8 and cf[n - 1] == 0 and cf[1] > cf[2]


def test_flooding_and_probabilistic_scheme() -> None:
    """Fig. 7: flooding (P = 1) reaches everyone and saves nothing; the
    probabilistic scheme saves about 1 - P of the rebroadcasts, and a small
    P reaches enough hosts only in dense maps.  An 11 x 11 map of 100 hosts
    gives about 2.4 neighbours per host (Section 4)."""
    for size in (1, 5, 11):
        fl = _run("flooding", size)
        assert fl["reachability"] == 1.0 and fl["saved_rebroadcast"] == 0.0
    for p in (0.3, 0.7):
        assert abs(_run("probabilistic", 3, P=p)["saved_rebroadcast"] - (1 - p)) < 0.05
    assert _run("probabilistic", 1, P=0.3)["reachability"] > 0.99
    assert _run("probabilistic", 7, P=0.3)["reachability"] < 0.5
    assert abs(_run("flooding", 11)["mean_neighbours"] - 2.4) < 0.15


def test_counter_scheme_saves_more_in_dense_maps() -> None:
    """Fig. 8: with C = 3 the counter scheme reaches about as many hosts as
    flooding in dense maps while saving much (the source: 27-67% in maps up
    to 5 x 5), and saves less in sparse maps (8-20%); with C = 6 an 11 x 11
    map saves little.  The distance scheme with D matched to C = 2 saves
    fewer rebroadcasts than the counter scheme with C = 2."""
    dense = [_run(None, s) for s in (1, 3, 5)]
    sparse = [_run(None, s) for s in (7, 9, 11)]
    assert all(r["reachability"] > 0.98 and r["saved_rebroadcast"] > 0.27 for r in dense)
    assert max(r["saved_rebroadcast"] for r in sparse) < min(r["saved_rebroadcast"] for r in dense)
    assert _run(None, 11, C=6)["saved_rebroadcast"] < 0.05
    for s in (1, 3, 5, 7, 9, 11):
        assert _run("distance", s)["saved_rebroadcast"] < _run(None, s, C=2)["saved_rebroadcast"]


def test_location_scheme_keeps_reachability_with_savings() -> None:
    """Fig. 10: the location scheme, using the exact additional coverage,
    keeps reachability high in every map while still saving rebroadcasts,
    more than the distance scheme at the matched threshold; broadcasts in
    dense maps take longer under flooding than with the scheme."""
    for s in (1, 3, 5, 7, 9, 11):
        loc = _run("location", s)
        assert loc["reachability"] > 0.88 and loc["saved_rebroadcast"] > 0.1
        assert loc["saved_rebroadcast"] > _run("distance", s)["saved_rebroadcast"]
    assert _run("flooding", 1)["latency"] > 5 * _run("location", 1)["latency"]
