"""PM-520, deflection (hot-potato) routing with handover-number learning.

Checked against P. Baran, 'On distributed communications networks', RAND
P-2626 (1962), the text published as IEEE Trans. Commun. Syst. 12 (1964)
1-9, pp. 27-37.  The source reports its simulation of a 7 x 7 array only in
words, so the checks are the statements it makes: perfect learning fills the
handover table with path lengths and the lowest entry is the shortest path
(p. 33); blank tables are learned within half a second of simulated time and
the measured path length compares very favourably with the shortest one
(p. 34); loadings of about 50 per cent of link capacity are carried without
undue growth of path length (p. 34); under overload local input is choked,
there is no instability and all accepted traffic is delivered (pp. 34-35);
forgetting lets the tables follow a station that moves while perfect
learning cannot (pp. 35-37, Fig. 12).  The tie-breaking rule and the
redundancy level are the other parameters of the registry entry.
"""

from __future__ import annotations

import itertools

import numpy as np

from unde import simulate
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-520")


def _sims(seeds: range, variant: str | None = None, **params: float) -> list[dict]:
    out = []
    for seed in seeds:
        r = simulate(MODEL, None, params, seed=seed, variant=variant)
        assert r.stop_reason == "absorbed"
        out.append(r.scalars)
    return out


def _mean(rows: list[dict], key: str) -> float:
    return float(np.mean([r[key] for r in rows]))


def test_perfect_learning_fills_tables_with_path_lengths() -> None:
    """p. 33: keeping the lowest handover number seen "will shake down the table to indicate
    the path length to each of the stations over each of the links", and the link with the
    lowest entry "is the shortest path".  No entry can fall below the true path length plus
    one, most known entries equal it, and the lowest entry points along a shortest path for
    every station and destination."""
    for load in (0.05, 0.25, 0.5):
        for s in _sims(range(2), load=load):
            assert s["table_below_bound_share"] == 0.0
            assert s["table_exact_share"] > 0.75
            assert s["best_link_shortest_share"] == 1.0
    heavy = _sims(range(1), load=0.5)[0]
    assert heavy["table_known_share"] > 0.9  # busy traffic explores nearly every entry


def test_blank_tables_learn_quickly_and_route_near_shortest() -> None:
    """p. 34: from completely blank tables, "within 1/2 second of simulated real world time,
    the network had learned the locations of all connected stations", and the mean path
    length "compared very favorably to the absolute shortest possible".  One slot is one
    1024-bit block at 1.5 million bits per second (pp. 25-26), so half a second is about
    730 slots."""
    for load in (0.1, 0.25, 0.5):
        for s in _sims(range(3), load=load, warmup=1500.0):
            assert s["learned_at_seconds"] <= 0.5
            assert s["best_link_shortest_share"] == 1.0
    light = _sims(range(3), load=0.1)
    assert _mean(light, "stretch") < 1.05
    assert abs(_mean(light, "mean_path_length") - _mean(light, "mean_shortest_path")) < 0.15


def test_half_load_without_undue_path_growth() -> None:
    """p. 34: "network loadings on the order of 50 per cent of link capacity could be
    inserted without undue increase of path length".  At half load on the 7 x 7 array with
    eight links per station, every block is accepted with almost no wait at the input,
    nothing is lost, and paths grow by well under half."""
    rows = _sims(range(3), load=0.5)
    assert _mean(rows, "stretch") < 1.5
    assert min(r["acceptance_ratio"] for r in rows) > 0.99
    assert _mean(rows, "mean_input_wait") < 1.0
    assert sum(r["lost"] for r in rows) == 0


def test_load_turns_into_longer_paths() -> None:
    """The mechanism of the registry entry: with no transit storage a block whose preferred
    link is busy takes the next best free link (p. 33), so more load means more
    deflections and longer paths, while the shortest paths of the same traffic do not
    change."""
    loads = (0.05, 0.25, 0.5, 0.75)
    stretch = [_mean(_sims(range(2), load=x), "stretch") for x in loads]
    assert all(a < b for a, b in itertools.pairwise(stretch))
    assert stretch[0] < 1.03 and stretch[-1] > 1.6
    short = [_mean(_sims(range(2), load=x), "mean_shortest_path") for x in loads]
    assert max(short) - min(short) < 0.05


def test_overload_chokes_input_without_instability_or_loss() -> None:
    """pp. 34-35: busy spots restrain local input "while the potential traffic jams clear";
    "no signs of instability under overload" were noted and the network "guarantees"
    delivery of all traffic it has accepted.  Above capacity the input stores fill
    (acceptance below one) but no block in the network is lost, the blocks in flight never
    exceed one per link direction, and throughput stays at its saturation level instead of
    collapsing."""
    kw = {"slots": 1500.0, "warmup": 500.0}
    sat = _sims(range(2), load=1.0, **kw)
    over = _sims(range(2), load=1.5, **kw)
    for s in sat + over:
        assert s["lost"] == 0
        assert s["acceptance_ratio"] < 0.8
        assert s["in_flight"] <= 2 * s["links"]
        assert s["link_utilisation"] > 0.95
    t_sat = _mean(sat, "throughput_per_station")
    t_over = _mean(over, "throughput_per_station")
    assert t_over > 0.95 * t_sat
    assert _mean(over, "acceptance_ratio") < _mean(sat, "acceptance_ratio")


def test_forgetting_relearns_after_damage() -> None:
    """pp. 35-37 and Fig. 12: with perfect learning "if some links had failed, our table
    would not have responded to the change"; adding a fraction of positive differences
    (forgetting) lets the network relearn, for instance when a station moves.  Two stations
    in opposite corners trade places at slot 2000.  Under perfect learning entries below the
    new true path lengths remain for good and blocks to the moved stations keep being lost
    at the same rate; with forgetting the stale entries shrink and the losses fall over
    time."""
    kw = {"load": 0.3, "move_at": 2000.0, "slots": 12_000.0, "warmup": 8000.0,
          "max_hops": 30.0, "report": 1000.0}
    perfect, forget = [], []
    early_p, late_p, early_f, late_f = [], [], [], []
    for seed in range(3):
        rp = simulate(MODEL, None, kw, seed=seed)
        rf = simulate(MODEL, None, kw, seed=seed, variant="forgetting")
        perfect.append(rp.scalars)
        forget.append(rf.scalars)
        lp = np.asarray(rp.series["lost per slot"])
        lf = np.asarray(rf.series["lost per slot"])
        early_p.append(lp[3:6].mean())  # slots 2000-5000
        late_p.append(lp[-3:].mean())  # slots 9000-12000
        early_f.append(lf[3:6].mean())
        late_f.append(lf[-3:].mean())
    assert min(r["table_below_bound_share"] for r in perfect) > 0.01
    assert _mean(forget, "table_below_bound_share") < 0.6 * _mean(perfect, "table_below_bound_share")
    assert abs(np.mean(late_p) - np.mean(early_p)) < 0.1 * np.mean(early_p)
    assert np.mean(late_f) < 0.8 * np.mean(early_f)
    assert _mean(forget, "lost") < 0.85 * _mean(perfect, "lost")
    # without a move hardly any block reaches the hop limit under either rule
    for v in (None, "forgetting"):
        rows = _sims(range(2), variant=v, load=0.3, max_hops=30.0)
        assert sum(r["lost"] for r in rows) < 1e-4 * sum(r["delivered"] for r in rows)


def test_tie_breaking_rule_matters_for_blank_tables() -> None:
    """The tie-breaking rule of the registry entry.  With blank tables every link ties; at
    random the blocks spread and the network learns, while a fixed order sends them round
    the same links, so early paths are much longer.  Once the tables are learned ties are
    rare and the two rules carry busy traffic alike."""
    kw = {"slots": 1500.0, "warmup": 0.0}
    rnd = _sims(range(3), load=0.05, **kw)
    fix = _sims(range(3), variant="fixed_ties", load=0.05, **kw)
    assert _mean(fix, "stretch") > _mean(rnd, "stretch") + 0.3
    assert _mean(fix, "table_known_share") < _mean(rnd, "table_known_share")
    rnd = _sims(range(3), load=0.25, **kw)
    fix = _sims(range(3), variant="fixed_ties", load=0.25, **kw)
    assert abs(_mean(fix, "stretch") - _mean(rnd, "stretch")) < 0.05


def test_more_redundancy_shortens_paths_under_load() -> None:
    """Redundancy levels (pp. 10-11, 31): the grid (level 2), the grid with one diagonal
    (level 3, Fig. 12) and with both (level 4, the eight links of Fig. 11).  At the same
    offered share of capacity, extra links shorten the shortest paths and absorb
    deflections: at half load the grid saturates (input wait, long paths) while levels 3 and
    4 carry the traffic."""
    rows = {r: _sims(range(2), redundancy=float(r), load=0.5) for r in (2, 3, 4)}
    short = [_mean(rows[r], "mean_shortest_path") for r in (2, 3, 4)]
    assert short[0] > short[1] > short[2]
    assert _mean(rows[2], "stretch") > 1.8 and _mean(rows[2], "mean_input_wait") > 10
    for r in (3, 4):
        assert _mean(rows[r], "stretch") < 1.5 and _mean(rows[r], "mean_input_wait") < 1.0
