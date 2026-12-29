"""PM-335, combinatorial technology evolution.

Checked against W. B. Arthur and W. Polak, 'The evolution of technology
within a simple computer model' (Santa Fe Institute working paper
2004-12-042, the text published in Complexity 11(5) (2006) 23-31), at
reduced length (the paper runs 250,000 to 1,000,000 steps): the needs of
Table 1; simple needs are met early, and many-input versions follow soon
after the two-input ones (The Build-Out of Technologies); the standing
reserve only grows while the active repertoire falls at times (Fig. 4);
with the adder needs, adders of more bits are built from fewer-bit ones;
without the full-adder need no 2-bit adder appears; replacements set off
avalanches of collapse, mostly small (Fig. 8).
"""

from __future__ import annotations

from functools import cache

import numpy as np

from unde import simulate
from unde.engines.e12_technology import make_need, need_names
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-335")
SIMPLE = ("not", "imply", "2-way-or")


@cache
def _run(variant: str | None, seed: int, steps: int) -> tuple[dict, np.ndarray]:
    r = simulate(MODEL, None, {}, seed=seed, variant=variant, max_time=steps)
    names = ("standing reserve", "active repertoire", "cumulative replacements",
             "satisfied needs")
    return r.scalars, np.column_stack([np.asarray(r.series[n]) for n in names])


def _bits(need: str) -> int:
    return int(need.split("-")[0]) if need.endswith("bit-adder") else 0


def test_needs_truth_tables() -> None:
    """Table 1: 87 needs for 2 <= n <= 15, 1 <= k <= 8 and 2 <= m <= 7; inputs and
    outputs as listed, multi-bit inputs interleaved with the low-order bit first."""
    names = need_names("all")
    assert len(names) == 87 and len(set(names)) == 87
    shapes = {s: (make_need(s).n_in, len(make_need(s).outputs)) for s in names}
    assert shapes["not"] == (1, 1) and shapes["imply"] == (2, 1)
    assert shapes["15-way-and"] == (15, 1) and shapes["7-bitwise-xor"] == (14, 7)
    assert shapes["full-adder"] == (3, 2) and shapes["8-bit-adder"] == (16, 9)
    assert shapes["8-bit-equal"] == (16, 1) and shapes["8-bit-less"] == (16, 1)
    assert need_names("adders") == ["not", "imply", "2-way-or", "2-way-xor", "full-adder",
                                    *(f"{k}-bit-adder" for k in range(1, 9))]
    assert "full-adder" not in need_names("adders_no_full")
    # imply: x -> y is false only for x = 1, y = 0 (row 1)
    assert make_need("imply").outputs[0].tolist() == [True, False, True, True]
    # 2-bit adder, row r holds a0 b0 a1 b1 in bits 0..3: 3 + 2 = 5 (a = 11, b = 10)
    add = make_need("2-bit-adder")
    r = (1 << 0) | (1 << 2) | (1 << 3)  # a0 = 1, b0 = 0, a1 = 1, b1 = 1
    assert [int(o[r]) for o in add.outputs] == [1, 0, 1]
    less = make_need("2-bit-less").outputs[0]
    assert less[(1 << 1)] and not less[(1 << 0)]  # 0 < 1, 1 < 0 is false
    fa = make_need("full-adder")
    assert [int(fa.outputs[0][7]), int(fa.outputs[1][7])] == [1, 1]


def test_simple_needs_met_first() -> None:
    """Early in the experiment simple goals are fulfilled (Fig. 1); once the 2-way or
    is there the many-input ors follow in short order (The Build-Out of
    Technologies)."""
    for seed in range(1, 5):
        at = _run("adders", seed, 3000)[0]["satisfied_at"]
        assert set(SIMPLE) <= set(at)
        later = [t for s, t in at.items() if _bits(s) >= 2 or s == "full-adder"]
        assert max(at[s] for s in SIMPLE) < min(later, default=3001)
    sc, _ = _run(None, 1, 3000)
    at = sc["satisfied_at"]
    assert set(SIMPLE) <= set(at)
    ors = [at[f"{n}-way-or"] for n in range(3, 16) if f"{n}-way-or" in at]
    assert len(ors) >= 10 and max(ors) - at["2-way-or"] < 2000
    assert not any(s.endswith("bit-adder") and _bits(s) >= 2 for s in at)


def test_standing_reserve_and_active_repertoire() -> None:
    """Fig. 4: the standing reserve grows monotonically, the active repertoire does
    not (new inventions replace old ones), and replacements keep accumulating."""
    for variant, seed in ((None, 1), ("adders", 2)):
        _, series = _run(variant, seed, 3000 if variant is None else 15000)
        reserve, active, replaced, met = series.T
        assert np.all(np.diff(reserve) >= 0) and np.all(np.diff(replaced) >= 0)
        assert np.all(np.diff(met) >= 0)
        assert np.any(np.diff(active) < 0)
        assert active[-1] < reserve[-1] and replaced[-1] > 100


def test_adder_needs_bootstrap() -> None:
    """The streamlined adder needs: the half adder (1-bit adder) and full adder come
    first and adders of more bits follow in order of size, built from them; the paper
    reports an 8-bit adder within 64,000 steps (here 69,000 to 81,000 steps for seeds 2
    and 3; not run in the test)."""
    for seed in (2, 3):
        sc, _ = _run("adders", seed, 15000)
        at = sc["satisfied_at"]
        assert {"1-bit-adder", "full-adder", "2-bit-adder"} <= set(at)
        adders = sorted((_bits(s), t) for s, t in at.items() if _bits(s))
        assert [t for _, t in adders] == sorted(t for _, t in adders)
        assert at["1-bit-adder"] < at["2-bit-adder"] and at["2-way-xor"] < at["1-bit-adder"]


def test_no_two_bit_adder_without_full_adder() -> None:
    """Without the full-adder need not even a 2-bit adder was found in a million steps;
    here, in 15,000 steps where the same seeds with the full adder reach it."""
    for seed in (2, 3):
        assert "2-bit-adder" in _run("adders", seed, 15000)[0]["satisfied_at"]
        sc, _ = _run("adders_no_full", seed, 15000)
        assert "1-bit-adder" in sc["satisfied_at"]
        assert not any(_bits(s) >= 2 for s in sc["satisfied_at"])


def test_avalanches_of_collapse() -> None:
    """Fig. 8: a replaced technology can leave others with no use, which drop out in
    turn; the sizes of these avalanches fall off steeply, with a few large ones."""
    sizes = np.concatenate([_run("adders", s, 15000)[0]["avalanches"] for s in (2, 3)])
    counts = np.bincount(sizes.astype(int))
    assert counts[1] > counts[2] > counts[3] > counts[4]
    assert counts[1] > 0.4 * len(sizes)
    assert sizes.max() >= 8
