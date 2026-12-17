"""ABC random-forest second opinion of D16: reference table, cache, choice, posterior, missing scikit-learn."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from unde.substrates.generators import barabasi_albert, erdos_renyi
from usde.structure import abc_rf

NAMES = ["erdos_renyi", "barabasi_albert"]


def test_usde_abc_reference_table_is_deterministic_and_cached(tmp_path: Path) -> None:
    x1, y1, info1 = abc_rf.reference_table(NAMES, 80, 4.0, n_per_model=6, seed=1, cache_dir=tmp_path)
    assert info1["cached"] is False and x1.shape == (12, len(abc_rf.FEATURES)) and sorted(set(y1)) == [0, 1]
    x2, y2, info2 = abc_rf.reference_table(NAMES, 80, 4.0, n_per_model=6, seed=1, cache_dir=tmp_path)
    assert info2["cached"] is True and info2["key"] == info1["key"]
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(y1, y2)
    x3, _, _ = abc_rf.reference_table(NAMES, 80, 4.0, n_per_model=6, seed=1, cache_dir=None)
    np.testing.assert_array_equal(x1, x3)
    assert len(list(tmp_path.glob("*.npz"))) == 1


def test_usde_abc_damaged_or_altered_cache_is_rebuilt(tmp_path: Path) -> None:
    x1, _, _ = abc_rf.reference_table(NAMES, 60, 4.0, n_per_model=5, seed=0, cache_dir=tmp_path)
    (path,) = tmp_path.glob("*.npz")
    path.write_bytes(b"not an npz")
    x2, _, info2 = abc_rf.reference_table(NAMES, 60, 4.0, n_per_model=5, seed=0, cache_dir=tmp_path)
    assert info2["cached"] is False
    np.testing.assert_array_equal(x1, x2)
    # same file, arrays altered: the stored SHA-256 no longer matches
    with np.load(path, allow_pickle=False) as z:
        meta = str(z["meta"])
        x = np.asarray(z["x"]) + 1.0
        y = np.asarray(z["y"])
    with open(path, "wb") as f:
        np.savez(f, x=x, y=y, meta=np.array(meta))
    x3, _, info3 = abc_rf.reference_table(NAMES, 60, 4.0, n_per_model=5, seed=0, cache_dir=tmp_path)
    assert info3["cached"] is False
    np.testing.assert_array_equal(x1, x3)
    # a pickled object array is never loaded
    with open(path, "wb") as f:
        np.savez(f, x=np.array([object()], dtype=object), y=y, meta=np.array(meta))
    assert abc_rf.reference_table(NAMES, 60, 4.0, n_per_model=5, seed=0, cache_dir=tmp_path)[2]["cached"] is False


def test_usde_abc_second_opinion_on_clear_cases(tmp_path: Path) -> None:
    for g, truth in ((barabasi_albert(150, 3, seed=7), "barabasi_albert"), (erdos_renyi(150, 6, seed=7), "erdos_renyi")):
        out = abc_rf.second_opinion(g, NAMES, n_per_model=30, n_trees=100, seed=0, cache_dir=tmp_path)
        assert out["status"] == "ok" and out["choice"] == truth, out
        assert 0.0 <= out["posterior_probability"] <= 1.0 and 0.0 <= out["prior_error_rate"] <= 1.0
        assert sum(out["votes"].values()) == pytest.approx(1.0)
        assert out["reference"]["n"] == 150 and out["reference"]["mean_degree"] == 6.0
    again = abc_rf.second_opinion(g, NAMES, n_per_model=30, n_trees=100, seed=0, cache_dir=tmp_path)
    assert again["reference"]["cached"] is True
    assert {k: v for k, v in again.items() if k not in ("seconds", "reference")} == \
        {k: v for k, v in out.items() if k not in ("seconds", "reference")}


def test_usde_abc_unavailable_and_skipped() -> None:
    g = erdos_renyi(40, 4, seed=0)
    out = abc_rf.second_opinion(g, NAMES, available=lambda: (False, "scikit-learn is not installed"))
    assert out["status"] == "unavailable" and "scikit-learn" in out["reason"]
    assert abc_rf.second_opinion(g, ["erdos_renyi"])["status"] == "skipped"


def test_usde_abc_priors_cover_every_generator() -> None:
    rng = np.random.default_rng(0)
    from usde.structure.generators import GENERATORS, build_from_spec, check_spec

    assert set(abc_rf.PRIORS) == set(GENERATORS)
    for name in GENERATORS:
        for _ in range(5):
            spec = {"generator": name, "args": abc_rf.draw_spec(name, 60, 4.0, rng), "seed": 1}
            check_spec(spec)
            assert build_from_spec(spec).n_nodes > 0
    assert abc_rf.reference_point(erdos_renyi(510, 6, seed=0)) == (520, 6.0)
