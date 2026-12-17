"""D24 NPE through the optional sbi extra: toy posterior, determinism, and 'unavailable' without the extra."""

from __future__ import annotations

import numpy as np
import pytest

from usde.inference.likelihood_free import npe
from usde.inference.likelihood_free.abc import reference_table, summarise
from usde.inference.likelihood_free.priors import Marginal, Prior

PRIOR = Prior((Marginal("mu", -5.0, 5.0), Marginal("sigma", 0.2, 5.0, "log-uniform")))


def sim(theta: np.ndarray, seed: int) -> np.ndarray:
    x = np.random.default_rng(seed).normal(theta[0], theta[1], 30)
    return np.array([x.mean(), np.log(x.std())])


def test_usde_sbi_npe_unavailable_without_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name in ("sbi", "torch")
                        else real(name, *a))
    ok, why = npe.available()
    assert not ok and "uv sync --extra sbi" in why
    table = reference_table(sim, PRIOR, 50, seed=0)
    with pytest.raises(RuntimeError, match="not installed"):
        npe.train(table)


def test_usde_sbi_npe_recovers_a_toy_posterior_deterministically(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("sbi")
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    table = reference_table(sim, PRIOR, 4000, seed=0)
    fit = npe.train(table, seed=0, max_epochs=200)
    assert fit.info["n_train"] == 4000 and fit.info["threads"] == 1 and fit.info["package"].startswith("sbi")
    post = fit.infer(np.array([1.0, np.log(2.0)]), 2000, seed=1)
    s = summarise(post, PRIOR, 0)["parameters"]
    # exact: mu ~ 1 +- 2 / sqrt(30), sigma ~ 2
    assert s["mu"]["mean"] == pytest.approx(1.0, abs=0.25)
    assert s["mu"]["sd"] == pytest.approx(2.0 / np.sqrt(30.0), rel=0.4)
    assert s["sigma"]["median"] == pytest.approx(2.0, rel=0.15)
    again = npe.train(table, seed=0, max_epochs=200)
    x = np.array([1.0, np.log(2.0)])
    assert np.array_equal(again.sample(x, 20, seed=3), fit.sample(x, 20, seed=3))
    assert not np.array_equal(fit.sample(x, 20, seed=4), fit.sample(x, 20, seed=3))
    with pytest.raises(ValueError, match="not finite"):
        fit.sample(np.array([np.nan, 0.0]), 5, seed=0)
    assert not any(tmp_path.iterdir()), "training wrote files to the working directory"
