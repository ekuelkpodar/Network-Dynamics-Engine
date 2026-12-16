"""Shared helpers for the test suite.

Statistical tests use fixed seeds, so they are deterministic.  Tolerances are
stated where they are used: ``Z`` standard errors for means, ``P_MIN`` for
goodness-of-fit p-values.  They were fixed before the tests were first run.
"""

from __future__ import annotations

import numpy as np
import pytest

#: a sample mean must lie within this many standard errors of the exact value
Z = 4.0
#: a chi-square or KS goodness-of-fit test must not reject at this level
P_MIN = 1e-3


def sem(x: np.ndarray) -> float:
    x = np.asarray(x, np.float64)
    return float(x.std(ddof=1) / np.sqrt(x.size))


def chi_square_p(observed: np.ndarray, expected_prob: np.ndarray, min_expected: float = 5.0) -> float:
    """p-value of a chi-square goodness-of-fit test, pooling cells whose
    expected count is below ``min_expected`` into one."""
    from scipy.stats import chisquare

    observed = np.asarray(observed, np.float64)
    expected = np.asarray(expected_prob, np.float64) * observed.sum()
    small = expected < min_expected
    obs = np.append(observed[~small], observed[small].sum())
    exp = np.append(expected[~small], expected[small].sum())
    if exp[-1] == 0:
        assert obs[-1] == 0, "outcomes observed that the exact distribution forbids"
        obs, exp = obs[:-1], exp[:-1]
    return float(chisquare(obs, exp * obs.sum() / exp.sum()).pvalue)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip tests marked ``pysr`` (USDE; they need PySR and Julia) unless ``-m pysr`` selects them.

    This hook lives here, not in ``tests/usde/conftest.py``: a second ``conftest`` module
    would shadow this one for the UNDE tests that ``from conftest import ...``.
    """
    selected = config.getoption("-m") or ""
    if "pysr" in selected and "not pysr" not in selected:
        return
    skip = pytest.mark.skip(reason="needs PySR and Julia; run with -m pysr")
    for item in items:
        if "pysr" in item.keywords:
            item.add_marker(skip)
