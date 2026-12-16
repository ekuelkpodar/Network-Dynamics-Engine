"""Shared settings for the USDE tests.

Tests marked ``pysr`` need PySR and a working Julia installation. They are skipped
unless selected explicitly with ``-m pysr`` (see docs/SYMBOLIC_REGRESSION.md).
"""

from __future__ import annotations

import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    selected = config.getoption("-m") or ""
    if "pysr" in selected and "not pysr" not in selected:
        return
    skip = pytest.mark.skip(reason="needs PySR and Julia; run with -m pysr")
    for item in items:
        if "pysr" in item.keywords:
            item.add_marker(skip)
