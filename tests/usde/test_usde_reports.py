"""Reports: all sections present, HTML escaped and script-free."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_usde_experiments import CSV, _cfg

from usde.discovery import catalogue as cat
from usde.experiments import ExperimentStore
from usde.reports import CANDIDATE_LABEL, render_html, render_json, render_markdown

SECTIONS = ["Objective", "Dataset", "Data quality", "Method", "Candidates", "Recommended equation",
            "Constants and residuals", "Held-out test", "Limitations", "Follow-up", "Reproducibility"]


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ExperimentStore:
    monkeypatch.setitem(cat._FACTORIES, "D01", "test_usde_experiments:FakeEngine")
    monkeypatch.setitem(cat._STATUS, "D01", ("experimental", "test engine"))
    s = ExperimentStore(tmp_path)
    s.datasets.import_bytes(CSV, "line.csv", name="line", dataset_id="line-data")
    return s


def test_usde_report_has_every_section_and_label(store: ExperimentStore) -> None:
    exp = store.execute(store.create(_cfg(), name="<script>alert(1)</script>").id)
    res = store.result(exp.id)
    md = render_markdown(exp, res)
    for s in SECTIONS:
        assert f"## {s}" in md
    assert CANDIDATE_LABEL in md and "$$ y = 2 x + 1 $$" in md
    assert render_json(exp, res)["label"] == CANDIDATE_LABEL


def test_usde_report_html_is_escaped_without_scripts(store: ExperimentStore) -> None:
    exp = store.execute(store.create(_cfg(), name="<script>alert(1)</script>").id)
    page = render_html(exp, store.result(exp.id))
    assert "<script" not in page.lower()
    assert "&lt;script&gt;" in page
    assert " on" + "error=" not in page.lower()


def test_usde_report_for_failed_experiment(store: ExperimentStore) -> None:
    exp = store.execute(store.create(_cfg("fail")).id)
    md = render_markdown(exp, None)
    assert "## Result" in md and "deliberate failure" in md
