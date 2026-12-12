"""How verification outcomes are read from a pytest report."""

from __future__ import annotations

from pathlib import Path

from unde.status import read_junit

REPORT = """<?xml version="1.0"?>
<testsuites><testsuite name="pytest">
<testcase classname="tests.verification.test_x" name="test_plain"/>
<testcase classname="tests.verification.test_x" name="test_all_pass[a]"/>
<testcase classname="tests.verification.test_x" name="test_all_pass[b]"/>
<testcase classname="tests.verification.test_x" name="test_one_fails[a]"/>
<testcase classname="tests.verification.test_x" name="test_one_fails[b]"><failure message="no"/></testcase>
<testcase classname="tests.verification.test_x" name="test_one_skipped[a]"/>
<testcase classname="tests.verification.test_x" name="test_one_skipped[b]"><skipped message="no"/></testcase>
</testsuite></testsuites>
"""


def test_parametrised_test_passes_only_if_every_case_passed(tmp_path: Path) -> None:
    path = tmp_path / "junit.xml"
    path.write_text(REPORT)
    out = read_junit(path)
    f = "tests/verification/test_x.py::"
    assert out[f + "test_plain"] == "passed"
    assert out[f + "test_all_pass"] == "passed" and out[f + "test_all_pass[a]"] == "passed"
    assert out[f + "test_one_fails"] == "failed" and out[f + "test_one_fails[a]"] == "passed"
    assert out[f + "test_one_skipped"] == "skipped"
    assert f + "test_missing" not in out


def test_every_unstarted_model_has_a_reason() -> None:
    from unde.status import model_states, render, stored_outcomes

    states = model_states(stored_outcomes())
    waiting = {k: note for k, (state, note) in states.items() if state == "not started"}
    assert all(note.strip() for note in waiting.values())
    text = render(stored_outcomes())
    assert "## Not started: why" in text
    assert all(f"| {k} |" in text.split("## Not started: why")[1] for k in waiting)


def test_source_access_classes() -> None:
    from unde import triage

    assert triage.source_access(None)[0] == "unknown"
    assert triage.source_access("see the survey")[0] == "unknown"
    assert triage.source_access("https://doi.org/10.48550/arXiv.2507.11521")[0] == "open"
    assert triage.source_access("https://doi.org/10.0000/not-a-real-doi")[0] == "unknown"
    text = triage.reason("PM-188", "E13", None, engine_has_models=False)
    assert "second engine" in text and "E13" in text


def test_catalogue_has_no_duplicates_and_every_engine_is_registered() -> None:
    from unde import models
    from unde.engines import ENGINES, engine_for
    from unde.models.catalogue import BLOCKED

    ids = [s.id for s in models.SPECS]
    assert len(ids) == len(set(ids))
    assert not set(ids) & set(BLOCKED)
    for spec in models.SPECS:
        assert spec.engine in ENGINES
        assert engine_for(spec.engine, spec.rule_for(None)) is not None
        assert spec.verification, f"{spec.id} lists no verification test"


def test_model_pages_list_every_implemented_model() -> None:
    """docs/models.md is generated (scripts/build_model_pages.py); this fails when it is stale."""
    from pathlib import Path

    from unde import models

    text = (Path(__file__).resolve().parents[2] / "docs" / "models.md").read_text()
    missing = [s.id for s in models.SPECS if f"{s.id}" not in text]
    assert not missing, f"run scripts/build_model_pages.py: missing {missing}"
    assert f"{len(models.SPECS)} of the registry" in text
