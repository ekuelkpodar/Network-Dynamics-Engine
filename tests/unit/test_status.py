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
