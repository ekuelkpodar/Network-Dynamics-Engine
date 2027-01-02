"""``unde lab`` commands."""

from typer.testing import CliRunner

from unde.cli import app

runner = CliRunner()


def test_lab_list_and_compare():
    r = runner.invoke(app, ["lab", "list"])
    assert r.exit_code == 0 and "A2" in r.output and "C5" in r.output
    r = runner.invoke(app, ["lab", "compare", "--capacity2", "90"])
    assert r.exit_code == 0 and "transfers-6h-fixed" in r.output and "600.000" in r.output


def test_lab_freight_export_and_rerun(tmp_path):
    out = tmp_path / "run.json"
    r = runner.invoke(app, ["lab", "freight", "--policy", "no-transfers", "-o", str(out)])
    assert r.exit_code == 0 and "1020.000" in r.output
    r = runner.invoke(app, ["lab", "rerun", str(out)])
    assert r.exit_code == 0 and "identical" in r.output


def test_lab_freight_rejects_bad_input():
    assert runner.invoke(app, ["lab", "freight", "--dt", "0.7"]).exit_code == 2
    assert runner.invoke(app, ["lab", "freight", "--policy", "teleport"]).exit_code == 2
