"""Build data/expansion/wolfram_crosswalk.csv from the review workbook.

    uv run python scripts/build_wolfram_crosswalk.py UNDE_Wolfram_Crosswalk.xlsx

The workbook's ``Resources`` sheet is read as data only (titles, descriptions, URLs and the
review decision). Nothing is downloaded and no notebook is executed. The implementation and
state columns come from ``PACKAGES`` below, which is the single place to update when a work
package changes state. ``correspondence`` stays ``unresolved`` for every example until its
source page has been reviewed against the implemented benchmark.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import openpyxl

OUT = Path(__file__).resolve().parents[1] / "data" / "expansion" / "wolfram_crosswalk.csv"

# package -> (implementation, tests, state)
PACKAGES: dict[str, tuple[str, str, str]] = {
    "A1": ("usde.evaluation.generators", "tests/usde/test_usde_evaluation.py", "implemented-and-tested"),
    "A2": ("unde.toolkit.topology", "tests/toolkit/test_tk_topology.py", "implemented-and-tested"),
    "A3": ("unde.toolkit.walks", "tests/toolkit/test_tk_walks_coverage.py", "implemented-and-tested"),
    "A4": ("unde.toolkit.coverage", "tests/toolkit/test_tk_walks_coverage.py", "implemented-and-tested"),
    "A5": ("usde.evaluation.recovery", "tests/usde/test_usde_evaluation.py", "implemented-and-tested"),
    "B1": ("unde.toolkit.markov", "tests/toolkit/test_tk_markov_reliability.py", "implemented-and-tested"),
    "B2": ("unde.toolkit.reliability", "tests/toolkit/test_tk_markov_reliability.py", "implemented-and-tested"),
    "B3": ("unde.toolkit.arrivals", "tests/toolkit/test_tk_arrivals_stockflow.py", "implemented-and-tested"),
    "B4": ("usde.evaluation.uncertainty", "tests/usde/test_usde_evaluation.py", "implemented-and-tested"),
    "B5": ("usde.evaluation.temporal", "tests/usde/test_usde_evaluation.py", "implemented-and-tested"),
    "C1": ("unde.toolkit.stockflow", "tests/toolkit/test_tk_arrivals_stockflow.py", "implemented-and-tested"),
    "C2": ("unde.toolkit.events", "tests/toolkit/test_tk_arrivals_stockflow.py", "implemented-and-tested"),
    "C3": ("unde.toolkit.transport", "tests/toolkit/test_tk_arrivals_stockflow.py", "implemented-and-tested"),
    "C4": ("usde.evaluation.observation", "tests/usde/test_usde_evaluation.py", "implemented-and-tested"),
    "C5": ("usde.evaluation.spatial_events", "tests/usde/test_usde_evaluation.py", "implemented-and-tested"),
    "C6": ("unde.toolkit.decisions", "tests/toolkit/test_tk_arrivals_stockflow.py", "implemented-and-tested"),
    "D1": ("", "", "blocked-pending-source-review"),
    "D2": ("", "", "blocked-pending-source-review"),
    "D3": ("", "", "blocked-pending-source-review"),
}

COLUMNS = ["w_id", "title", "url", "discipline", "phase", "evidence_level", "package", "existing_method",
           "proposed_delta", "validation_oracle", "implementation", "tests", "state", "correspondence",
           "description"]


def main(path: str) -> None:
    wb = openpyxl.load_workbook(path, read_only=True)
    checks = {r[0]: r[6] for r in list(wb["Packages"].iter_rows(values_only=True))[3:] if r and r[0]}
    rows = []
    for r in list(wb["Resources"].iter_rows(values_only=True))[3:]:
        if not r or not r[0]:
            continue
        wid, title, disc, phase, pkg, nearest, reason, evidence, desc, url = r[:10]
        pkg = "" if pkg in (None, "—") else str(pkg)
        impl, tests, state = PACKAGES.get(pkg, ("", "", "parked"))
        rows.append({"w_id": wid, "title": title, "url": url, "discipline": disc, "phase": phase,
                     "evidence_level": evidence, "package": pkg, "existing_method": nearest,
                     "proposed_delta": reason, "validation_oracle": checks.get(pkg, ""),
                     "implementation": impl, "tests": tests, "state": state,
                     "correspondence": "unresolved" if pkg else "not-applicable",
                     "description": desc or ""})
    ids = [r["w_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate W identifiers in the workbook")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
