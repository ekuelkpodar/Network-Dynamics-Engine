"""The machine-readable Wolfram crosswalk: complete, consistent and pointing at real code."""

import csv
import importlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "data" / "expansion" / "wolfram_crosswalk.csv"


def rows():
    with CSV.open() as fh:
        return list(csv.DictReader(fh))


def test_all_397_examples_with_unique_ids_and_urls():
    r = rows()
    assert len(r) == 397
    assert len({x["w_id"] for x in r}) == 397
    assert len({x["url"] for x in r}) == 397
    assert Counter(x["phase"] for x in r) == {"Park": 305, "Later": 46, "Next": 30, "First": 13, "Review": 3}
    assert Counter(x["evidence_level"] for x in r) == {"Description": 350, "Title only": 47}


def test_every_implemented_package_names_an_importable_module_and_an_existing_test():
    for x in rows():
        if x["state"] == "implemented-and-tested":
            importlib.import_module(x["implementation"])
            assert (ROOT / x["tests"]).is_file()


def test_review_entries_stay_blocked_and_no_correspondence_is_claimed():
    r = {x["w_id"]: x for x in rows()}
    for wid in ("W153", "W035", "W283"):
        assert r[wid]["state"] == "blocked-pending-source-review" and not r[wid]["implementation"]
    assert all(x["correspondence"] in ("unresolved", "not-applicable") for x in r.values())
