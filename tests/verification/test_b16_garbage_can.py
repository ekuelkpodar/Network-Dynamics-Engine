"""PM-524, garbage can model of organizational choice.

Checked against M. D. Cohen, J. G. March and J. P. Olsen, 'A garbage can
model of organizational choice' (Administrative Science Quarterly 17
(1972) 1-25), over its 324 situations (81 structures, four combinations of
entry sequences): the access and decision arrays and energy distributions;
on average 1.0 choice not made and 12.3 problems not solved; the
heavy-load row of Table 2 and the heavy-load proportions of Table 1 to the
printed digits; the light and moderate loads close to them; and the use of
flight and oversight.
"""

from __future__ import annotations

import itertools
from functools import cache

import numpy as np

from unde import simulate
from unde.engines.e12_garbage_can import access_structure, decision_structure, energies
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-524")


@cache
def _all() -> tuple[tuple[int, int, dict[str, float]], ...]:
    """(load, access, scalars) for the 324 situations."""
    out = []
    for load, acc, dec, en, co, po in itertools.product(range(3), range(3), range(3),
                                                       range(3), range(2), range(2)):
        params = {"load": load, "access": acc, "decision": dec, "energy": en,
                  "choice_order": co, "problem_order": po}
        out.append((load, acc, simulate(MODEL, None, params, seed=0).scalars))
    return tuple(out)


def _mean(key: str, load: int | None = None, access: int | None = None) -> float:
    vals = [s[key] for ld, ac, s in _all()
            if (load is None or ld == load) and (access is None or ac == access)]
    return float(np.mean(vals))


def _share(style: str, load: int | None = None, access: int | None = None) -> float:
    vals = [s[f"by_{style}"] / s["choices_made"] for ld, ac, s in _all()
            if (load is None or ld == load) and (access is None or ac == access)]
    return float(np.mean(vals))


def test_structures_and_energy() -> None:
    """Arrays A0-A2, D0-D2 and E0-E2: hierarchical rows open from (j+1)//2 (access) and
    from k (decisions), specialized ones are single entries; each distribution gives the
    organization 5.5 units per period."""
    a1, a2 = access_structure(1), access_structure(2)
    assert a1.sum(axis=1).tolist() == [10, 10, 9, 9, 8, 8, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2,
                                       2, 1, 1]
    assert a2.sum(axis=1).tolist() == [1] * 20 and a2.sum(axis=0).tolist() == [2] * 10
    assert access_structure(0).all() and decision_structure(0).all()
    d1, d2 = decision_structure(1), decision_structure(2)
    assert d1.sum(axis=1).tolist() == list(range(10, 0, -1)) and d1[0].all() and d1[9, 9]
    assert np.array_equal(d2, np.eye(10, dtype=bool))
    for kind in range(3):
        assert abs(energies(kind).sum() - 5.5) < 1e-12
    assert energies(0)[0] == 0.1 and energies(2)[0] == 1.0


def test_summary_counts() -> None:
    """Implications of the Model: in the 324 runs a mean of 1.0 choice is not made and
    12.3 of the twenty problems are not solved."""
    assert abs(_mean("choices_not_made") - 1.0) < 0.1
    assert abs(_mean("problems_not_solved") - 12.3) < 0.5


def test_table_2_heavy_load() -> None:
    """Table 2, heavy load: problem activity 211.1, decision maker activity 76.6,
    decision difficulty 46.1, flight or oversight 0.64."""
    assert abs(_mean("problem_activity", 2) - 211.1) < 3.0
    assert abs(_mean("decision_maker_activity", 2) - 76.6) < 0.5
    assert abs(_mean("decision_difficulty", 2) - 46.1) < 0.1
    assert abs(1 - _share("resolution", 2) - 0.64) < 0.005


def test_table_2_light_and_moderate_load() -> None:
    """Table 2, light load (114.9, 60.9, 19.5, 0.45) and moderate load (204.3, 63.8,
    32.9, 0.70): within a few percent; activity and difficulty rise with the load."""
    assert abs(_mean("problem_activity", 0) - 114.9) < 1.0
    assert abs(_mean("decision_maker_activity", 0) - 60.9) < 0.5
    assert abs(_mean("decision_difficulty", 0) - 19.5) < 0.1
    assert abs(1 - _share("resolution", 0) - 0.45) < 0.05
    assert abs(_mean("problem_activity", 1) - 204.3) / 204.3 < 0.03
    assert abs(_mean("decision_maker_activity", 1) - 63.8) / 63.8 < 0.05
    assert abs(_mean("decision_difficulty", 1) - 32.9) / 32.9 < 0.05
    assert abs(1 - _share("resolution", 1) - 0.70) < 0.03
    for key in ("problem_activity", "decision_maker_activity", "decision_difficulty"):
        assert _mean(key, 0) < _mean(key, 1) < _mean(key, 2)


def test_table_1_resolution() -> None:
    """Table 1: the proportion of choices that resolve problems is 0.35, 0.23 and 0.50
    under heavy load (unsegmented, hierarchical, specialized access) and 0.40 overall;
    specialized access resolves most under every load."""
    for acc, want in enumerate((0.35, 0.23, 0.50)):
        assert abs(_share("resolution", 2, acc) - want) < 0.005
    assert abs(_share("resolution") - 0.40) < 0.01
    assert abs(_share("resolution", 0, 0) - 0.38) < 0.05
    assert abs(_share("resolution", 0, 2) - 0.65) < 0.01
    assert abs(_share("resolution", 1, 2) - 0.60) < 0.02
    for load in range(3):
        assert _share("resolution", load, 2) > max(_share("resolution", load, 0),
                                                    _share("resolution", load, 1))


def test_flight_and_oversight_dominate() -> None:
    """First property: resolution is not the most common style except under specialized
    access or light load; overall most choices are made by flight or oversight."""
    assert _share("flight") + _share("oversight") > 0.55
    assert _share("resolution", 1, 0) < 0.1
