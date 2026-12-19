"""PM-459, planar cell polarity, against Amonlirdviman, Khare, Tree,
Chen, Axelrod and Tomlin, Science 307 (2005) 423-426 and its supporting
online material.

The source's own rate constants are printed only as crosses on Fig. S4,
so the constants in the catalogue were fitted here against the same
phenotypes.  What these tests check is therefore the phenotypes of
Fig. 3 and Table S1, and the conservation the model is built on, not the
constants.
"""

from __future__ import annotations

import numpy as np
import pytest

from unde import simulate
from unde.analytic_pcp import INDEX, SPECIES, inhibition
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-459")
CLONE = (5, 6, 7)          # the three middle cells of the thirteen


def _params(**changes: float) -> dict[str, float]:
    values = {p.name: float(p.default) for p in MODEL.params}
    values.update(changes)
    return values


def _run(variant: str | None = None, steps: int = 3500, **changes: float) -> dict[str, object]:
    result = simulate(MODEL, None, _params(**changes), seed=1, max_steps=steps, variant=variant)
    return {"asymmetry": np.asarray(result.node["asymmetry"]), "scalars": result.scalars,
            "node": result.node}


def test_every_protein_is_conserved_cell_by_cell() -> None:
    """The source says the backward reactions return each product to its
    own cell, so every cell keeps the amount of each protein it began
    with (supporting material, page 6)."""
    wanted = _params()
    for variant in (None, "fz-clone", "vang-clone", "dsh-clone", "pk-clone"):
        out = _run(variant)
        node = out["node"]
        assert isinstance(node, dict)
        for protein, start in (("dsh", wanted["dsh_total"]), ("fz", wanted["fz_total"]),
                               ("pk", wanted["pk_total"]), ("vang", wanted["vang_total"])):
            held = np.asarray(node[f"total_{protein}"])
            kept = held[[c for c in range(len(held)) if c not in CLONE]] if variant else held
            assert kept == pytest.approx(start, rel=1e-9), (variant, protein)


def test_the_wild_type_gathers_dishevelled_distally() -> None:
    """Fig. 3A and Table S1: in the wild type Dishevelled and Frizzled
    gather on the distal face of every cell, the same way in each."""
    out = _run()
    values = out["asymmetry"]
    assert isinstance(values, np.ndarray)
    assert float(np.min(values)) > 0.5
    assert float(np.std(values)) < 1e-6          # every cell alike
    scalars = out["scalars"]
    assert isinstance(scalars, dict)
    assert scalars["distal_hairs"] == len(values)
    assert scalars["proximal_hairs"] == 0


def test_without_the_global_signal_nothing_polarizes() -> None:
    """The global signal M1 < 1 on the distal face is the only thing that
    tells the two sides of a cell apart (supporting material, page 7);
    with M1 = 1 the model has no reason to prefer either."""
    out = _run(bias=1.0)
    values = out["asymmetry"]
    assert isinstance(values, np.ndarray)
    assert float(np.max(np.abs(values))) < 1e-9


def test_an_fz_clone_turns_the_cell_on_its_distal_side_around() -> None:
    """Fig. 3E and Table S1: an fz clone shows distal domineering
    non-autonomy -- the wild-type cell on the distal side of the clone
    has its polarity reversed, while the proximal side is untouched."""
    out = _run("fz-clone")
    scalars = out["scalars"]
    assert isinstance(scalars, dict)
    assert scalars["asymmetry_distal_of_the_clone"] < -0.1
    assert scalars["asymmetry_proximal_of_the_clone"] > 0.5


def test_a_vang_clone_turns_the_cell_on_its_proximal_side_around() -> None:
    """Fig. 3F and Table S1: a Vang clone shows the mirror image,
    proximal domineering non-autonomy."""
    out = _run("vang-clone")
    scalars = out["scalars"]
    assert isinstance(scalars, dict)
    assert scalars["asymmetry_proximal_of_the_clone"] < -0.1
    assert scalars["asymmetry_distal_of_the_clone"] > 0.5


def test_a_dsh_clone_is_nearly_autonomous() -> None:
    """Fig. 3L: a dsh clone disrupts polarity inside the clone but has
    only a mild effect outside it, a nearly though not fully cell
    autonomous phenotype -- unlike the fz clone, which loses the
    Dishevelled-independent Frizzled-Van Gogh signal as well."""
    out = _run("dsh-clone")
    values, scalars = out["asymmetry"], out["scalars"]
    assert isinstance(values, np.ndarray) and isinstance(scalars, dict)
    assert np.all(values[list(CLONE)] == 0.0)                      # no Dsh to place
    assert scalars["asymmetry_proximal_of_the_clone"] > 0.5
    assert scalars["asymmetry_distal_of_the_clone"] > 0.0           # weakened, not reversed
    fz = _run("fz-clone")["scalars"]
    assert isinstance(fz, dict)
    assert scalars["asymmetry_distal_of_the_clone"] > fz["asymmetry_distal_of_the_clone"]


def test_a_pk_clone_reverses_no_polarity() -> None:
    """Fig. 3J,K,M and Table S1: a pk clone has only a very subtle
    phenotype, with no polarity reversal anywhere."""
    out = _run("pk-clone")
    values = out["asymmetry"]
    assert isinstance(values, np.ndarray)
    assert float(np.min(values)) > 0.0
    plain = _run()["asymmetry"]
    assert isinstance(plain, np.ndarray)
    assert float(np.min(values)) < float(np.min(plain))             # subtle, but there


def test_the_inhibition_factor_follows_its_closed_form() -> None:
    """The factor B of Eqs. S11, S15 and S18, by which Prickle and Van
    Gogh on a face speed the loss of Dishevelled from Frizzled there."""
    state = np.zeros((2, 2, len(SPECIES)))
    state[0, 1, INDEX["VangPk"]] = 0.3
    state[0, 1, INDEX["Vang"]] = 0.4
    state[1, 0, INDEX["DshFzVangPk"]] = 0.2
    pk = np.array([0.5, 0.0])
    got = inhibition(state, pk, weight_pk=0.5, weight_vang=0.25, strength=2.0, power=3.0)
    load = 0.5 * 0.5 + 0.3 + 0.25 * 0.4
    assert got[0, 1] == pytest.approx(1.0 + 2.0 * load**3.0)
    assert got[1, 0] == pytest.approx(1.0 + 2.0 * 0.2**3.0)
    assert got[0, 0] == pytest.approx(1.0 + 2.0 * (0.5 * 0.5) ** 3.0)
    flat = inhibition(state, pk, weight_pk=0.5, weight_vang=0.25, strength=0.0, power=3.0)
    assert flat == pytest.approx(1.0)
