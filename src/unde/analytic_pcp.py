"""Closed forms for the planar cell polarity model of Amonlirdviman,
Khare, Tree, Chen, Axelrod and Tomlin (Science 307 (2005) 423-426, with
its supporting online material).

The model is a set of ten reversible reactions, Eqs. S1-S10, among four
proteins -- Dishevelled (Dsh), Frizzled (Fz), Van Gogh (Vang) and
Prickle (Pk) -- and the complexes they form.  Four of those complexes
span the junction between two cells: Fz and the Dsh bound to it are
supplied by one cell and Vang, with any Pk on it, by its neighbour.  The
functions here evaluate the net reaction rates of Eqs. S11-S20, the
inhibition factor that carries the feedback, the conserved protein
totals, and the asymmetry measure by which the source reads a cell's
polarity off a simulation.

The source fits its rate constants to the wild-type and mutant-clone
phenotypes and prints them only as crosses on a figure (Fig. S4), so no
numerical value here comes from the paper.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# the eight membrane species, in the order the source lists Eqs. S3-S10
SPECIES: tuple[str, ...] = ("Fz", "Vang", "DshFz", "VangPk", "FzVang",
                            "DshFzVang", "FzVangPk", "DshFzVangPk")
INDEX: dict[str, int] = {name: i for i, name in enumerate(SPECIES)}

#: the species that carry Pk, each with how many Pk it holds
_PK_BEARING = ("VangPk", "FzVangPk", "DshFzVangPk")
#: the species that carry Vang
_VANG_BEARING = ("Vang", "VangPk", "FzVang", "DshFzVang", "FzVangPk", "DshFzVangPk")


def across(faces: NDArray[np.float64]) -> NDArray[np.float64]:
    """The value on the opposing face of the neighbouring cell.

    ``faces`` is indexed ``[cell, face]`` with face 0 proximal and face 1
    distal, the cells in a periodic row.  The distal face of a cell abuts
    the proximal face of the next cell, which is what the dagger of
    Eqs. S11-S20 means.
    """
    out = np.empty_like(faces)
    out[..., 1] = np.roll(faces[..., 0], -1, axis=0)
    out[..., 0] = np.roll(faces[..., 1], 1, axis=0)
    return out


def inhibition(state: NDArray[np.float64], pk: NDArray[np.float64],
               weight_pk: float, weight_vang: float, strength: float,
               power: float) -> NDArray[np.float64]:
    """The factor B of Eqs. S11, S15 and S18.

    Pk and Vang, free or in complexes that carry no Fz, raise the rate at
    which Dsh leaves Fz, which is the feedback that makes the two sides
    of a cell exclude one another.  The factor is
    ``1 + strength * load ** power`` in the load those proteins put on a
    face; with ``strength`` zero there is no feedback and the model
    settles unpolarized.
    """
    load = (weight_pk * pk[:, None] + state[:, :, INDEX["VangPk"]]
            + state[:, :, INDEX["FzVangPk"]] + state[:, :, INDEX["DshFzVangPk"]]
            + weight_vang * (state[:, :, INDEX["Vang"]] + state[:, :, INDEX["FzVang"]]
                             + state[:, :, INDEX["DshFzVang"]]))
    return np.asarray(1.0 + strength * np.maximum(load, 0.0) ** power, dtype=np.float64)


def net_rates(dsh: NDArray[np.float64], pk: NDArray[np.float64],
              state: NDArray[np.float64], forward: NDArray[np.float64],
              reverse: NDArray[np.float64], bias: NDArray[np.float64],
              factor: NDArray[np.float64]) -> NDArray[np.float64]:
    """The ten net forward rates P1 to P10 of Eqs. S11-S20.

    ``bias`` is the factor A1 of the source: the distal face of every
    cell multiplies the reverse rates of reactions 1, 5 and 8 by the
    global signal M1 < 1, which is the only thing that tells distal from
    proximal.  ``factor`` is B from :func:`inhibition`.  The result is
    indexed ``[reaction, cell, face]`` with the reactions in the order
    P1 to P10.
    """
    def s(name: str) -> NDArray[np.float64]:
        return state[:, :, INDEX[name]]

    ab = bias * factor
    ab_other = across(ab)
    dsh_face = np.repeat(dsh[:, None], 2, axis=1)
    pk_face = np.repeat(pk[:, None], 2, axis=1)
    dsh_other = across(dsh_face)
    r, lam = forward, reverse
    return np.stack([
        r[0] * dsh_face * s("Fz") - ab * lam[0] * s("DshFz"),
        r[1] * across(s("Fz")) * s("Vang") - lam[1] * s("FzVang"),
        r[2] * s("Vang") * pk_face - lam[2] * s("VangPk"),
        r[3] * across(s("DshFz")) * s("Vang") - lam[3] * s("DshFzVang"),
        r[4] * dsh_other * s("FzVang") - ab_other * lam[4] * s("DshFzVang"),
        r[5] * across(s("Fz")) * s("VangPk") - lam[5] * s("FzVangPk"),
        r[6] * s("FzVang") * pk_face - lam[6] * s("FzVangPk"),
        r[7] * dsh_other * s("FzVangPk") - ab_other * lam[7] * s("DshFzVangPk"),
        r[8] * across(s("DshFz")) * s("VangPk") - lam[8] * s("DshFzVangPk"),
        r[9] * s("DshFzVang") * pk_face - lam[9] * s("DshFzVangPk"),
    ])


def dsh_on_face(state: NDArray[np.float64]) -> NDArray[np.float64]:
    """How much Dsh each cell holds on each of its two faces.

    A cell's own DshFz sits on its own face; the Dsh in the junctional
    complexes DshFzVang and DshFzVangPk comes from the cell across the
    junction, because the source associates a junctional complex with the
    cell that supplies its Vang.
    """
    own = state[:, :, INDEX["DshFz"]]
    shared = across(state[:, :, INDEX["DshFzVang"]] + state[:, :, INDEX["DshFzVangPk"]])
    return np.asarray(own + shared, dtype=np.float64)


def asymmetry(state: NDArray[np.float64]) -> NDArray[np.float64]:
    """The Dsh asymmetry of each cell, distal minus proximal over the sum.

    The source places a wing hair further from a cell's centre the
    greater the Dsh asymmetry, and at the centre when the asymmetry does
    not reach a threshold; +1 is Dsh wholly distal, -1 wholly proximal.
    """
    held = dsh_on_face(state)
    total = held.sum(axis=1)
    return np.asarray(np.where(total > 1e-12, (held[:, 1] - held[:, 0]) / np.maximum(total, 1e-12),
                               0.0), dtype=np.float64)


def hair_direction(values: NDArray[np.float64], threshold: float) -> NDArray[np.int_]:
    """+1 for a distal hair, -1 for a proximal one, 0 for a cell whose
    asymmetry does not reach ``threshold`` and whose hair the source
    draws at the centre."""
    out = np.zeros(values.shape, dtype=np.int_)
    out[values >= threshold] = 1
    out[values <= -threshold] = -1
    return out


def protein_totals(dsh: NDArray[np.float64], pk: NDArray[np.float64],
                   state: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
    """How much of each of the four proteins every cell holds.

    The source says the backward reactions of Eqs. S2, S4-S6, S8 and S9
    return the products to their original cells, so each of these four
    totals is conserved cell by cell, not merely over the row.
    """
    def s(name: str) -> NDArray[np.float64]:
        return state[:, :, INDEX[name]]

    dsh_total = (dsh + s("DshFz").sum(axis=1)
                 + across(s("DshFzVang") + s("DshFzVangPk")).sum(axis=1))
    pk_total = pk + np.sum([s(name) for name in _PK_BEARING], axis=0).sum(axis=1)
    vang_total = np.sum([s(name) for name in _VANG_BEARING], axis=0).sum(axis=1)
    fz_total = ((s("Fz") + s("DshFz")).sum(axis=1)
                + across(s("FzVang") + s("DshFzVang") + s("FzVangPk")
                         + s("DshFzVangPk")).sum(axis=1))
    return {"Dsh": np.asarray(dsh_total, dtype=np.float64),
            "Pk": np.asarray(pk_total, dtype=np.float64),
            "Vang": np.asarray(vang_total, dtype=np.float64),
            "Fz": np.asarray(fz_total, dtype=np.float64)}


def domineering(values: NDArray[np.float64], clone: tuple[int, ...]) -> dict[str, float]:
    """How far the polarity of the cells next to a clone is disturbed.

    Returns the asymmetry of the wild-type cell on the proximal side of
    the clone and of the one on its distal side.  A negative value is a
    reversal, which is the domineering non-autonomy the source reports
    for fz clones (distal side) and Vang clones (proximal side).
    """
    count = values.shape[0]
    first, last = min(clone), max(clone)
    return {"proximal": float(values[(first - 1) % count]),
            "distal": float(values[(last + 1) % count])}
