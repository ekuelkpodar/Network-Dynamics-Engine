"""Engine E4, the planar cell polarity model of Amonlirdviman, Khare,
Tree, Chen, Axelrod and Tomlin (Science 307 (2005) 423-426).

Executes :class:`~unde.spec.PlanarPolarityRule` with no network: the
engine lays the cells out itself, as a periodic row of ``cells``, each
with a proximal and a distal face.  That is the reduction of the
source's finite-volume mesh (Fig. S2) to one control volume per face,
which keeps every reaction and the conservation the source relies on,
and leaves out the shape of a cell.

Each step integrates Eqs. S21-S30: the ten reversible reactions of
Eqs. S1-S10 at their net rates P1 to P10 (Eqs. S11-S20), together with
diffusion between the two faces of a cell.  Dishevelled and Prickle are
held in the cell interior and the other species on the faces, and the
four species that belong to a single cell diffuse between its two
faces.  The only
thing that distinguishes distal from proximal is the global Fatty signal
of the source's first mechanism: on the distal face the reverse rates of
reactions 1, 5 and 8 are multiplied by ``bias`` = M1 < 1.  The feedback
is the factor B, by which Prickle and Van Gogh on a face raise the rate
at which Dishevelled leaves Frizzled there.

The variants make clones of ``clone_cells`` cells in the middle of the
row: ``fz-clone``, ``vang-clone``, ``dsh-clone`` and ``pk-clone``
remove that protein from the clone, and ``overexpress-pk`` multiplies
its Prickle by ``overexpression``.

The rate constants are not the source's.  The source fits them to the
phenotypes and prints them only as crosses on a figure (Fig. S4), so
they were fitted again here; what the source reports and this engine
reproduces are the phenotypes themselves, not the constants.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_pcp import (
    INDEX,
    SPECIES,
    across,
    asymmetry,
    domineering,
    hair_direction,
    inhibition,
    net_rates,
    protein_totals,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, PlanarPolarityRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

#: the plain numbers the rule names, apart from the two rate tables
NAMES = ("cells", "clone_cells", "dsh_total", "fz_total", "pk_total", "vang_total",
         "bias", "feedback_strength", "feedback_power", "weight_pk", "weight_vang",
         "diffusion_fz", "diffusion_vang", "diffusion_dshfz", "diffusion_vangpk",
         "hair_threshold", "overexpression", "step")

#: the species that diffuse between the two faces of their own cell, each
#: with the parameter that gives its diffusion constant
_DIFFUSES = (("Fz", "diffusion_fz"), ("Vang", "diffusion_vang"),
             ("DshFz", "diffusion_dshfz"), ("VangPk", "diffusion_vangpk"))

#: how the ten reactions of Eqs. S1-S10 move each species, by name
_MADE: dict[str, tuple[tuple[int, bool], ...]] = {
    # (reaction index from 0, whether the term is seen from the other side)
    "Fz": ((0, False), (1, True), (5, True)),
    "Vang": ((1, False), (2, False), (3, False)),
    "DshFz": ((3, True), (8, True)),
    "VangPk": ((5, False), (8, False)),
    "FzVang": ((4, False), (6, False)),
    "DshFzVang": ((9, False),),
    "FzVangPk": ((7, False),),
    "DshFzVangPk": (),
}


class PlanarPolarityEngine(SteppedEngine):
    """Engine E4 for planar cell polarity (see the module docstring)."""

    code = "E4"
    default_max_steps = 4000
    substrate_kinds = ("none",)
    time_label = "Time"

    def _values(self, params: dict[str, Any], rule: PlanarPolarityRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def _rate_tables(self, params: dict[str, Any],
                     rule: PlanarPolarityRule) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        forward = np.array([float(params[f"{rule.forward_param}{i}"]) for i in range(1, 11)])
        reverse = np.array([float(params[f"{rule.reverse_param}{i}"]) for i in range(1, 11)])
        return forward, reverse

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, PlanarPolarityRule)
        v = self._values(params, rule)
        forward, reverse = self._rate_tables(params, rule)
        if v["cells"] < 5 or v["cells"] != int(v["cells"]):
            raise ValueError(f"{spec.id}: a periodic row needs at least five whole cells")
        if v["clone_cells"] != int(v["clone_cells"]) or v["clone_cells"] < 0:
            raise ValueError(f"{spec.id}: the clone must be a whole number of cells")
        if v["clone_cells"] > v["cells"] - 4:
            raise ValueError(f"{spec.id}: the clone must leave at least four wild-type cells")
        if not 0.0 < v["bias"] <= 1.0:
            raise ValueError(f"{spec.id}: the global signal M1 must lie in (0, 1]")
        for name in ("dsh_total", "fz_total", "pk_total", "vang_total", "step"):
            if v[name] <= 0:
                raise ValueError(f"{spec.id}: {name} must be positive")
        for name in ("feedback_strength", "feedback_power", "weight_pk", "weight_vang",
                     "diffusion_fz", "diffusion_vang", "diffusion_dshfz", "diffusion_vangpk",
                     "hair_threshold", "overexpression"):
            if v[name] < 0:
                raise ValueError(f"{spec.id}: {name} cannot be negative")
        if np.any(forward < 0) or np.any(reverse < 0):
            raise ValueError(f"{spec.id}: no reaction rate constant can be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, PlanarPolarityRule)
        v = self._values(params, rule)
        forward, reverse = self._rate_tables(params, rule)
        count = int(v["cells"])
        width = int(v["clone_cells"])
        start = (count - width) // 2
        clone = tuple(range(start, start + width)) if rule.genotype != "wild-type" else ()
        bias = np.ones((count, 2))
        bias[:, 1] = v["bias"]
        return {**v, "count": count, "clone": clone, "forward": forward, "reverse": reverse,
                "bias": bias, "genotype": rule.genotype}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("asymmetry away from the clone", "asymmetry proximal of the clone",
                "asymmetry distal of the clone", "reversed cells")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        generator(state.seed)          # the model is deterministic; the seed is not used
        count = c["count"]
        faces = np.zeros((count, 2, len(SPECIES)))
        faces[:, :, INDEX["Fz"]] = c["fz_total"] / 2.0
        faces[:, :, INDEX["Vang"]] = c["vang_total"] / 2.0
        dsh = np.full(count, c["dsh_total"])
        pk = np.full(count, c["pk_total"])
        for cell in c["clone"]:
            if c["genotype"] == "dsh-clone":
                dsh[cell] = 0.0
            elif c["genotype"] == "pk-clone":
                pk[cell] = 0.0
            elif c["genotype"] == "fz-clone":
                faces[cell, :, INDEX["Fz"]] = 0.0
            elif c["genotype"] == "vang-clone":
                faces[cell, :, INDEX["Vang"]] = 0.0
            elif c["genotype"] == "overexpress-pk":
                pk[cell] *= c["overexpression"]
        state.data.update(dsh=dsh, pk=pk, faces=faces, clock=0.0)

    def _derivatives(self, c: dict[str, Any], dsh: NDArray[np.float64], pk: NDArray[np.float64],
                     faces: NDArray[np.float64]) -> tuple[NDArray[np.float64],
                                                          NDArray[np.float64],
                                                          NDArray[np.float64]]:
        """Eqs. S21-S30, the reactions and the diffusion along a membrane."""
        factor = inhibition(faces, pk, c["weight_pk"], c["weight_vang"],
                            c["feedback_strength"], c["feedback_power"])
        rates = net_rates(dsh, pk, faces, c["forward"], c["reverse"], c["bias"], factor)
        d_faces = np.zeros_like(faces)
        # Eq. S21: the cell's Dsh is used by reactions 1, 5 and 8, the last two
        # of which are seen from the neighbour that supplies the Vang
        d_dsh = -(rates[0] + across(rates[4]) + across(rates[7])).sum(axis=1)
        # Eq. S22: the cell's Pk is used by reactions 3, 7 and 10
        d_pk = -(rates[2] + rates[6] + rates[9]).sum(axis=1)
        for name, used in _MADE.items():
            change = np.zeros_like(faces[:, :, 0])
            for index, other in used:
                change -= across(rates[index]) if other else rates[index]
            d_faces[:, :, INDEX[name]] = change
        # what each reaction makes
        made: dict[str, tuple[tuple[int, bool], ...]] = {
            "DshFz": ((0, False),), "FzVang": ((1, False),), "VangPk": ((2, False),),
            "DshFzVang": ((3, False), (4, False)), "FzVangPk": ((5, False), (6, False)),
            "DshFzVangPk": ((7, False), (8, False), (9, False)),
        }
        for name, built in made.items():
            for index, other in built:
                d_faces[:, :, INDEX[name]] += across(rates[index]) if other else rates[index]
        for name, key in _DIFFUSES:
            if c[key] > 0:
                here = faces[:, :, INDEX[name]]
                d_faces[:, :, INDEX[name]] += c[key] * (here[:, ::-1] - here)
        return d_dsh, d_pk, d_faces

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        dsh, pk, faces = d["dsh"], d["pk"], d["faces"]
        taken = 0.0
        while taken < c["step"] - 1e-12:
            d_dsh, d_pk, d_faces = self._derivatives(c, dsh, pk, faces)
            biggest = max(float(np.max(np.abs(d_faces))), float(np.max(np.abs(d_dsh))),
                          float(np.max(np.abs(d_pk))))
            piece = min(c["step"] - taken, 0.2 / max(biggest, 1e-12))
            # keep every amount non-negative without clipping, which would
            # otherwise make protein out of nothing and break conservation
            for value, change in ((dsh, d_dsh), (pk, d_pk), (faces, d_faces)):
                falling = change < 0.0
                if np.any(falling):
                    piece = min(piece, 0.5 * float(np.min(value[falling]
                                                         / (-change[falling] + 1e-300))))
            piece = max(piece, 1e-12)
            dsh = dsh + piece * d_dsh
            pk = pk + piece * d_pk
            faces = faces + piece * d_faces
            taken += piece
        d["dsh"], d["pk"], d["faces"] = dsh, pk, faces
        d["clock"] += c["step"]
        state.time = d["clock"]
        return None

    def _parts(self, state: SteppedState) -> tuple[NDArray[np.float64], dict[str, float], float]:
        c = state.compiled.data
        values = asymmetry(state.data["faces"])
        clone = c["clone"]
        if clone:
            sides = domineering(values, clone)
            away = [i for i in range(c["count"])
                    if i not in clone and (min(clone) - 1) % c["count"] != i
                    and (max(clone) + 1) % c["count"] != i]
            far = float(np.mean(values[away])) if away else float("nan")
        else:
            sides = {"proximal": float("nan"), "distal": float("nan")}
            far = float(np.mean(values))
        return values, sides, far

    def _row(self, state: SteppedState) -> list[float]:
        values, sides, far = self._parts(state)
        reversed_cells = int(np.count_nonzero(values < -state.compiled.data["hair_threshold"]))
        return [far, sides["proximal"], sides["distal"], float(reversed_cells)]

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c = state.compiled.data
        values, sides, far = self._parts(state)
        totals = protein_totals(state.data["dsh"], state.data["pk"], state.data["faces"])
        hairs = hair_direction(values, c["hair_threshold"])
        return {"asymmetry_away_from_the_clone": far,
                "asymmetry_proximal_of_the_clone": sides["proximal"],
                "asymmetry_distal_of_the_clone": sides["distal"],
                "lowest_asymmetry": float(np.min(values)),
                "highest_asymmetry": float(np.max(values)),
                "distal_hairs": int(np.count_nonzero(hairs > 0)),
                "proximal_hairs": int(np.count_nonzero(hairs < 0)),
                "hairs_at_the_centre": int(np.count_nonzero(hairs == 0)),
                "polarized": bool(far > c["hair_threshold"]),
                "total_dsh": float(totals["Dsh"][0]),
                "total_fz": float(totals["Fz"][0]),
                "total_pk": float(totals["Pk"][0]),
                "total_vang": float(totals["Vang"][0])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        faces = state.data["faces"]
        totals = protein_totals(state.data["dsh"], state.data["pk"], faces)
        return {"asymmetry": asymmetry(faces),
                "hair": hair_direction(asymmetry(faces),
                                       state.compiled.data["hair_threshold"]).astype(np.float64),
                "distal_dsh": np.asarray(faces[:, 1, INDEX["DshFz"]], dtype=np.float64),
                "total_dsh": totals["Dsh"],
                "total_fz": totals["Fz"],
                "total_pk": totals["Pk"],
                "total_vang": totals["Vang"]}
