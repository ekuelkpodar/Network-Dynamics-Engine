"""Explanations for the Frenkel-Kontorova model (PM-171).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

import math
from typing import Any

from . import analytic_chains as closed
from .spec import ModelSpec, OdeRule


def _mine(rule: Any) -> bool:
    return isinstance(rule, OdeRule) and rule.system == "frenkel-kontorova"


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not _mine(rule):
        return None
    return [
        "A row of N identical atoms lies in a wavy landscape (the substrate): a potential with "
        "one well per lattice spacing. Each atom is tied to its two neighbours by springs of "
        "strength g. The substrate pulls every atom to the bottom of a well; the springs pull the "
        "atoms to equal distances from each other.",
        "The state of an atom is its displacement u from the bottom of its own well, in units in "
        "which the next well is 2π away. It moves by Newton's law under three forces: the "
        "substrate, −sin u; the springs, g times (displacement of the right neighbour + "
        "displacement of the left neighbour − 2u); and, if the friction η is not 0, a drag −η "
        "times its velocity.",
        "The row is closed into a ring. Going once around it, the displacement falls by 2π for "
        "every kink the ring holds and rises by 2π for every antikink. A kink is a place where "
        "the atoms are squeezed so that one more atom than wells fits in; an antikink is a "
        "stretched place with one atom fewer. The number of kinks minus antikinks is fixed for "
        "the whole run.",
        "The run starts from one of three shapes taken from the smooth (sine-Gordon) limit of "
        "the chain: kinks at rest or moving, a breather (a localised swing of a few atoms out of "
        "their wells and back), or a small standing wave. In a chain of separate atoms the first "
        "two are not exact solutions, so they shed small waves.",
        "Because the atoms are separate, a kink does not slide freely: its energy is lowest when "
        "its centre is midway between two atoms and highest when an atom sits on top of the "
        "substrate. The difference is the Peierls-Nabarro barrier. A moving kink loses energy to "
        "waves and is finally caught in one of these shallow traps.",
        "There is no randomness and no network to give: the ring of atoms is the system. The "
        "equations are integrated numerically to high accuracy up to the time limit you set; a "
        "run needs a time limit, since the motion never ends by itself.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not this module's."""
    if not _mine(rule):
        return None
    return [
        "energy: the total energy of the chain (motion + substrate + springs). Constant without "
        "friction; with friction it can only fall.",
        "kinetic_energy: the energy of motion. Waves shed by a kink or a breather show here.",
        "spring_energy: the energy stored in the springs. The rest of the energy is in the "
        "substrate potential.",
        "kink_position: the mean position of the kinks along the chain, in lattice sites, from "
        "the sum of all displacements. It keeps counting when a kink goes around the ring. It "
        "is 0 when the chain holds no kinks.",
        "kink_velocity: how fast that position changes, in units of the sound velocity "
        "(√g sites per unit of time). It wobbles as the kink passes the atoms one by one.",
        "In the summary: energy_change (end minus start), distance_travelled (sites) and the "
        "largest kinetic energy. The displacement and velocity of every atom at the end are "
        "stored with a single run.",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the source's analysis says about the chosen parameters."""
    if not _mine(spec.rule):
        return []
    try:
        g, n, kinks = float(p["coupling"]), int(float(p["atoms"])), int(float(p["kinks"]))
        friction, start = float(p["friction"]), str(p["start"])
        velocity, frequency = float(p["velocity"]), float(p["breather_frequency"])
        mode = int(float(p["mode"]))
    except (ValueError, TypeError):
        return []
    if not 0.0 < g <= 1.0e4 or n < 3:
        return []
    width = math.sqrt(g)
    out = [f"Small waves have frequencies between 1 and √(1 + 4g) = {math.sqrt(1.0 + 4.0 * g):.4g} "
           "(the source's Eqs. 2.17-2.19); the sound velocity is √g = "
           f"{width:.4g} sites per unit of time."]
    kink = closed.fk_static_kink(g)
    text = (f"A kink is about √g = {width:.3g} sites wide. Its rest energy in this chain is "
            f"{kink.energy:.5g} (computed from the stationary equations; the smooth limit gives "
            f"8√g = {closed.fk_sg_kink_energy(g):.5g}).")
    if g <= 9.0:
        barrier = closed.fk_pn_barrier(g)
        text += (f" The Peierls-Nabarro barrier is {barrier:.3g}, and a kink caught in it swings "
                 f"with frequency {closed.fk_pn_frequency(g):.3g}.")
    else:
        text += (" The Peierls-Nabarro barrier is about "
                 f"{closed.fk_pn_barrier_strong_coupling(g):.2g} (the source's Eq. 2.62): the kink "
                 "moves almost freely.")
    out.append(text)
    if kinks and n / abs(kinks) < 12.0 * width:
        out.append(f"The kinks are {n / abs(kinks):.3g} sites apart, less than about 12 kink widths: "
                   "they overlap and push each other (two kinks repel, the source's Eq. 2.35).")
    if start == "kinks" and abs(velocity) > 0 and friction == 0:
        out.append("A moving kink sheds waves and slows down; once its energy of motion is below "
                   "the barrier it is caught. For wide kinks (g well above 1) this takes very "
                   "long; narrow kinks are caught after a few sites (the source's Sec. 2.4.2).")
    if start == "breather" and 0.0 < frequency < 1.0:
        size = width / math.sqrt(1.0 - frequency * frequency)
        out.append(f"The breather swings with frequency {frequency:g}, below the band of the waves, "
                   f"over about {size:.3g} sites; in the smooth limit its energy is "
                   f"{closed.fk_sg_breather_energy(g, frequency):.5g} (the source's Eq. 2.38). "
                   + ("It is only a few sites wide here, so it radiates and changes."
                      if size < 3.0 else "It is wide compared with the lattice spacing, so it lasts long."))
    if start == "wave" and 0 <= mode <= n // 2:
        omega = closed.fk_phonon_frequency(g, 2.0 * math.pi * mode / n)
        out.append(f"A small standing wave of mode {mode} swings with frequency {omega:.5g} "
                   f"(period {2.0 * math.pi / omega:.4g}); a large one is slower and not sinusoidal.")
    if friction > 0:
        out.append(f"With friction {friction:g} the motion dies out over times of a few 1/η = "
                   f"{1.0 / friction:.3g}; a kink ends at rest midway between two atoms.")
    return out
