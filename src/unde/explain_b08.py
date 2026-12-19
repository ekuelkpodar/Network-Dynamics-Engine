"""Explanations for the models of batch B08 on engine E4.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b07`; each
function returns ``None`` for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import (
    HitchhikingRule,
    ModelSpec,
)


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, HitchhikingRule):
        s, c = _sym(spec, rule.s_param), _sym(spec, rule.c_param)
        lines = [
            f"A favourable new allele B appears on one chromosome and spreads, because carrying it gives "
            f"an advantage {s}.",
            "A neutral pair of alleles A and a sits nearby. The new chromosome happens to carry a, so "
            "while B spreads, a is carried with it and A is pushed out.",
            f"Recombination between the two spots, at rate {c}, lets A move onto B chromosomes, which is "
            "the only thing that saves it.",
        ]
        if rule.diploid:
            lines.append("Individuals carry two chromosomes, and how fast B spreads depends on whether it "
                         "shows its effect in a carrier (its dominance).")
        return lines
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look for in a run, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, HitchhikingRule):
        return [
            "the neutral allele A falling away as the favourable allele sweeps; the results give its "
            "final share of the chromosomes, which Eq. 8 predicts.",
        ]
    return None
