"""Comparing growth rules: behavioural equivalence, known forms, and the D16 pattern check (WP-S5, D-25).

**Behavioural equivalence.** Two rules are equivalent when their normalised choice
probabilities, evaluated on the same recorded choice states, differ by a mean total
variation of at most :data:`EQUIVALENCE_TV`. The states are recorded while simulating the rule
being described (seeds from ``SeedSequence([seed, 709])``), so the comparison covers the
situations that rule actually meets. This makes w = deg, 2 deg and deg + 0.01 the same rule.

**Known forms** a rule is compared with:

* ``constant`` (w = 1; in the edge process this is G(n, M), in the growth process uniform
  attachment);
* ``linear preferential attachment``: w = deg + a, a in [0, 2] (``deg_b`` in the edge
  process; igraph's Barabasi uses a = 1, the textbook form a = 0);
* ``power preferential attachment``: w = deg^alpha, alpha in [0.1, 3].

**Pattern check.** The best rule of each process is simulated ``n_members`` times and
judged by the WP-S3 acceptance rule (fingerprint bands, binomial count). Accepted rules are
ranked by fingerprint distance; the recommendation is the rule with the fewest nodes within
5 % of the best distance (:func:`usde.structure.selection.select`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from unde.substrates.static import StaticGraph

from ..discovery.base import RunContext
from ..expressions import Binary, Const, Expr, Var, to_infix
from ..schemas import StructureFingerprint
from .ensemble import ensemble_from_builder
from .growth import GrowthRule, mean_total_variation, simulate

EQUIVALENCE_TV = 0.05
N_PROBE_SIMULATIONS = 3
LINEAR_OFFSETS = tuple(round(0.1 * k, 1) for k in range(21))
POWER_EXPONENTS = tuple(round(0.1 * k, 1) for k in range(1, 31))


def degree_var(process: str) -> Var:
    return Var("deg" if process == "growth" else "deg_b")


def probe_states(rule: GrowthRule, seed: int) -> list[dict[str, np.ndarray]]:
    """Choice states recorded while simulating ``rule`` (``N_PROBE_SIMULATIONS`` seeded runs)."""
    states: list[dict[str, np.ndarray]] = []
    for s in np.random.SeedSequence([int(seed), 709]).generate_state(N_PROBE_SIMULATIONS):
        simulate(rule, int(s), probe=states)
    return states


def classify(rule: GrowthRule, states: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    """Distances of ``rule`` to the known forms, and the name of the closest one within tolerance."""
    k = degree_var(rule.process)
    tv_const = mean_total_variation(rule.weight, Const(1.0), states)
    lin = [(a, mean_total_variation(rule.weight, Binary("add", k, Const(a)) if a else k, states))
           for a in LINEAR_OFFSETS]
    a_best, tv_lin = min(lin, key=lambda x: (x[1], x[0]))
    tv_deg = next(tv for a, tv in lin if a == 0.0)
    pw = [(al, mean_total_variation(rule.weight, Binary("pow", k, Const(al)), states)) for al in POWER_EXPONENTS]
    al_best, tv_pow = min(pw, key=lambda x: (x[1], x[0]))
    forms = [("constant", tv_const, "w = 1"),
             ("linear preferential attachment", tv_lin, f"w = {k.name} + {a_best:g}"),
             ("power preferential attachment", tv_pow, f"w = {k.name}^{al_best:g}")]
    name, tv, text = min(forms, key=lambda f: f[1])
    return {"tv_constant": tv_const, "tv_degree": tv_deg, "linear_offset": a_best, "tv_linear": tv_lin,
            "power_exponent": al_best, "tv_power": tv_pow,
            "form": name if tv <= EQUIVALENCE_TV else None, "form_rule": text if tv <= EQUIVALENCE_TV else None,
            "tolerance": EQUIVALENCE_TV, "n_states": len(states)}


def distinct_alternatives(rule: GrowthRule, near: list[Expr], states: list[dict[str, np.ndarray]],
                          limit: int = 10) -> list[dict[str, Any]]:
    """Rules about as fit as ``rule`` (``near``) that behave differently from it."""
    out = []
    for e in near[:limit]:
        tv = mean_total_variation(rule.weight, e, states)
        if tv > EQUIVALENCE_TV:
            out.append({"rule": to_infix(e), "tv": tv})
    return out


def pattern_check(observed_fp: StructureFingerprint, observed_patterns: dict[str, float], rule: GrowthRule, *,
                  n_members: int, seed: int, settings: dict[str, Any], ctx: RunContext | None = None
                  ) -> dict[str, Any]:
    """Simulate an ensemble from ``rule`` and apply the WP-S3 acceptance rule."""
    from .selection import check_patterns

    def build(s: int) -> StaticGraph:
        return simulate(rule, s)

    ens = ensemble_from_builder(observed_fp, build, spec={"growth_rule": rule.spec()},
                                label=f"{rule.process}: {rule.infix()}", n_members=n_members, seed=seed,
                                fingerprint_settings=settings, ctx=ctx)
    chk = check_patterns(observed_patterns, ens)
    return {"accepted": chk["accepted"], "distance": ens.distance, "n_patterns": chk["n_patterns"],
            "n_failed": chk["n_failed"], "threshold": chk["threshold"], "miss_rate": chk["miss_rate"],
            "failed_patterns": chk["failed_patterns"], "n_members": ens.n_members,
            "member_warnings": [w.message for w in ens.warnings if w.code == "member-failed"]}
