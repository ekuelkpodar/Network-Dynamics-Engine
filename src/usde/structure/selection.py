"""Pattern-oriented acceptance and the parsimony rule of D16 (WP-S3, USDE decision D-23).

**Acceptance** (pattern-oriented modelling, Grimm et al. 2005). For each pattern of the
observed graph that every ensemble member defines, the pattern *passes* when the observed
value lies inside the ensemble's closed 2.5-97.5 % band (numpy's linear quantiles of the
members). Testing P patterns one by one would reject even the true generator most of the
time, so a generator is *accepted* when the number of failed patterns does not exceed the
95 % quantile of Binomial(P, a), where ``a`` is the chance that one pattern of a graph drawn
from the true generator falls outside a band estimated from ``m`` members. For an
observation exchangeable with the members, the lower band edge sits at order-statistic
position h = 0.025 (m - 1) (0-based), so the chance of falling below it is (h + 1) / (m + 1),
and ``a = 2 (h + 1) / (m + 1)``: 0.111 for 30 members, tending to 0.05 for many. Patterns
are correlated, so the binomial count is an approximation; the benchmark shows how it
behaves.

**Parsimony.** Accepted generators are ranked by ``fingerprint_distance`` to their
ensemble mean. The recommendation is the generator with the fewest free parameters among
those whose distance is within 5 % of the best, then the smaller distance. A stochastic
block model with one block is the Erdős–Rényi model and does not compete on its own.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from scipy import stats

from ..schemas import GeneratorEnsemble, GeneratorFit

#: the parsimony tolerance: generators within this relative distance of the best are "as good"
PARSIMONY_TOLERANCE = 0.05
#: family-wise level of the acceptance count
FAMILY_LEVEL = 0.05
#: band quantiles, as stored by usde.structure.ensemble
BAND = ("2.5", "97.5")
LOW_Q = 0.025

RULE = ("a pattern fails when the observed value lies outside the ensemble's 2.5-97.5 % band; a generator is "
        "accepted when its failures do not exceed the 95 % quantile of Binomial(P, a), a = 2(h + 1)/(m + 1), "
        "h = 0.025(m - 1), for P patterns and m members; accepted generators are ranked by fingerprint "
        "distance, and the recommendation is the one with the fewest free parameters within 5 % of the best "
        "distance (then the smaller distance)")


def band_miss_rate(n_members: int) -> float:
    """Chance that one exchangeable observation falls outside the 2.5-97.5 % band of ``n_members`` members."""
    if n_members < 2:
        raise ValueError("a band needs at least 2 members")
    h = LOW_Q * (n_members - 1)
    return min(1.0, 2.0 * (h + 1.0) / (n_members + 1.0))


def failure_threshold(n_patterns: int, n_members: int) -> int:
    """Largest number of failed patterns that still accepts a generator."""
    if n_patterns <= 0:
        return 0
    return int(stats.binom.ppf(1.0 - FAMILY_LEVEL, n_patterns, band_miss_rate(n_members)))


def n_free_parameters(fit: GeneratorFit) -> int:
    """Free parameters of a fitted generator (n is given by the data and not counted)."""
    g = fit.generator
    if g in ("erdos_renyi", "barabasi_albert", "random_regular", "directed_random", "random_geometric"):
        return 1
    if g in ("watts_strogatz", "power_law_configuration_es"):
        return 2
    if g == "stochastic_block_model":
        k = block_count(fit)
        return k * (k + 1) // 2 + k - 1
    raise ValueError(f"unknown generator {g!r}")


def block_count(fit: GeneratorFit) -> int:
    for p in fit.params:
        if p.name == "K":
            return int(p.value)
    return len(fit.spec.get("args", {}).get("sizes", [])) or 1


def check_patterns(observed: Mapping[str, float], ens: GeneratorEnsemble) -> dict[str, Any]:
    """Band check of every shared pattern; returns counts, the threshold and the failed patterns."""
    checks = []
    for key in sorted(ens.quantiles):
        if key not in observed:
            continue
        q = ens.quantiles[key]
        lo, hi = q.get(BAND[0]), q.get(BAND[1])
        if lo is None or hi is None:
            continue
        x = float(observed[key])
        tol = 1e-9 * max(1.0, abs(x))
        checks.append({"pattern": key, "observed": x, "low": float(lo), "high": float(hi),
                       "inside": bool(lo - tol <= x <= hi + tol)})
    failed = [c for c in checks if not c["inside"]]
    threshold = failure_threshold(len(checks), ens.n_members)
    return {"n_patterns": len(checks), "n_failed": len(failed), "threshold": threshold,
            "miss_rate": band_miss_rate(ens.n_members), "accepted": bool(checks) and len(failed) <= threshold,
            "failed_patterns": failed}


def select(rows: Sequence[dict[str, Any]], tolerance: float = PARSIMONY_TOLERANCE) -> dict[str, Any]:
    """Rank contestants and apply the parsimony rule.

    ``rows`` have ``generator``, ``accepted``, ``distance`` (or None) and ``n_params``.
    Returns ``recommended`` (None when nothing is accepted), the ``ranking`` (accepted
    first, by distance) and the generators ``within`` the tolerance of the best.
    """
    def dist(r: Mapping[str, Any]) -> float:
        d = r.get("distance")
        return math.inf if d is None else float(d)

    ranking = sorted(rows, key=lambda r: (not r["accepted"], dist(r), r["n_params"], r["generator"]))
    accepted = [r for r in ranking if r["accepted"] and r.get("distance") is not None]
    if not accepted:
        return {"recommended": None, "best_distance": None, "within": [],
                "ranking": [r["generator"] for r in ranking]}
    best = dist(accepted[0])
    within = [r for r in accepted if dist(r) <= best * (1.0 + tolerance)]
    choice = min(within, key=lambda r: (r["n_params"], dist(r), r["generator"]))
    return {"recommended": choice["generator"], "best_distance": best,
            "within": [r["generator"] for r in within], "ranking": [r["generator"] for r in ranking]}
