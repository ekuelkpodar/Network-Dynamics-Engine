"""Explanations for the Diamond-Dybvig bank run (PM-253).

:mod:`unde.explain` asks this module; each function returns ``None`` (or
nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic_finance2 as closed
from .spec import DemandDepositRule, ModelSpec


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, DemandDepositRule):
        return None
    n, big_r, r1, t, f_hat, a = (_sym(spec, x) for x in (
        rule.depositors, rule.long_return, rule.promise, rule.impatient_share, rule.suspension,
        rule.anticipated))
    return [
        f"There is no network to supply: {n} depositors each put one unit into one bank. The bank "
        f"invests it all in an asset that pays {big_r} per unit if left until the last period, "
        "but only 1 per unit if it is cut short in the middle period.",
        f"In the middle period a share {t} of the depositors turn out to be impatient: they need "
        "to consume now and always withdraw. The others are patient and can wait. Nobody but the "
        "depositor knows which kind he is.",
        f"The bank promises {r1} per unit to anyone who withdraws in the middle period. It pays "
        "people in the order of a line, which is random, by cutting the asset short, until it has "
        f"nothing left. With a suspension point {f_hat} below 1 it stops paying once that share "
        "of all deposits has been withdrawn. Whoever is not paid in the middle period shares "
        "what the remaining asset yields in the last period.",
        f"All depositors expect that a share {a} of deposits will be withdrawn. A patient "
        f"depositor withdraws if {r1} is more than waiting would pay him at that share, and "
        "waits otherwise. All patient depositors are alike, so they all do the same.",
        "One round replaces the expected share by the share that actually wants to withdraw. "
        "The run ends when the expectation is confirmed, after one or two rounds: then nobody "
        "would change his choice given what the others do. This repetition finds the "
        "equilibrium that follows from an expectation; the source describes a single game, not "
        "a sequence of rounds.",
        "There are two possible outcomes. Either only the impatient withdraw and the patient are "
        "paid more later, or everybody withdraws: a run. In a run the bank cuts short the whole "
        "asset, pays the first people in the line in full and the rest nothing. Which outcome "
        "occurs depends only on what was expected, not on the state of the bank.",
        "The only random elements are who is impatient and who stands where in the line.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, DemandDepositRule):
        return None
    return [
        "The expected share withdrawn, the share that wants to withdraw, and whether the patient "
        "withdraw, round by round.",
        "run: 1 if the patient depositors withdraw. withdrawal_share: the share of deposits "
        "tendered. equilibrium: 1 once the expectation was confirmed (always, unless a step "
        "limit of 1 cut the run short).",
        "paid_share and refused_share: the shares of depositors paid in the middle period and "
        "turned away. bank_exhausted: 1 if people were turned away because the bank had nothing "
        "left; suspended: 1 if they were turned away because payments were suspended.",
        "refused_claims: what the people turned away had been promised, per depositor. In a run "
        "without suspension this is what the bank owes beyond everything it has.",
        "period2_payoff: what a depositor who is not paid in the middle period gets in the last "
        "period, per unit. liquidated_share: the share of the asset cut short.",
        "goods_per_depositor: everything paid out in both periods, per depositor. A run without "
        "suspension leaves about 1, as if nothing had been invested.",
        "impatient_consumption and patient_consumption: average amounts that depositors of each "
        "kind get to consume (an impatient depositor paid only in the last period consumes "
        "nothing). impatient_unpaid_share: the share of the impatient who were turned away.",
        "In the results of a single run: for every depositor the kind, the place in the line and "
        "the payments in the two periods.",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the parameters sit relative to results of the source."""
    rule: Any = spec.rule
    if not isinstance(rule, DemandDepositRule):
        return []
    try:
        big_r, r1, t = (float(p[x]) for x in (rule.long_return, rule.promise, rule.impatient_share))
        f_hat, a = float(p[rule.suspension]), float(p[rule.anticipated])
    except (KeyError, TypeError, ValueError):
        return []
    if not big_r > 1.0 or not r1 >= 1.0 or not 0.0 < t < 1.0 or not 0.0 < f_hat <= 1.0 or not 0.0 <= a <= 1.0:
        return []
    out: list[str] = []
    threshold = closed.demand_deposit_run_threshold(r1, big_r)
    ends = closed.demand_deposit_equilibria(r1, big_r, t, f_hat)
    if r1 == 1.0:
        out.append("With a promise of 1 the bank pays early withdrawers exactly what the asset "
                   "fetches. No run is possible, and the bank offers nothing that holding the "
                   "asset directly would not.")
    else:
        out.append(f"A patient depositor is better off withdrawing once more than {threshold:.3g} of "
                   "deposits are withdrawn: (R - r1) / (r1 (R - 1)).")
    if ends == (t, 1.0):
        out.append(f"Two outcomes are possible: only the impatient withdraw ({t:.3g}), or everybody "
                   "does. With these settings the run ends in "
                   + ("the run." if closed.demand_deposit_period2_payoff(a, r1, big_r, f_hat) < r1
                      else "the outcome without a run."))
    elif ends == (t,):
        text = "Only one outcome is possible: only the impatient withdraw, whatever is expected."
        if f_hat < 1.0 and r1 > 1.0:
            text += (" Suspending payments at this point always leaves the patient more than the "
                     "promise, so joining a run never pays.")
        out.append(text)
    elif ends == (1.0,):
        out.append("Only one outcome is possible: everybody withdraws. Even if only the impatient "
                   "withdrew, waiting would pay less than the promise.")
    if f_hat < t:
        out.append("Payments are suspended before all impatient depositors are served: some of "
                   "them are turned away even without a run.")
    if t * r1 >= 1.0:
        out.append("The impatient alone are promised everything the bank has: nothing is left for "
                   "the last period.")
    return out
