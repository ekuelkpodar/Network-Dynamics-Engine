"""Engine E2 for one bank and its depositors: who withdraws early, given
what each expects the others to do.

Executes :class:`~unde.spec.DemandDepositRule`, the demand deposit contract
of Diamond and Dybvig, 'Bank Runs, Deposit Insurance, and Liquidity' (Secs. II
and III).  There is no network: every depositor faces the same bank.

The source is a game played once, not a process in time.  What a run does:

* A share t of the depositors is impatient (type 1): they consume only in
  period 1 and always withdraw.  The others are patient (type 2).
* All depositors anticipate that a share a of deposits will be withdrawn.  A
  patient depositor withdraws exactly when the promise r1 exceeds what
  waiting would pay, V2 of Eq. 3 evaluated at the anticipated share (at the
  suspension point if that is lower).  No utility function is needed for this
  comparison: a place in the line that is not served leaves the depositor
  with what waiting pays, or with nothing when waiting pays nothing.
* One step replaces the anticipated share by the share that the best replies
  produce.  The run ends when the anticipation is confirmed: that profile is
  a pure-strategy Nash equilibrium of the source's game.  This takes at most
  two steps.  The revision is the definition of an equilibrium applied
  repeatedly; the source describes no adjustment in time.
* The line is then served: tenders in random order, each paid r1 while the
  bank can pay and the suspension point is not reached (Eq. 2 and Sec. III);
  the assets that remain earn R and are shared by everybody not paid in
  period 1 (Eq. 3).

With a finite number N of depositors the place of the j-th in the line
(counting from 0) is j / N; it is served if j / N is below the suspension
point and the bank still holds r1.  The source's continuum is the limit of
large N; with N finite the bank can be left with less than one payment,
which goes to the last period.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_finance2 import demand_deposit_period2_payoff
from ..run.config import InitSpec, StopSpec
from ..spec import DemandDepositRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

#: most depositors of one run (memory and time per step grow with the number)
MOST_DEPOSITORS = 1_000_000


def patient_withdraws(anticipated: float, promise: float, long_return: float, suspension: float) -> bool:
    """Whether a patient depositor withdraws when the share ``anticipated`` of
    deposits is expected to be tendered: the promise against Eq. 3."""
    return promise > demand_deposit_period2_payoff(anticipated, promise, long_return, suspension)


class DemandDepositEngine(SteppedEngine):
    """Engine E2 for :class:`~unde.spec.DemandDepositRule` (see the module docstring)."""

    code = "E2"
    default_max_steps = 100
    time_label = "Round"
    substrate_kinds = ("none",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, DemandDepositRule)
        n = float(params[rule.depositors])
        if n != int(n) or not 2 <= n <= MOST_DEPOSITORS:
            raise ValueError(f"{spec.id}: {rule.depositors} must be a whole number from 2 to {MOST_DEPOSITORS}")
        if not float(params[rule.long_return]) > 1.0:
            raise ValueError(f"{spec.id}: {rule.long_return} must be above 1")
        if not float(params[rule.promise]) >= 1.0:
            raise ValueError(f"{spec.id}: {rule.promise} must be at least 1")
        t = float(params[rule.impatient_share])
        if not 0.0 < t < 1.0 or not 1 <= round(t * n) <= n - 1:
            raise ValueError(f"{spec.id}: {rule.impatient_share} must lie strictly between 0 and 1 and leave "
                             "at least one depositor of each type")
        if not 0.0 < float(params[rule.suspension]) <= 1.0:
            raise ValueError(f"{spec.id}: {rule.suspension} must be above 0 and at most 1")
        if not 0.0 <= float(params[rule.anticipated]) <= 1.0:
            raise ValueError(f"{spec.id}: {rule.anticipated} is a share and must lie in [0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, DemandDepositRule)
        n = int(params[rule.depositors])
        return {"n": n, "n_impatient": round(float(params[rule.impatient_share]) * n),
                "R": float(params[rule.long_return]), "r1": float(params[rule.promise]),
                "suspension": float(params[rule.suspension]), "anticipated": float(params[rule.anticipated])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("anticipated share withdrawn", "share withdrawing", "share of the patient withdrawing")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = c["n"]
        rng = generator(state.seed)
        impatient = np.zeros(n, bool)
        impatient[rng.choice(n, size=c["n_impatient"], replace=False)] = True
        state.data.update(impatient=impatient, order=rng.permutation(n), anticipated=c["anticipated"],
                          confirmed=False)
        self._decide(state)

    def _decide(self, state: SteppedState) -> None:
        """Best replies to the anticipated share, and the outcome if the line were served now."""
        c, d = state.compiled.data, state.data
        n, r1, big_r = c["n"], c["r1"], c["R"]
        run = patient_withdraws(d["anticipated"], r1, big_r, c["suspension"])
        impatient: NDArray[np.bool_] = d["impatient"]
        tenders = impatient | run
        line = d["order"][tenders[d["order"]]]  # the depositors who tender, in the order of the line
        by_assets = int(np.floor(n / r1 + 1e-12))  # payments of r1 the bank can make out of n units
        by_suspension = int(np.ceil(c["suspension"] * n - 1e-12))  # places j with j / n below the point
        served = min(line.size, by_assets, by_suspension)
        left = max(n - served * r1, 0.0)
        later = big_r * left / (n - served) if served < n else 0.0
        paid = np.zeros(n)
        paid[line[:served]] = r1
        place = np.full(n, -1, np.int64)
        place[line] = np.arange(line.size)
        d.update(run=bool(run), tenders=tenders, served=served, tendering=int(line.size), later=float(later),
                 paid=paid, place=place,
                 exhausted=bool(served < line.size and by_assets <= by_suspension),
                 suspended=bool(served < line.size and by_suspension < by_assets))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["anticipated"]), d["tendering"] / state.compiled.data["n"], float(d["run"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        before = d["run"]
        d["anticipated"] = d["tendering"] / c["n"]
        self._decide(state)
        state.time += 1.0
        if d["run"] == before:
            d["confirmed"] = True
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        n, r1 = c["n"], c["r1"]
        impatient, paid = d["impatient"], d["paid"]
        served, tendering, later = d["served"], d["tendering"], d["later"]
        patient_gets = np.where(paid[~impatient] > 0.0, paid[~impatient], later)
        return {
            "withdrawal_share": tendering / n,
            "run": int(d["run"]),
            "equilibrium": int(d["confirmed"]),
            "paid_share": served / n,
            "refused_share": (tendering - served) / n,
            "refused_claims": (tendering - served) * r1 / n,
            "bank_exhausted": int(d["exhausted"]),
            "suspended": int(d["suspended"]),
            "liquidated_share": min(served * r1 / n, 1.0),
            "period2_payoff": later,
            "goods_per_depositor": (served * r1 + (n - served) * later) / n,
            "impatient_consumption": float(paid[impatient].mean()),
            "patient_consumption": float(patient_gets.mean()),
            "impatient_unpaid_share": float(np.mean(paid[impatient] == 0.0)),
            "rounds": int(state.time),
        }

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        later = np.where(d["paid"] > 0.0, 0.0, d["later"])
        return {"depositor_type": np.where(d["impatient"], 1, 2).astype(np.int8),
                "depositor_tenders": d["tenders"].astype(np.int8),
                "depositor_place_in_line": d["place"].copy(),
                "depositor_paid_period_1": d["paid"].copy(),
                "depositor_paid_period_2": later}
