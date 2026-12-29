"""Engine E12, the garbage can model of organizational choice (M. D. Cohen,
J. G. March and J. P. Olsen, 'A garbage can model of organizational choice',
Administrative Science Quarterly 17 (1972) 1-25).

Executes :class:`~unde.spec.GarbageCanRule`, following version five of the
Fortran program printed in the source's appendix (NA = 1: problems and
decision makers both move).  Ten choices, twenty problems and ten decision
makers over twenty periods; each period, in this order:

1. Choices and problems whose entry period has come become active.
2. Each active problem picks, among the active choices open to it (access
   structure A), the one with the smallest apparent energy deficit: for its
   current choice (or any choice, if it is unattached) the deficit is the
   choice's requirement minus the energy spent on it; for another choice the
   problem's own requirement is added.  The values are those of the end of
   the previous period; ties keep the lowest-numbered choice.
3. Each decision maker picks likewise among the active choices open to it
   (decision structure D), subtracting its own last-period effective energy
   for a choice other than its current one.  Unattached decision makers add
   their energy to the reserve.
4. Each active choice's requirement becomes the sum of the requirements of
   the active problems attached to it; the effective energy of the decision
   makers attached (energy times the solution coefficient) is added to the
   energy spent on it.
5. An active choice whose requirement does not exceed the energy spent on it
   is made; the problems attached to it are solved.  A choice with no
   problems attached is made as soon as it is active (the program's rule).

A choice made with problems attached is made by resolution; one made with
none, by flight if problems had been attached to it earlier, otherwise by
oversight (Summary Statistics, Decision Style).

The source gives the entry sequences as orders: choices enter one per period
in the order listed, problems two per period (Entry Times).  Its program
reads entry periods instead; the listed orders are used here.

Energies are added and compared exactly (as fractions of the decimal inputs):
requirements such as 3 x 1.1 and spent energies such as 10 x 0.33 tie
exactly, and how such ties fall decides many choices.  Exact arithmetic
reproduces the source's heavy-load results to the printed digits
(REGISTRY_ISSUES 41.B.3).
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import GarbageCanRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

N_CHOICES, N_PROBLEMS, N_MAKERS, N_PERIODS = 10, 20, 10, 20
#: Entry Times: the two orders of choices and of problems
CHOICE_ORDERS = ((10, 7, 9, 5, 2, 3, 4, 1, 6, 8), (6, 5, 2, 10, 8, 9, 7, 4, 1, 3))
PROBLEM_ORDERS = ((8, 20, 14, 16, 6, 7, 15, 17, 2, 13, 11, 19, 4, 9, 3, 12, 1, 10, 5, 18),
                  (4, 14, 11, 20, 3, 5, 2, 12, 1, 6, 8, 19, 7, 15, 16, 17, 10, 18, 9, 13))
NAMES = ("load", "access", "decision", "energy", "choice_order", "problem_order", "coefficient")
STYLES = ("resolution", "oversight", "flight")


def access_structure(kind: int) -> NDArray[np.bool_]:
    """A[j, i]: problem j may attach to choice i (arrays A0, A1, A2)."""
    j = np.arange(1, N_PROBLEMS + 1)[:, None]
    i = np.arange(1, N_CHOICES + 1)[None, :]
    if kind == 0:
        return np.ones((N_PROBLEMS, N_CHOICES), bool)
    if kind == 1:
        return i >= (j + 1) // 2
    return i == (j + 1) // 2


def decision_structure(kind: int) -> NDArray[np.bool_]:
    """D[k, i]: decision maker k may take part in choice i (arrays D0, D1, D2)."""
    k = np.arange(1, N_MAKERS + 1)[:, None]
    i = np.arange(1, N_CHOICES + 1)[None, :]
    if kind == 0:
        return np.ones((N_MAKERS, N_CHOICES), bool)
    if kind == 1:
        return i >= k
    return i == k


def energies(kind: int) -> NDArray[np.float64]:
    """Energy of each decision maker per period (E0, E1, E2)."""
    k = np.arange(1, N_MAKERS + 1, dtype=float)
    if kind == 0:
        return k / 10.0
    if kind == 1:
        return np.full(N_MAKERS, 0.55)
    return (11.0 - k) / 10.0


def entry_periods(order: tuple[int, ...], per_period: int) -> NDArray[np.int64]:
    """Entry period of each item (1-based items) when they enter ``per_period`` at a time
    in the listed order."""
    out = np.zeros(len(order), np.int64)
    for pos, item in enumerate(order):
        out[item - 1] = pos // per_period + 1
    return out


class GarbageCanEngine(SteppedEngine):
    """Engine E12 for the garbage can model (see the module docstring)."""

    code = "E12"
    default_max_steps = N_PERIODS
    time_label = "Periods"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: GarbageCanRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, GarbageCanRule)
        v = self._values(params, rule)
        for name in ("load", "access", "decision", "energy"):
            if v[name] not in (0.0, 1.0, 2.0):
                raise ValueError(f"{spec.id}: {name} is one of the source's variants 0, 1 or 2")
        for name in ("choice_order", "problem_order"):
            if v[name] not in (0.0, 1.0):
                raise ValueError(f"{spec.id}: {name} is 0 (sequence a) or 1 (sequence b)")
        if not 0.0 <= v["coefficient"] <= 1.0:
            raise ValueError(f"{spec.id}: the solution coefficient lies in [0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        return {**v,
                "A": access_structure(int(v["access"])),
                "D": decision_structure(int(v["decision"])),
                "E": energies(int(v["energy"])),
                "choice_entry": entry_periods(CHOICE_ORDERS[int(v["choice_order"])], 1),
                "problem_entry": entry_periods(PROBLEM_ORDERS[int(v["problem_order"])], 2),
                "need": Fraction(11, 10) * int(v["load"] + 1),
                "eff": [Fraction(str(e)) * Fraction(str(v["coefficient"]))
                        for e in energies(int(v["energy"]))]}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("active choices", "choices made", "active problems", "problems solved",
                "problems attached", "decision makers attached")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        state.data.update(
            cs=np.zeros(N_CHOICES, np.int64),        # 0 inactive, 1 active, 2 made
            req=[Fraction(11, 10)] * N_CHOICES,    # XERC
            spent=[Fraction(0)] * N_CHOICES,       # XEE
            ps=np.zeros(N_PROBLEMS, np.int64),       # 0 inactive, 1 active, 2 solved
            pf=np.zeros(N_PROBLEMS, np.int64),       # attached choice (1-based, 0 none)
            dc=np.zeros(N_MAKERS, np.int64),         # attached choice (1-based, 0 none)
            had=np.zeros(N_CHOICES, bool),         # a problem was attached at some time
            style=np.full(N_CHOICES, -1, np.int64),
            hist_c=[], hist_d=[], hist_p=[],
            reserve=Fraction(0), wasted=Fraction(0), resting=0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(np.sum(d["cs"] == 1)), float(np.sum(d["cs"] == 2)),
                float(np.sum(d["ps"] == 1)), float(np.sum(d["ps"] == 2)),
                float(np.sum((d["ps"] == 1) & (d["pf"] > 0))), float(np.sum(d["dc"] > 0))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        lt = state.step + 1
        cs, req, spent, ps, pf, dc = d["cs"], d["req"], d["spent"], d["ps"], d["pf"], d["dc"]
        cs[c["choice_entry"] == lt] = 1
        ps[c["problem_entry"] == lt] = 1
        need, eff = c["need"], c["eff"]
        # problems choose (values of the previous period)
        new_pf = np.zeros(N_PROBLEMS, np.int64)
        for j in range(N_PROBLEMS):
            if ps[j] != 1:
                continue
            best, pick = Fraction(10 ** 6), 0
            for i in range(N_CHOICES):
                if cs[i] != 1 or not c["A"][j, i]:
                    continue
                gap = req[i] - spent[i] if pf[j] in (0, i + 1) else need + req[i] - spent[i]
                if gap < best:
                    best, pick = gap, i + 1
            new_pf[j] = pick
        pf[:] = new_pf
        # decision makers choose
        new_dc = np.zeros(N_MAKERS, np.int64)
        for k in range(N_MAKERS):
            best, pick = Fraction(10 ** 6), 0
            for i in range(N_CHOICES):
                if cs[i] != 1 or not c["D"][k, i]:
                    continue
                gap = req[i] - spent[i]
                if dc[k] not in (0, i + 1):
                    gap -= eff[k]
                if gap < best:
                    best, pick = gap, i + 1
            new_dc[k] = pick
        dc[:] = new_dc
        idle = dc == 0
        d["reserve"] += sum((eff[k] for k in np.flatnonzero(idle)), Fraction(0))
        d["resting"] += int(idle.sum())
        # requirements and energy spent
        for i in range(N_CHOICES):
            if cs[i] == 0:
                continue
            on = (ps == 1) & (pf == i + 1)
            req[i] = need * int(on.sum())
            if on.any():
                d["had"][i] = True
            spent[i] += sum((eff[k] for k in np.flatnonzero((dc == i + 1) & c["D"][:, i])),
                            Fraction(0))
        # decisions
        for i in range(N_CHOICES):
            if cs[i] != 1 or req[i] > spent[i]:
                continue
            d["wasted"] += spent[i] - req[i]
            cs[i] = 2
            on = (ps == 1) & (pf == i + 1)
            d["style"][i] = 0 if on.any() else (2 if d["had"][i] else 1)
            ps[on] = 2
        d["hist_c"].append(cs.copy())
        d["hist_d"].append(dc.copy())
        hp = pf.copy()
        hp[ps == 0] = -1
        hp[ps == 2] = 1000
        d["hist_p"].append(hp)
        state.time = float(lt)
        return "absorbed" if lt >= N_PERIODS else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        hc = np.asarray(d["hist_c"]).reshape(-1, N_CHOICES)
        hd = np.asarray(d["hist_d"]).reshape(-1, N_MAKERS)
        hp = np.asarray(d["hist_p"]).reshape(-1, N_PROBLEMS)
        made = d["style"] >= 0
        styles = {s: int(np.sum(d["style"] == n)) for n, s in enumerate(STYLES)}
        later = hp[1:]
        return {
            "choices_not_made": int(np.sum(d["cs"] == 1)),                        # KZ
            "decision_difficulty": int(np.sum(hc == 1)),                         # KY
            "decision_maker_activity": int(np.sum(hd[1:] != hd[:-1])),           # KX
            "problems_not_solved": int(N_PROBLEMS - np.sum(d["ps"] == 2)),      # KW
            "problem_velocity": int(np.sum(hp[1:] != hp[:-1])),                  # KV
            "problem_latency": int(np.sum(later == 0)),                          # KU
            "problem_activity": int(np.sum((later > 0) & (later != 1000))),      # KT
            "decision_maker_inactivity": int(d["resting"]),                      # KS
            "energy_reserve": float(d["reserve"]),                               # XR
            "energy_wastage": float(d["wasted"]),                                # XS
            "choices_made": int(made.sum()),
            **{f"by_{s}": n for s, n in styles.items()},
        }
