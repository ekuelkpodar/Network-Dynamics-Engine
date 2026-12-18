"""Engine E2, stop-loss price cascades (C. L. Osler, 'Stop-loss orders and
price cascades in currency markets', FRBNY Staff Report 150 (2002); J. Int.
Money Finance 24, 219-241 (2005)).

Executes :class:`~unde.spec.StopLossCascadeRule` with no network.  The price
p is counted in points; the book holds, at each whole level, resting
stop-loss buys (SL_b) and take-profit sells (TP_s) above p, stop-loss sells
(SL_s) and take-profit buys (TP_b) below.  At a level with ending kl the
take-profit orders arrive as Poisson numbers of mean 100 D t(kl) / L per
minute and the stop-loss orders of mean 100 rho D s(kl) / L, with the
clustering shares of :func:`unde.analytic_stop_loss.osler_shares`, within
300 points of the price; each resting order is cancelled with probability
1 / L per minute, so far from the price a level holds 100 D t(kl) take-profit
orders on average.  The book starts at that level.

One step is one minute: the price moves by a normal shock of s.d. sigma plus
lambda times the net buying executed in the minute before (the positive
feedback of stop-loss orders and negative feedback of take-profit orders);
every resting order at a level the move passes, up to and including the
new price, is executed.  The run ends at the step limit.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_stop_loss import osler_crossing_moves, osler_kurtosis, osler_shares
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, StopLossCascadeRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

WINDOW = 300  # orders are placed within this many points of the price
HALF = 4000  # the book covers this many points either side of its centre
SLB, TPS, SLS, TPB = 0, 1, 2, 3


class StopLossCascadeEngine(SteppedEngine):
    """Engine E2 for stop-loss price cascades (see the module docstring)."""

    code = "E2"
    default_max_steps = 5_000
    substrate_kinds = ("none",)
    time_label = "Minute"
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, StopLossCascadeRule)
        if float(params[rule.shock_param]) < 0:
            raise ValueError(f"{spec.id}: {rule.shock_param} must not be negative")
        if float(params[rule.impact_param]) < 0:
            raise ValueError(f"{spec.id}: {rule.impact_param} must not be negative")
        d = float(params[rule.density_param])
        if not 0 <= d <= 100:
            raise ValueError(f"{spec.id}: {rule.density_param} must be in [0, 100]")
        if not 0 <= float(params[rule.ratio_param]) <= 100:
            raise ValueError(f"{spec.id}: {rule.ratio_param} must be in [0, 100]")
        if float(params[rule.lifetime_param]) < 1:
            raise ValueError(f"{spec.id}: {rule.lifetime_param} must be at least 1 minute")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, StopLossCascadeRule)
        tp = osler_shares("take-profit", rule.clustering)
        rho = float(params[rule.ratio_param])
        d = float(params[rule.density_param])
        sl_on, tp_on = rule.orders != "take-profit", rule.orders != "stop-loss"
        mean = np.zeros((4, 100))
        if sl_on:
            mean[SLB] = 100 * rho * d * osler_shares("stop-loss-buy", rule.clustering)
            mean[SLS] = 100 * rho * d * osler_shares("stop-loss-sell", rule.clustering)
        if tp_on:
            mean[TPS] = mean[TPB] = 100 * d * tp
        return {"sigma": float(params[rule.shock_param]), "lam": float(params[rule.impact_param]),
                "L": float(params[rule.lifetime_param]), "mean": mean}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("price (points)", "change over the minute", "net buying executed", "orders executed")

    def _arrive(self, state: SteppedState, scale: float) -> None:
        c, d = state.compiled.data, state.data
        p = d["p"]
        base = math.floor(p)
        lv = np.arange(base - WINDOW, base + WINDOW + 1)
        kl = lv % 100
        idx = lv - d["origin"]
        up = lv > p
        rng = d["rng"]
        book, mean = d["book"], c["mean"]
        for k, side in ((SLB, up), (TPS, up), (SLS, ~up), (TPB, ~up)):
            if mean[k].any():
                book[k, idx[side]] += rng.poisson(scale * mean[k, kl[side]])

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        d = state.data
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 480])))
        d.update(rng=rng, p=0.0, pending=0.0, origin=-HALF, book=np.zeros((4, 2 * HALF + 1), np.int64),
                 path=[0.0], change=0.0, flow=0.0, executed=0,
                 by_ending=np.zeros((4, 100), np.int64))
        self._arrive(state, 1.0)

    def _recentre(self, d: dict[str, Any]) -> None:
        centre = d["origin"] + HALF
        shift = math.floor(d["p"]) - centre
        if abs(shift) < HALF - 2 * WINDOW:
            return
        book = d["book"]
        new = np.zeros_like(book)
        if shift > 0:
            new[:, :-shift] = book[:, shift:]
        else:
            new[:, -shift:] = book[:, :shift]
        d["book"], d["origin"] = new, d["origin"] + shift

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [d["p"], d["change"], d["flow"], float(d["executed"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        state.time = float(state.step + 1)
        rng = d["rng"]
        p0 = d["p"]
        p1 = p0 + (rng.normal(0.0, c["sigma"]) if c["sigma"] > 0 else 0.0) + d["pending"]
        if p1 > p0:
            lo, hi = math.floor(p0) + 1, math.floor(p1)
        else:
            lo, hi = math.ceil(p1), math.ceil(p0) - 1
        book = d["book"]
        a = max(lo - d["origin"], 0)
        b = min(hi - d["origin"], book.shape[1] - 1)
        flow, n_exec = 0.0, 0
        if a <= b:
            part = book[:, a:b + 1]
            got = part.sum(axis=1)
            flow = float(got[SLB] + got[TPB] - got[TPS] - got[SLS])
            n_exec = int(got.sum())
            if n_exec:
                kl = (np.arange(a, b + 1) + d["origin"]) % 100
                for k in range(4):
                    np.add.at(d["by_ending"][k], kl, part[k])
                part[:] = 0
        d.update(p=p1, change=p1 - p0, flow=flow, executed=n_exec, pending=c["lam"] * flow)
        d["path"].append(p1)
        # cancellations, then new orders around the new price
        keep = 1.0 - 1.0 / c["L"]
        nz = book > 0
        book[nz] = rng.binomial(book[nz], keep)
        self._recentre(d)
        self._arrive(state, 1.0 / c["L"])
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        path = np.asarray(d["path"])
        lo, hi = math.floor(path.min()) - 100, math.ceil(path.max()) + 100
        round_levels = np.arange(lo - lo % 50, hi + 1, 50)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 4801])))
        arbitrary = round_levels + rng.integers(1, 50, size=len(round_levels))
        mvr, rev_r, n_r, _ = osler_crossing_moves(path, round_levels)
        mva, rev_a, n_a, _ = osler_crossing_moves(path, arbitrary)
        be = d["by_ending"]
        return {"price": float(d["p"]), "kurtosis_1": osler_kurtosis(path), "kurtosis_15": osler_kurtosis(path, 15),
                "move_after_round": mvr, "move_after_arbitrary": mva, "reversal_round": rev_r,
                "reversal_arbitrary": rev_a, "crossings_round": n_r, "crossings_arbitrary": n_a,
                "executed_stop_loss": int(be[SLB].sum() + be[SLS].sum()),
                "executed_take_profit": int(be[TPS].sum() + be[TPB].sum())}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """Orders executed by price ending 00-99, by kind."""
        be = state.data["by_ending"]
        return {"stop_loss_buys_by_ending": be[SLB].copy(), "take_profit_sells_by_ending": be[TPS].copy(),
                "stop_loss_sells_by_ending": be[SLS].copy(), "take_profit_buys_by_ending": be[TPB].copy()}
