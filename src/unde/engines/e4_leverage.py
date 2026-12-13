"""Engine E4 for the leverage cycle: one leveraged investor (a bank) whose
leverage target follows the risk it perceives, and one unleveraged noise
trader, in the market for one asset.

Executes :class:`~unde.spec.LeverageCycleRule`: the variable equity model of
Aymanns & Farmer, 'The dynamics of the leverage cycle', Sec. 4.2.  There is no
network.  The state is the price p, the price one step earlier, the perceived
variance sigma^2, the bank's liabilities L, the share n of the asset the bank
owns, the noise trader's portfolio weight w_N, and (with the policy rule) the
bank's riskiness alpha and the price trend q.  One step:

    lambda(t) = alpha(t) (sigma^2(t) + sigma_0)^b              target leverage
    A(t)      = n(t) p(t) / w_B                                 bank assets
    dB(t)     = lambda(t) (A(t) - L(t)) - A(t)                  change of the balance sheet
    dE(t)     = xi (E_0 - (A(t) - L(t)))                        equity moved from the noise trader
    c_B(t)    = (1 - w_B) n(t) p(t) / w_B + dE(t)               bank cash
    c_N(t)    = (1 - w_N(t)) (1 - n(t)) p(t) / w_N(t) - dE(t)   noise trader cash
    w_N(t+1)  = w_N(t) + w_N(t) [(0.5 - w_N(t)) rho + eta xi_t],  xi_t standard normal
    p(t+1)    = [w_B (c_B + dB) + w_N(t+1) c_N] / [1 - w_B n(t) - (1 - n(t)) w_N(t+1)]
    sigma^2(t+1) = (1 - delta) sigma^2(t) + delta (ln(p(t) / p(t-1)))^2
    L(t+1)    = L(t) + dB(t)
    n(t+1)    = w_B (n(t) p(t+1) + c_B + dB) / p(t+1)

and, for the policy rule,

    alpha(t+1) = alpha(t) + rho_alpha (alpha_0 - alpha(t)) - theta q(t)
    q(t+1)     = (1 - delta_alpha) q(t) + delta_alpha ln(p(t) / p(t-1)).

The policy term has a minus sign: the riskiness falls while the price has
been rising.  The source's equation prints "+ theta q(t)", but its text says
that the regulator "should increase alpha(t) when prices fall and decrease
alpha(t) when prices rise", and only the minus sign reproduces the calming
effect of its figures (see the catalogue entry).

The denominator of the price uses the noise trader's new weight w_N(t+1).
The source's Eq. for p(t+1) prints w_N(t) there, but the market-clearing
condition it says the equation solves (its Sec. 2.4) gives w_N(t+1), with
which the shares of the two investors add up to 1 and with which the
source's figure of the stochastic case is reproduced (see the catalogue
entry).  Without noise the two are the same.

The run ends early when the bank's equity is no longer positive (bankruptcy,
as in the source's Sec. 4.2.2) or when a quantity stops being a positive
finite number (the source's "unstable" runs).
"""

from __future__ import annotations

import math
from array import array
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_banking import leverage_cycle_initial_price
from ..run.config import InitSpec, StopSpec
from ..spec import LeverageCycleRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

#: share of the run left out of the coefficient of variation of the price
#: (source, Sec. 4.2.1: "ignoring the first 20% of the time series")
TRANSIENT_SHARE = 0.2

_FIELDS = ("riskiness", "memory", "cyclicality", "risk_offset", "equity_target", "initial_leverage",
           "bank_weight", "initial_ownership", "equity_adjustment", "reversion", "noise",
           "policy_strength", "policy_relaxation", "policy_memory", "initial_variance")


def _target(alpha: float, variance: float, offset: float, b: float) -> float:
    """alpha (sigma^2 + sigma_0)^b; infinite when the base is 0 and b negative."""
    base = variance + offset
    if base <= 0.0:
        return math.inf if b < 0.0 else (alpha if b == 0.0 else 0.0)
    return alpha * math.pow(base, b)


class LeverageCycleEngine(SteppedEngine):
    """Engine E4 for :class:`~unde.spec.LeverageCycleRule`."""

    code = "E4"
    #: the runs of the source last 5000 steps (Sec. 4.2)
    default_max_steps = 5000
    time_label = "Time step"
    substrate_kinds = ("none",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, LeverageCycleRule)
        p = {f: float(params[getattr(rule, f)]) for f in _FIELDS}
        for f in ("riskiness", "equity_target", "initial_leverage", "initial_variance"):
            if not p[f] > 0.0:
                raise ValueError(f"{spec.id}: {getattr(rule, f)} must be positive")
        for f in ("memory", "policy_memory"):
            if not 0.0 < p[f] <= 1.0:
                raise ValueError(f"{spec.id}: {getattr(rule, f)} must be above 0 and at most 1")
        for f in ("bank_weight", "initial_ownership"):
            if not 0.0 < p[f] < 1.0:
                raise ValueError(f"{spec.id}: {getattr(rule, f)} must lie strictly between 0 and 1")
        for f in ("risk_offset", "equity_adjustment", "reversion", "noise", "policy_strength",
                  "policy_relaxation"):
            if p[f] < 0.0:
                raise ValueError(f"{spec.id}: {getattr(rule, f)} must not be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, LeverageCycleRule)
        return {f: float(params[getattr(rule, f)]) for f in _FIELDS}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("price", "target leverage", "perceived variance", "bank equity",
                "share owned by the bank", "noise trader weight", "riskiness")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        k = state.compiled.data
        price = leverage_cycle_initial_price(k["initial_leverage"], k["equity_target"],
                                             k["bank_weight"], k["initial_ownership"])
        assets = k["initial_ownership"] * price / k["bank_weight"]
        state.data.update(
            rng=generator(state.seed), p=price, p_before=price, var=k["initial_variance"],
            debt=assets - k["equity_target"], n=k["initial_ownership"], w_noise=0.5,
            alpha=k["riskiness"], trend=0.0, bankrupt=False, unstable=False,
            prices=array("d", [price]), top_leverage=0.0)
        state.data["leverage"] = _target(k["riskiness"], k["initial_variance"], k["risk_offset"],
                                         k["cyclicality"])

    def _row(self, state: SteppedState) -> list[float]:
        k, d = state.compiled.data, state.data
        return [d["p"], d["leverage"], d["var"], d["n"] * d["p"] / k["bank_weight"] - d["debt"],
                d["n"], d["w_noise"], d["alpha"]]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        k, d = state.compiled.data, state.data
        wb = k["bank_weight"]
        p, n, w_n = d["p"], d["n"], d["w_noise"]
        state.time += 1.0
        leverage = _target(d["alpha"], d["var"], k["risk_offset"], k["cyclicality"])
        assets = n * p / wb
        equity = assets - d["debt"]
        change = leverage * equity - assets
        moved = k["equity_adjustment"] * (k["equity_target"] - equity)
        cash_bank = (1.0 - wb) * n * p / wb + moved
        cash_noise = (1.0 - w_n) * (1.0 - n) * p / w_n - moved if w_n != 0.0 else math.nan
        shock = float(d["rng"].standard_normal()) if k["noise"] > 0.0 else 0.0
        w_new = w_n + w_n * ((0.5 - w_n) * k["reversion"] + k["noise"] * shock)
        room = 1.0 - wb * n - (1.0 - n) * w_new
        p_new = (wb * (cash_bank + change) + w_new * cash_noise) / room if room != 0.0 else math.nan
        if not (math.isfinite(p_new) and p_new > 0.0 and math.isfinite(leverage)):
            d["unstable"] = True
            return "absorbed"
        log_return = math.log(p / d["p_before"])
        d["var"] = (1.0 - k["memory"]) * d["var"] + k["memory"] * log_return ** 2
        d["debt"] += change
        d["n"] = wb * (n * p_new + cash_bank + change) / p_new
        alpha = (d["alpha"] + k["policy_relaxation"] * (k["riskiness"] - d["alpha"])
                 - k["policy_strength"] * d["trend"])
        d["trend"] = (1.0 - k["policy_memory"]) * d["trend"] + k["policy_memory"] * log_return
        d["alpha"] = alpha
        d["p_before"], d["p"], d["w_noise"] = p, p_new, w_new
        d["leverage"] = _target(alpha, d["var"], k["risk_offset"], k["cyclicality"])
        d["top_leverage"] = max(d["top_leverage"], leverage)
        d["prices"].append(p_new)
        if d["n"] * p_new / wb - d["debt"] <= 0.0:
            d["bankrupt"] = True
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        k, d = state.compiled.data, state.data
        prices: NDArray[np.float64] = np.asarray(d["prices"], np.float64)
        late = prices[int(TRANSIENT_SHARE * prices.size):]
        with np.errstate(over="ignore", invalid="ignore"):
            mean = float(late.mean())
            spread = float(late.std())
        # a run that blew up has no meaningful variation: report the largest number instead
        variation = spread / mean if math.isfinite(spread) and math.isfinite(mean) else math.inf
        return {"price": float(d["p"]), "mean_price": mean,
                "price_variation": variation,
                "lowest_price": float(late.min()), "highest_price": float(late.max()),
                "highest_leverage": float(d["top_leverage"]),
                "bank_equity": float(d["n"] * d["p"] / k["bank_weight"] - d["debt"]),
                "bankrupt": int(d["bankrupt"]), "unstable": int(d["unstable"]),
                "steps": int(state.step)}
