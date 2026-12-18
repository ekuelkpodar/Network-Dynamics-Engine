"""Engine E3, trade superposition model of price changes (J.-P. Bouchaud,
Y. Gefen, M. Potters and M. Wyart, Quantitative Finance 4 (2004)).

Executes :class:`~unde.spec.PropagatorRule` with no network.  The trade
signs are drawn at the start (see :func:`unde.analytic_propagator.bp_signs`)
and the prices of Eq. (12) computed by one convolution, with ln V = 1 for
every trade (volumes are not modelled).  Each step reveals one trade.  The
scalars measure the response R(l) (Eq. 3), the diffusion D(l) (Eq. 1) and
the sign autocorrelation (Eq. 6) over the trades so far, skipping the first
quarter so that every measured trade has a history, and give R_t(l) from
Eq. (17) for comparison.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import fftconvolve

from ..analytic_propagator import (
    bp_beta_critical,
    bp_prefactor,
    bp_propagator,
    bp_response,
    bp_sign_correlation,
    bp_signs,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, PropagatorRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

MAX_TRADES = 1 << 20
LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


class PropagatorEngine(SteppedEngine):
    """Engine E3 for the propagator model (see the module docstring)."""

    code = "E3"
    default_max_steps = MAX_TRADES
    substrate_kinds = ("none",)
    time_label = "Trade"

    def _values(self, params: dict[str, Any], rule: PropagatorRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in
                ("trades", "c0", "gamma", "gamma0", "l0", "beta", "noise")}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, PropagatorRule)
        v = self._values(params, rule)
        if v["trades"] != int(v["trades"]) or not 16 <= v["trades"] <= MAX_TRADES:
            raise ValueError(f"{spec.id}: {rule.trades_param} must be a whole number from 16 to {MAX_TRADES}")
        if not 0 <= v["c0"] < 1 or v["gamma"] <= 0:
            raise ValueError(f"{spec.id}: C0 must lie in [0, 1) and gamma be positive")
        if v["l0"] <= 0 or v["beta"] < 0 or v["noise"] < 0:
            raise ValueError(f"{spec.id}: l0 must be positive, beta and the noise not negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, PropagatorRule)
        v = self._values(params, rule)
        return {**v, "N": int(v["trades"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("price", "trade sign", "share of buys so far")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = c["N"]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 420])))
        eps = bp_signs(n, c["c0"], c["gamma"], rng)
        g0 = bp_propagator(np.arange(n + 1), c["gamma0"], c["l0"], c["beta"])
        impact = fftconvolve(eps, g0)[: n + 1]  # impact[k] = sum_(n' < k) G0(k - n') eps_n'
        price = impact[:n] + np.concatenate([[0.0], np.cumsum(rng.normal(0.0, np.sqrt(c["noise"]), n - 1))])
        state.data.update(eps=eps, price=price, g0=g0, buys=0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        k = max(state.step, 1)
        i = k - 1
        return [float(d["price"][i]), float(d["eps"][i]), d["buys"] / k]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        d["buys"] += int(d["eps"][state.step] > 0)
        state.time = float(state.step + 1)
        return "absorbed" if state.step + 1 >= state.compiled.data["N"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        k = int(state.time)
        p, e = d["price"][:k], d["eps"][:k]
        start = k // 4
        out: dict[str, Any] = {"trades": k, "beta_critical": bp_beta_critical(c["gamma"]),
                               "prefactor_eq24": bp_prefactor(c["beta"], c["gamma"]) if c["beta"] > 0
                               else float("nan")}
        lags = np.array([ell for ell in LAGS if start + ell < k], np.int64)
        if len(lags) == 0:
            return out
        m = 1 << 16  # Eq. (17)'s last sum, cut where its terms are negligible
        theory = bp_response(lags, d["g0"][: m + 1], bp_sign_correlation(np.arange(m + 1.0), c["c0"], c["gamma"]))
        for ell, rt in zip(lags, theory, strict=True):
            dp = p[start + ell:] - p[start:k - ell]
            out[f"response_{ell}"] = float((dp * e[start:k - ell]).mean())
            out[f"theory_response_{ell}"] = float(rt)
            out[f"diffusion_{ell}"] = float((dp**2).mean())
            out[f"sign_correlation_{ell}"] = float((e[start + ell:] * e[start:k - ell]).mean())
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
