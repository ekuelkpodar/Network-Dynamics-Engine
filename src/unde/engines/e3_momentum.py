"""Engine E3, underreaction, momentum trading and overreaction (H. Hong and
J. C. Stein, J. Finance 54 (1999)).

Executes :class:`~unde.spec.MomentumDiffusionRule` with no network.  At
the start it solves Eq. (7) for the equilibrium phi (the smallest
covariance-stationary fixed point, as the source's continuation picks).
Each step is one month: a new shock starts to spread, the newswatchers'
price moves by the mean of the z shocks now spreading, and momentum
traders add phi (Delta P_(t-1) - Delta P_(t-j-1)) (Eq. A2).  The rational
benchmark P*_t = D_(t+z-1) (Eq. 2) is kept alongside.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_momentum import hs_autocovariance, hs_equilibrium, hs_impulse, hs_pricing_error_sd
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, MomentumDiffusionRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

MAX_LAG = 60


class MomentumDiffusionEngine(SteppedEngine):
    """Engine E3 for gradual information diffusion (see the module docstring)."""

    code = "E3"
    default_max_steps = 600
    substrate_kinds = ("none",)
    time_label = "Month"

    def _values(self, params: dict[str, Any], rule: MomentumDiffusionRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in ("z", "horizon", "sigma", "tolerance")}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, MomentumDiffusionRule)
        v = self._values(params, rule)
        for k in ("z", "horizon"):
            if v[k] != int(v[k]) or not 1 <= v[k] <= MAX_LAG:
                raise ValueError(f"{spec.id}: {getattr(rule, k + '_param')} must be a whole number from 1 "
                                 f"to {MAX_LAG}")
        if v["sigma"] <= 0 or v["tolerance"] < 0:
            raise ValueError(f"{spec.id}: sigma must be positive and the risk tolerance not negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, MomentumDiffusionRule)
        v = self._values(params, rule)
        z, j = int(v["z"]), int(v["horizon"])
        phi = 0.0 if v["tolerance"] == 0 else hs_equilibrium(z, j, v["sigma"], v["tolerance"])
        if not np.isfinite(phi):
            raise ValueError(f"{spec.id}: no covariance-stationary equilibrium was found for these values "
                             "(the source meets this when z and the risk tolerance are both large)")
        return {**v, "Z": z, "J": j, "phi": phi}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("price", "rational-expectations price", "monthly price change")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 479])))
        window = deque(rng.normal(0.0, c["sigma"], c["Z"]))
        state.data.update(rng=rng, window=window, d_future=float(sum(window)), price=0.0, dp=0.0,
                          history=deque([0.0] * (c["J"] + 1), maxlen=c["J"] + 1), changes=[])

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [d["price"], d["d_future"], d["dp"]]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        hist = d["history"]  # hist[-1] = Delta P_(t-1), hist[0] = Delta P_(t-j-1)
        dp = float(np.mean(d["window"])) + c["phi"] * (hist[-1] - hist[0])
        hist.append(dp)
        d["dp"], d["price"] = dp, d["price"] + dp
        d["changes"].append(dp)
        d["window"].popleft()
        new = float(d["rng"].normal(0.0, c["sigma"]))
        d["window"].append(new)
        d["d_future"] += new
        state.time = float(state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        z, j, s, phi = c["Z"], c["J"], c["sigma"], c["phi"]
        a = hs_autocovariance(phi, z, j, s, 24)
        cum = np.cumsum(hs_impulse(phi, z, j))
        out: dict[str, Any] = {
            "phi": phi, "sd_price_change": float(np.sqrt(a[0])),
            "sd_pricing_error": hs_pricing_error_sd(phi, z, j, s),
            "sd_pricing_error_without_momentum": hs_pricing_error_sd(0.0, z, j, s),
            "peak_impulse_response": float(cum[:200].max()), "peak_lag": int(np.argmax(cum[:200])),
            "first_negative_autocorrelation_lag": int(np.argmax(a[1:] < 0) + 1) if np.any(a[1:] < 0) else -1,
        }
        for k in (1, 6, 12, 18, 24):
            out[f"autocorrelation_{k}"] = float(a[k] / a[0])
        x = np.array(d["changes"])
        if len(x) > 30:
            out["sample_sd_price_change"] = float(x.std())
            out["sample_autocorrelation_1"] = float(np.corrcoef(x[1:], x[:-1])[0, 1])
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
