"""Engine E11, the sovereign-bank loop of bailouts (V. Acharya, I. Drechsler
and P. Schnabl, 'A pyrrhic victory? Bank bailouts and sovereign credit
risk', J. Finance 69 (2014) 2689-2739, Sections I-II).

Executes :class:`~unde.spec.DoomLoopRule`.  Three dates, risk-neutral agents.
A financial sector with debt L1 due at t = 1 supplies financial services s0
at cost c(s0) = beta s0^m / m; its other assets A1 ~ U[0, 1] (the paper's
figures).  It is solvent when A1 + A_G + T0 > L1, so it earns its revenue
w_s s0 with probability p_solv = P(A1 > L1 - A_G - T0) and supplies (Eq. 5)

    w_s p_solv = beta s0^(m-1).

The nonfinancial sector produces f(K0, s0) = alpha K0^(1-theta_f) s0^theta_f
(the figures do not state K0; it is the parameter ``k0`` here),
pays w_s = df/ds0 (Eq. 6), and at t = 1 invests K1 in a project worth
V(K1) R_V = K1^gamma R_V at t = 2, taxed at rate theta (Eq. 7):

    (1 - theta) gamma K1^(gamma-1) = 1,   T = theta V(K1)   (expected tax revenue).

The government issues N_T new bonds on top of the N_D outstanding ones, both
paying out of the realised taxes, and hands them to the banks:

    H = (N_T + N_D) / T          (the insolvency ratio),
    P0 = E[min(1, R_V / H)]      (Eq. 9, the bond price; CDS fee 1 - P0),
    p_def = P(R_V < H)           (Eq. 10),
    T0 = N_T P0 = (T - N_D/H) E[min(H, R_V)]   (the bailout, footnote 11),
    A_G = k_A N_D P0             (the banks' share k_A of the old bonds).

It chooses theta and H to maximise welfare (Eq. 3)

    W = f(K0, s0) + V(K1) - c(s0) - (K1 - K0) - D p_def + E[A1].

``regime`` "uncertain" draws R_V ~ U[r_low, r_high] (mean one) and lets H
be anything from N_D/T (no new bonds) up, including full dilution
H -> infinity (T0 = T, certain default); "certain_solvent" is the case
(A1)-(A2) of Section II.C (R_V = 1, H = 1); "certain_default" is Section
II.D (R_V = 1, H = 1 or H -> infinity).

A run sweeps one parameter (``sweep`` "L1" or "N_D", or "none" for a single
solution) over ``points`` values from ``sweep_from`` to ``sweep_to``; one
engine step solves the government's problem at the next value.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize, minimize_scalar

from ..run.config import InitSpec, StopSpec
from ..spec import DoomLoopRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("alpha", "k0", "share", "gamma", "beta", "m", "default_loss", "k_a", "n_d", "l1",
         "r_low", "r_high", "sweep_from", "sweep_to", "points")


class Economy:
    """The equations of Sections I-II for one parameter set."""

    def __init__(self, v: dict[str, float], regime: str) -> None:
        self.v = v
        self.regime = regime

    # ---- tax side (Lemmas 2-3) ---------------------------------------------------------
    def k1(self, theta: Any) -> Any:
        g = self.v["gamma"]
        return ((1 - theta) * g) ** (1 / (1 - g))

    def revenue(self, theta: Any) -> Any:
        return theta * self.k1(theta) ** self.v["gamma"]

    # ---- sovereign bond (Eqs. 9-10) ----------------------------------------------------
    def bond(self, h: Any) -> tuple[Any, Any, Any]:
        """P0 = E[min(1, R/H)], p_def = P(R < H) and E[min(H, R)]."""
        h = np.asarray(h, dtype=np.float64)
        if self.regime != "uncertain":
            return np.minimum(1.0, 1.0 / h), (h > 1).astype(np.float64), np.minimum(h, 1.0)
        a, b = self.v["r_low"], self.v["r_high"]
        x = np.clip(h, a, b)
        # E[min(H, R)] = int_a^x r dr/(b-a) + H (b - x)/(b-a)
        emin = ((x * x - a * a) / 2 + h * (b - x)) / (b - a)
        emin = np.where(h <= a, h, emin)
        pdef = np.clip((h - a) / (b - a), 0.0, 1.0)
        return emin / h, pdef, emin

    # ---- financial services (Eqs. 5-6, Lemma 1) --------------------------------------------
    def services(self, p_solv: Any) -> Any:
        v = self.v
        scale = v["alpha"] * v["k0"] ** (1 - v["share"])
        return (v["share"] * scale * p_solv / v["beta"]) ** (1 / (v["m"] - v["share"]))

    def outcome(self, theta: Any, h: Any) -> dict[str, Any]:
        """Everything at tax rate theta and insolvency ratio h (h = inf: full dilution)."""
        v = self.v
        theta = np.asarray(theta, dtype=np.float64)
        t = self.revenue(theta)
        k1 = self.k1(theta)
        h = np.asarray(h, dtype=np.float64)
        full = np.isinf(h)
        hh = np.where(full, 1.0, h)
        p0, pdef, emin = self.bond(hh)
        mean_r = 1.0
        t0 = np.where(full, t * mean_r, (t - v["n_d"] / hh) * emin)
        p0 = np.where(full, 0.0, p0)
        pdef = np.where(full, 1.0, pdef)
        a_g = v["k_a"] * v["n_d"] * p0
        p_solv = np.clip(1 - (v["l1"] - a_g - t0), 0.0, 1.0)
        s0 = self.services(p_solv)
        f = v["alpha"] * v["k0"] ** (1 - v["share"]) * s0 ** v["share"]
        cost = v["beta"] * s0 ** v["m"] / v["m"]
        welfare = f + k1 ** v["gamma"] - cost - (k1 - v["k0"]) - v["default_loss"] * pdef + 0.5
        feasible = t * hh >= v["n_d"] - 1e-12
        welfare = np.where(feasible | full, welfare, -np.inf)
        return {"theta": theta, "T": t, "H": h, "T0": t0, "P0": p0, "p_def": pdef,
                "p_solv": p_solv, "s0": s0, "K1": k1, "welfare": welfare, "f": f}

    def welfare(self, theta: float, h: float) -> float:
        return float(self.outcome(theta, h)["welfare"])

    def _loss(self, theta: float, h: float) -> float:
        """Negative welfare for the minimisers (infeasible points count as a large loss)."""
        w = self.welfare(theta, h)
        return -w if np.isfinite(w) else 1e9

    def best_theta(self, h: float) -> tuple[float, float]:
        """Best tax rate for a fixed insolvency ratio."""
        grid = np.linspace(1e-4, 0.999, 400)
        w = self.outcome(grid, np.full_like(grid, h))["welfare"]
        k = int(np.argmax(w))
        lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]
        res = minimize_scalar(lambda x: self._loss(x, h), bounds=(lo, hi), method="bounded",
                              options={"xatol": 1e-10})
        best = (float(res.x), -float(res.fun))
        return best if best[1] >= w[k] else (float(grid[k]), float(w[k]))

    def solve(self) -> dict[str, Any]:
        """The government's optimum: (theta, H) and everything it implies."""
        if self.regime == "certain_solvent":
            th, _ = self.best_theta(1.0)
            out = self.outcome(th, 1.0)
            return {k: float(x) for k, x in out.items()} | {"full_dilution": False}
        cands: list[tuple[float, float, float]] = []
        th_inf, w_inf = self.best_theta(np.inf)
        if self.regime == "certain_default":
            th1, w1 = self.best_theta(1.0)
            cands = [(w1, th1, 1.0), (w_inf, th_inf, np.inf)]
        else:
            a, b = self.v["r_low"], self.v["r_high"]
            hs = np.linspace(0.3 * a, 1.5 * b, 121)
            ths = np.linspace(1e-4, 0.999, 121)
            tg, hg = np.meshgrid(ths, hs)
            w = self.outcome(tg, hg)["welfare"]
            k = np.unravel_index(int(np.argmax(w)), w.shape)
            x0 = np.array([tg[k], hg[k]])
            res = minimize(lambda x: self._loss(x[0], x[1]) if 0 < x[0] < 1 and x[1] > 0
                           else 1e9, x0, method="Nelder-Mead",
                           options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 4000})
            th, h = (res.x if -res.fun >= w[k] else x0)
            cands = [(self.welfare(th, h), float(th), float(h)), (w_inf, th_inf, np.inf)]
        wbest, th, h = max(cands, key=lambda c: c[0])
        out = self.outcome(th, h)
        res_d = {k: float(x) for k, x in out.items()}
        res_d["full_dilution"] = bool(np.isinf(h))
        # Proposition 2: welfare with full dilution (default loss included) minus the best
        # welfare without default
        res_d["net_benefit_of_default"] = (float(w_inf - cands[0][0])
                                           if self.regime == "certain_default" else float("nan"))
        return res_d


class DoomLoopEngine(SteppedEngine):
    """Engine E11 for the sovereign-bank loop of bailouts (see the module docstring)."""

    code = "E11"
    default_max_steps = 100_000
    time_label = "Sweep points"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: DoomLoopRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, DoomLoopRule)
        v = self._values(params, rule)
        if not 0 < v["share"] < 1 or not 0 < v["gamma"] < 1:
            raise ValueError(f"{spec.id}: the factor share and gamma must lie strictly in (0, 1)")
        if v["m"] <= 1:
            raise ValueError(f"{spec.id}: the cost exponent m must exceed 1")
        if min(v["alpha"], v["beta"], v["k0"]) <= 0 or min(v["default_loss"], v["k_a"], v["n_d"], v["l1"]) < 0:
            raise ValueError(f"{spec.id}: alpha and beta must be positive and D, k_A, N_D, L1 "
                             "non-negative")
        if not 0 <= v["r_low"] < 1 < v["r_high"] or abs(v["r_low"] + v["r_high"] - 2) > 1e-9:
            raise ValueError(f"{spec.id}: the output shock must be uniform on [r_low, r_high] "
                             "with mean one")
        if v["points"] < 1 or v["points"] != int(v["points"]):
            raise ValueError(f"{spec.id}: the sweep needs a whole number of points")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        n = 1 if rule.sweep == "none" else int(v["points"])
        xs = (np.array([v["l1" if rule.sweep != "N_D" else "n_d"]]) if rule.sweep == "none"
              else np.linspace(v["sweep_from"], v["sweep_to"], n))
        return {"v": v, "xs": xs}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("swept value", "tax revenue T", "insolvency ratio H", "bailout T0",
                "bond price P0", "default probability", "welfare")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        state.data.update(done=0, results=[])

    def _row(self, state: SteppedState) -> list[float]:
        res = state.data["results"]
        if not res:
            return [float("nan")] * 7
        r = res[-1]
        h = r["H"] if np.isfinite(r["H"]) else float("nan")
        return [r["x"], r["T"], h, r["T0"], r["P0"], r["p_def"], r["welfare"]]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, rule, d = state.compiled.data, state.compiled.rule, state.data
        xs = c["xs"]
        x = float(xs[d["done"]])
        v = dict(c["v"])
        if rule.sweep == "L1":
            v["l1"] = x
        elif rule.sweep == "N_D":
            v["n_d"] = x
        r = Economy(v, rule.regime).solve()
        r["x"] = x
        r["cds"] = 1 - r["P0"]
        d["results"].append(r)
        d["done"] += 1
        state.time = float(d["done"])
        return "absorbed" if d["done"] >= xs.size else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        res = d["results"]
        out: dict[str, Any] = {"points": len(res), "theta_max": 1 - c["v"]["gamma"]}
        if res:
            last = res[-1]
            out.update({k: last[k] for k in ("theta", "T", "H", "T0", "P0", "p_def", "p_solv",
                                             "s0", "welfare", "full_dilution", "cds")})
            for k in ("x", "theta", "T", "H", "T0", "P0", "p_def", "welfare", "full_dilution",
                      "net_benefit_of_default"):
                out[f"sweep_{k}"] = [r.get(k, float("nan")) for r in res]
        return out

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        res = state.data["results"]
        return {k: np.array([r[k] for r in res], dtype=np.float64)
                for k in ("x", "theta", "T", "H", "T0", "P0", "p_def", "welfare")} if res else {}
