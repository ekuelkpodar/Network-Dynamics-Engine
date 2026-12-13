"""Engine E11 for banks that hold deposits in one another and face a
liquidity shock (Allen & Gale, 'Financial Contagion').

Executes :class:`~unde.spec.DepositRunRule`.  The network is read as by the
other models of this engine: an edge ``u -> v`` of weight ``w`` means that
**u owes v the amount w**: bank v holds ``w`` units of deposits in bank u.
(The arrows of the source's Figs. 1-5 point the other way, from the holder of
a deposit to the bank it is held in.)  An unweighted edge is a deposit of the
size given by the rule's ``deposit`` parameter; an undirected edge is a pair
of equal deposits in both directions.  Deposits are bought with deposits
(source, Secs. 4.1 and 8.3), so every bank must hold as much in other banks
as other banks hold in it.

Every bank (a region of the source) has one unit of deposits from its own
consumers, y in the short asset and x = 1 - y in the long asset, which returns
R at date 2 or the scrap value r at date 1.  It has promised c1 = y / gamma at
date 1 and c2 = R x / (1 - gamma) at date 2.  The run is the continuation at
date 1 in the source's state S-bar: the share gamma of consumers withdraws in
every bank, gamma + epsilon in the banks where the run starts.  Liquidity is
short overall, so every bank withdraws all its deposits in other banks
(source, proof of Proposition 2, Step 1).

With q_j the value of a unit of deposits in bank j (c1 unless j is
bankrupt), bank i needs

    need_i = (omega_i - gamma) c1 + sum_j z_ij (c1 - q_j)

from its long asset, z_ij being its deposits in j.  It is *solvent* when
need_i <= 0, *insolvent* when 0 < need_i <= b(omega_i), the buffer
b(omega) = r (x - (1 - omega) c1 / R) (Sec. 5.3), and *bankrupt* beyond that.
A bankrupt bank liquidates everything and pays every depositor, consumer or
bank, the same per unit (Eq. 7):

    q_i = (y + r x + sum_j z_ij q_j) / (1 + deposits other banks hold in i).

One step of a run adds the banks that the present values bankrupt and solves
Eq. 7 for all bankrupt banks together.  Values only fall, so the set only
grows, and the run ends at the equilibrium with the fewest bankruptcies.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ..analytic_banking import deposit_run_contract
from ..run.config import InitSpec, StopSpec
from ..spec import DepositRunRule, ModelSpec
from .base import Compiled
from .e11_clearing import RTOL, solve_payments
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

SOLVENT, INSOLVENT, BANKRUPT = 0, 1, 2

Arr = NDArray[np.float64]


def liquidation_values(held: sp.csr_array, issued: Arr, bankrupt: NDArray[np.bool_], own: float,
                       c1: float, guess: Arr) -> Arr:
    """Value of a unit of deposits in every bank when the banks in
    ``bankrupt`` are bankrupt: c1 elsewhere, and the solution of Eq. 7 for the
    bankrupt banks together.  ``held[i, j]`` is what i holds in j, ``issued``
    what other banks hold in each bank and ``own`` the liquidation value y + r x
    of a bank's own assets."""
    q = np.full(issued.size, c1)
    bad = np.flatnonzero(bankrupt)
    if not bad.size:
        return q
    good = np.flatnonzero(~bankrupt)
    lhs = sp.diags_array(1.0 + issued[bad], format="csc") - sp.csc_array(held[bad][:, bad])
    rhs = own + c1 * np.asarray(held[bad][:, good].sum(axis=1), np.float64).ravel()
    x = solve_payments(sp.csc_array(lhs), rhs, guess[bad])
    if not np.all(np.isfinite(x)):
        raise ArithmeticError("the values of the bankrupt banks are not determined (singular system)")
    q[bad] = x
    return q


class DepositRunEngine(SteppedEngine):
    """Engine E11 for :class:`~unde.spec.DepositRunRule`."""

    code = "E11"
    default_max_steps = 10_000_000  # a run needs at most as many rounds as there are banks
    time_label = "Round"
    substrate_kinds = ("static",)
    allow_directed = True
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, DepositRunRule)
        big_r, r = float(params[rule.long_return]), float(params[rule.scrap_value])
        gamma, y = float(params[rule.early_fraction]), float(params[rule.short_asset])
        eps = float(params[rule.shock])
        if not 0.0 < gamma < 1.0 or not 0.0 < y < 1.0:
            raise ValueError(f"{spec.id}: {rule.early_fraction} and {rule.short_asset} must lie "
                             "strictly between 0 and 1")
        if not big_r > 1.0:
            raise ValueError(f"{spec.id}: {rule.long_return} must be above 1 (the long asset pays "
                             "more than storage)")
        if not 0.0 <= r <= 1.0:
            raise ValueError(f"{spec.id}: {rule.scrap_value} must lie between 0 and 1")
        if not 0.0 <= eps <= 1.0 - gamma:
            raise ValueError(f"{spec.id}: {rule.shock} must lie between 0 and 1 - {rule.early_fraction}")
        if float(params[rule.deposit]) < 0.0:
            raise ValueError(f"{spec.id}: {rule.deposit} must not be negative")
        c1, c2 = deposit_run_contract(gamma, y, big_r)
        if c1 > c2:
            raise ValueError(f"{spec.id}: the contract pays more early ({c1:.4g}) than late ({c2:.4g}), "
                             "so every late consumer would withdraw early (the source's incentive "
                             f"constraint 5): lower {rule.short_asset}")
        if not big_r * c1 > r * c2:
            raise ValueError(f"{spec.id}: the long asset must be the dearest source of liquidity, "
                             "R / r > c2 / c1 (the source's condition 6): lower "
                             f"{rule.scrap_value}")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, DepositRunRule)
        a = sp.csr_array(graph.to_scipy(), dtype=np.float64)
        if graph.weights is None:
            a = a * float(params[rule.deposit])
        elif a.nnz and a.data.min() < 0:
            raise ValueError(f"{spec.id}: deposits (edge weights) must not be negative")
        if a.diagonal().any():
            raise ValueError(f"{spec.id}: a bank cannot hold deposits in itself (self-loop)")
        issued = np.asarray(a.sum(axis=1), np.float64).ravel()
        held = sp.csr_array(a.T)
        holds = np.asarray(held.sum(axis=1), np.float64).ravel()
        if not np.allclose(issued, holds, rtol=1e-9, atol=1e-12):
            i = int(np.argmax(np.abs(issued - holds)))
            raise ValueError(
                f"{spec.id}: every bank must hold as much in other banks as other banks hold in "
                f"it, because deposits are paid for with deposits (node {i} holds {holds[i]:.6g} "
                f"and has issued {issued[i]:.6g}). An undirected network, or a directed one in "
                "which every node has as much weight coming in as going out, satisfies this")
        big_r, r = float(params[rule.long_return]), float(params[rule.scrap_value])
        gamma, y = float(params[rule.early_fraction]), float(params[rule.short_asset])
        c1, c2 = deposit_run_contract(gamma, y, big_r)
        return {"held": held, "issued": issued, "R": big_r, "r": r, "gamma": gamma, "y": y,
                "x": 1.0 - y, "c1": c1, "c2": c2, "eps": float(params[rule.shock])}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("solvent", "insolvent", "bankrupt")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "long asset liquidated", "lowest deposit value")

    # ---- run -------------------------------------------------------------
    def _assess(self, state: SteppedState) -> NDArray[np.bool_]:
        """Needs and states at the present deposit values; returns the banks
        that these values bankrupt and that are not bankrupt yet."""
        c, d = state.compiled.data, state.data
        need = (d["omega"] - c["gamma"]) * c["c1"] + np.asarray(c["held"] @ (c["c1"] - d["q"]), np.float64)
        scale = c["c1"] * (1.0 + c["issued"])
        new: NDArray[np.bool_] = ~d["bankrupt"] & (need > d["buffer"] + RTOL * scale)
        d["need"] = need
        codes = np.where(d["bankrupt"], BANKRUPT, np.where(need > RTOL * scale, INSOLVENT, SOLVENT))
        state.codes = codes.astype(np.int8)
        return new

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        start = choose_nodes(init, n, generator(state.seed))
        omega = np.full(n, c["gamma"])
        omega[start] += c["eps"]
        buffer = c["r"] * (c["x"] - (1.0 - omega) * c["c1"] / c["R"])
        state.data.update(start=start, omega=omega, buffer=buffer, q=np.full(n, c["c1"]),
                          bankrupt=np.zeros(n, np.bool_), level=np.full(n, np.nan), waves=0)
        state.data["pending"] = self._assess(state)

    def _liquidated(self, state: SteppedState) -> Arr:
        """Units of the long asset each bank liquidates at date 1: all of it
        when bankrupt, otherwise what covers its need at the scrap value."""
        c, d = state.compiled.data, state.data
        part = np.zeros_like(d["need"])
        if c["r"] > 0.0:
            part = np.maximum(d["need"], 0.0) / c["r"]
        return np.asarray(np.where(d["bankrupt"], c["x"], np.minimum(part, c["x"])), np.float64)

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        counts = np.bincount(state.codes, minlength=3)
        return [*(float(k) for k in counts), float(self._liquidated(state).sum()),
                float(state.data["q"].min())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        new = d["pending"]
        if not new.any():
            return "absorbed"
        state.time += 1.0
        d["waves"] += 1
        d["bankrupt"] = d["bankrupt"] | new
        d["level"][new] = float(d["waves"])
        try:
            d["q"] = liquidation_values(c["held"], c["issued"], d["bankrupt"], c["y"] + c["r"] * c["x"],
                                        c["c1"], d["q"])
        except ArithmeticError as exc:
            raise RuntimeError(f"{state.compiled.spec.id}: {exc}") from exc
        d["pending"] = self._assess(state)
        return None if d["pending"].any() else "absorbed"

    # ---- results ---------------------------------------------------------
    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        assert state.codes is not None
        n = state.codes.size
        counts = np.bincount(state.codes, minlength=3)
        others = np.ones(n, np.bool_)
        others[d["start"]] = False
        n_bankrupt = int(counts[BANKRUPT])
        return {"n_nodes": n, "n_solvent": int(counts[SOLVENT]), "n_insolvent": int(counts[INSOLVENT]),
                "n_bankrupt": n_bankrupt, "bankrupt_fraction": n_bankrupt / n,
                "n_bankrupt_others": int(np.count_nonzero(d["bankrupt"] & others)),
                "contagion": float(np.any(d["bankrupt"] & others)),
                "n_rounds": int(d["waves"]), "long_asset_liquidated": float(self._liquidated(state).sum()),
                "lowest_deposit_value": float(d["q"].min())}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        sold = self._liquidated(state)
        # what a consumer who waits gets at date 2 (nothing is left in a bankrupt bank)
        waiting = 1.0 - d["omega"]
        late = np.divide(c["R"] * (c["x"] - sold), waiting, out=np.zeros_like(sold),
                         where=~d["bankrupt"] & (waiting > 0.0))
        return {"final_state": state.codes.copy(), "deposit_value": d["q"].copy(),
                "need": d["need"].copy(), "buffer": d["buffer"].copy(),
                "long_asset_liquidated": sold, "late_consumption": late,
                "early_share": d["omega"].copy(), "bankruptcy_round": d["level"].copy()}
