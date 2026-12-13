"""Engine E2, failures that spread through commonly held assets.

Executes :class:`~unde.spec.PortfolioContagionRule` (Caccioli, Shrestha,
Moore and Farmer, Sec. 2.1): banks hold assets; a bank whose assets have lost
more than its equity fails and sells all it holds; the sale lowers the prices
of those assets for every other holder.  One step is one round: all banks
that are insolvent at the current prices fail together, then prices are
computed anew.  Failure is permanent and prices only fall, so the banks that
have failed when nothing changes any more do not depend on the order in
which failures are processed.

The network is directed and two-sided: an arrow from each bank to every
asset it holds.  A node without outgoing arrows is an asset.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, PortfolioContagionRule
from .base import Compiled, check_nodes
from .stepped import SteppedEngine, SteppedState, generator

#: relative margin on the solvency condition.  A bank whose loss equals its
#: equity is solvent (the source's Eq. 5); the margin keeps that so when the
#: two sides differ only by rounding (a 35% fall of one of 7 equal holdings
#: against an equity of 1/20 of the total)
TIE_RTOL = 1e-12
#: share of the banks above which a cascade counts as global (the source's Sec. 4)
GLOBAL_SHARE = 0.05

SOLVENT, FAILED, ASSET, DEVALUED = 0, 1, 2, 3


def holdings(graph: Any, banks: int = 0) -> tuple[sp.csr_array, NDArray[np.bool_]]:
    """The nodes x nodes matrix of amounts held and the mask of bank nodes.

    ``banks`` > 0 says that the nodes 0..banks-1 are the banks and the others
    the assets.  With ``banks`` = 0 the number recorded by the generator
    ``bank_asset_random`` is used, and for any other network the banks are
    the nodes that hold something (a bank that holds nothing cannot be told
    from an asset nobody holds, and is then counted as an asset).

    Weighted links give the amounts.  Without weights every bank holds the
    total 1, split equally over its assets (the source's Sec. 3.3).
    """
    if graph.kind != "static" or not graph.directed:
        raise ValueError("needs a directed network with an arrow from each bank to every asset it holds")
    n = graph.n_nodes
    h = sp.csr_array(graph.to_scipy().astype(np.float64))
    if h.nnz and h.data.min() <= 0:
        raise ValueError("amounts held (link weights) must be positive")
    degree = np.diff(h.indptr)
    if banks == 0 and graph.spec is not None and graph.spec.generator == "bank_asset_random":
        banks = int(graph.spec.args["banks"])
    if banks:
        if not 0 < banks < n:
            raise ValueError(f"banks must lie between 1 and {n - 1}: the network has {n} nodes")
        is_bank = np.arange(n) < banks
        if np.any(degree[banks:] > 0) or (h.nnz and int(h.indices.min()) < banks):
            raise ValueError(f"with banks = {banks} every arrow must go from one of the nodes 0 to "
                             f"{banks - 1} (a bank) to one of the others (an asset)")
    else:
        is_bank = degree > 0
        held = np.zeros(n, np.bool_)
        held[h.indices] = True
        if np.any(is_bank & held):
            raise ValueError("a node either holds (a bank) or is held (an asset), not both")
        if not is_bank.any():
            raise ValueError("the network has no bank: no node holds anything")
    if graph.weights is None:
        h = sp.csr_array(sp.diags_array(1.0 / np.maximum(degree, 1)) @ h)
    return h, is_bank


class PortfolioContagionEngine(SteppedEngine):
    """Engine E2 for :class:`~unde.spec.PortfolioContagionRule`."""

    code = "E2"
    default_max_steps = 10_000_000  # a cascade needs at most as many rounds as there are banks
    time_label = "Round"
    allow_directed = True
    needs_directed = True
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, PortfolioContagionRule)
        if np.any(np.asarray(params[rule.leverage], np.float64) <= 0):
            raise ValueError(f"{spec.id}: {rule.leverage} must be positive")
        banks = float(params[rule.banks])
        if banks != int(banks):
            raise ValueError(f"{spec.id}: {rule.banks} must be a whole number")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, PortfolioContagionRule)
        try:
            h, is_bank = holdings(graph, int(params[rule.banks]))
        except ValueError as err:
            raise ValueError(f"{spec.id}: {err}") from None
        n = graph.n_nodes
        leverage = np.asarray(params[rule.leverage], np.float64)
        if leverage.ndim == 1 and leverage.size != n:
            raise ValueError(f"{spec.id}: {rule.leverage} needs one value per node ({n}), got {leverage.size}")
        invested = np.asarray(h.sum(axis=1), np.float64).ravel()
        total = np.asarray(h.sum(axis=0), np.float64).ravel()
        return {"h": h, "h_t": sp.csr_array(h.T), "is_bank": is_bank, "n_banks": int(is_bank.sum()),
                "equity": invested / np.broadcast_to(leverage, (n,)), "total": total,
                "impact": float(params[rule.impact]), "shock": float(params[rule.shock]),
                "side": str(params[rule.shock_side])}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("solvent bank", "failed bank", "asset", "devalued asset")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("failed_banks", "failed_share", "devalued_assets", "lowest_price")

    def _start_nodes(self, state: SteppedState, init: InitSpec) -> NDArray[np.int64]:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        if init.mode == "nodes":
            return check_nodes(init.nodes, n)
        if init.mode != "random":
            raise ValueError(f"init mode {init.mode!r} is not available for this model")
        pool = np.flatnonzero(c["is_bank"] if c["side"] == "bank" else ~c["is_bank"])
        if init.count > pool.size:
            raise ValueError(f"more initial nodes ({init.count}) than {c['side']} nodes ({pool.size})")
        drawn: NDArray[np.int64] = np.sort(
            state.data["rng"].choice(pool, size=init.count, replace=False)).astype(np.int64)
        return drawn

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        state.data["rng"] = generator(state.seed)
        start = self._start_nodes(state, init)
        failed = np.zeros(n, np.bool_)
        failed[start[c["is_bank"][start]]] = True
        base = np.ones(n)
        base[start[~c["is_bank"][start]]] = 1.0 - c["shock"]
        sold = c["h_t"] @ failed.astype(np.float64)
        state.data.update(failed=failed, base=base, sold=sold, failed_at=np.where(failed, 0.0, np.nan),
                          start=start)
        self._reprice(state)

    def _reprice(self, state: SteppedState) -> None:
        """Prices from what has been sold so far, and the node states that follow."""
        c, d = state.compiled.data, state.data
        share = np.divide(d["sold"], c["total"], out=np.zeros_like(d["sold"]), where=c["total"] > 0)
        d["price"] = d["base"] * np.exp(-c["impact"] * share)
        codes = np.where(c["is_bank"], np.where(d["failed"], FAILED, SOLVENT),
                         np.where(d["price"] < 1.0, DEVALUED, ASSET))
        state.codes = codes.astype(np.int8)

    def _insolvent(self, state: SteppedState) -> NDArray[np.bool_]:
        """Banks not yet failed whose loss at the current prices exceeds their equity."""
        c, d = state.compiled.data, state.data
        loss = c["h"] @ (1.0 - d["price"])
        out: NDArray[np.bool_] = c["is_bank"] & ~d["failed"] & (loss > c["equity"] * (1.0 + TIE_RTOL))
        return out

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        failed = int(d["failed"].sum())
        assets = ~c["is_bank"]
        return [float(failed), failed / c["n_banks"], float(np.count_nonzero(d["price"][assets] < 1.0)),
                float(d["price"][assets].min()) if assets.any() else 1.0]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        new = self._insolvent(state)
        if not new.any():
            # nothing fails: the step changes nothing and the run is over
            return "absorbed"
        state.time += 1.0
        d["failed"] |= new
        d["failed_at"][new] = state.time
        d["sold"] += c["h_t"] @ new.astype(np.float64)
        self._reprice(state)
        return None if self._insolvent(state).any() else "absorbed"

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        failed = int(d["failed"].sum())
        share = failed / c["n_banks"]
        assets = ~c["is_bank"]
        return {"n_banks": c["n_banks"], "n_assets": int(assets.sum()), "n_failed": failed,
                "failed_share": share, "global_cascade": float(share > GLOBAL_SHARE),
                "rounds": int(state.time),
                "lowest_price": float(d["price"][assets].min()) if assets.any() else 1.0}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        d = state.data
        # price: of an asset; for a bank, the value of its holdings over their initial value
        c = state.compiled.data
        invested = np.asarray(c["h"].sum(axis=1), np.float64).ravel()
        worth = np.divide(c["h"] @ d["price"], invested, out=np.ones_like(invested), where=invested > 0)
        return {"final_state": state.codes.copy(), "failed_at": d["failed_at"].copy(),
                "price": np.where(c["is_bank"], worth, d["price"])}
