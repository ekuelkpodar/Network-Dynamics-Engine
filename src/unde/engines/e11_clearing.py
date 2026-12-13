"""Engine E11: fixed-point clearing.

Executes :class:`~unde.spec.ClearingRule` specs: financial-contagion models in
which a set of payments or of distress levels is iterated until it is
consistent with the network of obligations.  One step of a run is one round
of the iteration.

The network is read the same way by every model of this engine: an edge
``u -> v`` of weight ``w`` means that **u owes v the amount w** (equivalently,
v has lent or invested ``w`` in u).  Losses therefore travel along the edges,
from a debtor to its creditors.  An unweighted edge is an obligation of 1; an
undirected edge is a pair of equal obligations in both directions.

* ``payments``  the fictitious default algorithm of Eisenberg & Noe (2001,
  Sec. 3.1) and its extension to default costs, the greatest clearing vector
  algorithm of Rogers & Veraart (2013, Definition 3.6).
* ``debtrank``  the DebtRank dynamics of Battiston et al. (2012, Methods,
  Eqs. 3-5).
* ``fire-sale``  payment clearing with one common asset marked to market,
  sold under a capital requirement and priced by an exponential demand curve
  (Cifuentes, Ferrucci & Shin 2005, Sec. 2).

One model reads the edges differently: for ``cross-holdings`` (Elliott, Golub &
Jackson 2014) the edge ``u -> v`` of weight ``w`` means that **v holds the
share w of u**.  Losses still travel along the edges, from the node that is
held to its holders.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ClearingRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

#: a node is insolvent when what it has is below what it owes by more than
#: RTOL times what it owes.  The margin only absorbs floating-point noise: a
#: node that is mathematically exactly able to pay (a common case, because
#: payments are conserved) must not be pushed into default by rounding.
RTOL = 1e-12

#: the payments of at most this many defaulting nodes are found by sparse LU
#: factorisation; larger systems are solved iteratively (BiCGSTAB) to a relative
#: residual of ITERATIVE_RTOL, with LU as the fallback.  LU is exact to rounding
#: but its cost grows steeply on large random networks.
DIRECT_LIMIT = 500
ITERATIVE_RTOL = 1e-13


#: the price iteration of ``fire-sale`` ends when one step changes the price
#: by less than this share of it
PRICE_RTOL = 1e-12


def solve_payments(lhs: sp.csc_array, rhs: NDArray[np.float64],
                   guess: NDArray[np.float64]) -> NDArray[np.float64]:
    """Solve ``lhs x = rhs`` for the payments of the defaulting nodes.

    Returns NaNs if the matrix is singular (the caller reports it)."""
    if rhs.size > DIRECT_LIMIT:
        x, info = spla.bicgstab(sp.csr_array(lhs), rhs, x0=guess, rtol=ITERATIVE_RTOL, atol=0.0,
                                maxiter=5_000)
        if info == 0 and np.linalg.norm(lhs @ x - rhs) <= 10.0 * ITERATIVE_RTOL * np.linalg.norm(rhs):
            return np.asarray(x, np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", spla.MatrixRankWarning)
        try:
            return np.atleast_1d(np.asarray(spla.spsolve(lhs, rhs), np.float64))
        except spla.MatrixRankWarning:
            return np.full(rhs.size, np.nan)


def node_vector(spec: ModelSpec, name: str, value: Any, n: int) -> NDArray[np.float64]:
    """A per-node parameter as a vector of length ``n`` (a single number applies to every node)."""
    arr = np.asarray(value, np.float64)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    if arr.shape != (n,):
        raise ValueError(f"{spec.id}: {name} must be one number or one number per node "
                         f"({n} nodes, got {arr.size})")
    return arr.copy()


def relative_liabilities(graph: Any) -> tuple[NDArray[np.float64], sp.csr_array]:
    """Total obligations of every node and the transpose of the relative
    liabilities matrix: ``pi_t[i, j]`` is the share of j's obligations owed to i
    (Eisenberg & Noe Eqs. 1-2; zero rows for nodes that owe nothing)."""
    a = graph.to_scipy()
    total = np.asarray(a.sum(axis=1), np.float64).ravel()
    inv = np.zeros_like(total)
    inv[total > 0] = 1.0 / total[total > 0]
    pi = sp.diags_array(inv) @ a
    return total, sp.csr_array(pi.T)


def default_round(owed: NDArray[np.float64], pi_t: sp.csr_array, e: NDArray[np.float64],
                  alpha: float, beta: float, paid: NDArray[np.float64],
                  insolvent: NDArray[np.bool_]) -> tuple[NDArray[np.float64], NDArray[np.bool_]] | None:
    """One pass of steps 2-5 of the greatest clearing vector algorithm
    (Rogers & Veraart, Definition 3.6); with alpha = beta = 1 it is one
    iteration of Eisenberg & Noe's fictitious default sequence (FDS).

    ``paid`` and ``insolvent`` are the payments and the default set of the
    pass before.  Returns the new payments and default set, or ``None`` when
    no further node defaults.  Raises ``ArithmeticError`` when the payments of
    the defaulting nodes are not determined.
    """
    # what each node has minus what it owes, if payments are as in the last round
    v = pi_t @ paid + e - owed
    marked = insolvent | (v < -RTOL * owed)
    if np.array_equal(marked, insolvent):
        return None
    bad = np.flatnonzero(marked)
    good = np.flatnonzero(~marked)
    # insolvent nodes pay x = alpha e + beta (receipts); solvent nodes pay in full
    from_good = pi_t[bad][:, good] @ owed[good]
    among_bad = pi_t[bad][:, bad]
    lhs = sp.eye_array(bad.size, format="csc") - beta * sp.csc_array(among_bad)
    rhs = alpha * e[bad] + beta * from_good
    x = solve_payments(lhs, rhs, paid[bad])
    if not np.all(np.isfinite(x)):
        raise ArithmeticError("the payments of the defaulting nodes are not determined (singular system)")
    p = owed.copy()
    p[bad] = x
    return p, marked


def clearing_vector(owed: NDArray[np.float64], pi_t: sp.csr_array,
                    e: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """The greatest clearing vector of Eisenberg & Noe for outside assets ``e``
    and the nodes that pay less than they owe (the fictitious default
    sequence run to its end)."""
    paid = owed.copy()
    insolvent = np.zeros(owed.size, np.bool_)
    while True:
        nxt = default_round(owed, pi_t, e, 1.0, 1.0, paid, insolvent)
        if nxt is None:
            return paid, insolvent
        paid, insolvent = nxt


def forced_sales(owed: NDArray[np.float64], pi_t: sp.csr_array, illiquid: NDArray[np.float64],
                 liquid: NDArray[np.float64], ratio: float, price: float) -> dict[str, NDArray[Any]]:
    """Balance sheets of all nodes at one price of the common asset
    (Cifuentes, Ferrucci & Shin 2005, Sec. 2).

    The payments are the clearing vector for outside assets
    ``price * illiquid + liquid`` (their Eqs. 2-3).  A node sells the smallest
    amounts that bring its equity up to ``ratio`` times its remaining assets,
    cash first (their Eq. 4 and Sec. 2.2): with assets a and equity q it sells
    cash t = a - q / ratio, at most all of it, and then
    s = (x - (1 - ratio) (receipts + price * illiquid) - liquid) / (ratio * price)
    units of the asset, at most all of them.
    """
    paid, insolvent = clearing_vector(owed, pi_t, price * illiquid + liquid)
    receipts = np.asarray(pi_t @ paid, np.float64)
    assets = price * illiquid + liquid + receipts
    equity = assets - paid
    equity[insolvent] = 0.0
    cash = np.clip(assets - equity / ratio, 0.0, liquid)
    need = (paid - (1.0 - ratio) * (receipts + price * illiquid) - liquid) / (ratio * price)
    sold = np.clip(need, 0.0, illiquid)
    # a need within rounding of zero is no sale: a node exactly at the required ratio keeps its asset
    sold[need <= RTOL * np.maximum(illiquid, 1.0)] = 0.0
    sold[insolvent] = illiquid[insolvent]
    return {"paid": paid, "insolvent": insolvent, "receipts": receipts, "equity": equity,
            "cash_sold": cash, "sold": sold}


class ClearingEngine(SteppedEngine):
    """Engine E11."""

    code = "E11"
    default_max_steps = 1_000_000
    time_label = "Round"
    substrate_kinds = ("static",)
    allow_directed = True

    # ---- parameters ------------------------------------------------------
    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ClearingRule)
        if rule.process == "cross-holdings":
            assert rule.integration is not None
            if not 0.0 <= float(params[rule.integration]) < 1.0:
                raise ValueError(f"{spec.id}: {rule.integration} must be at least 0 and below 1")
            return
        if rule.process == "fire-sale":
            assert rule.capital_ratio is not None and rule.initial_price is not None
            if not 0.0 < float(params[rule.capital_ratio]) < 1.0:
                raise ValueError(f"{spec.id}: {rule.capital_ratio} must be above 0 and below 1")
            if not 0.0 < float(params[rule.initial_price]) <= 1.0:
                raise ValueError(f"{spec.id}: {rule.initial_price} must be above 0 and at most 1")
            return
        if rule.process == "payments":
            for name in (rule.recovery_external, rule.recovery_interbank):
                if name is not None and not 0.0 < float(params[name]) <= 1.0:
                    raise ValueError(f"{spec.id}: {name} must be above 0 and at most 1")
        else:
            assert rule.equity is not None
            if np.any(np.asarray(params[rule.equity], np.float64) <= 0.0):
                raise ValueError(f"{spec.id}: {rule.equity} must be positive for every node")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ClearingRule)
        n = graph.n_nodes
        if rule.process == "cross-holdings":
            return self._check_holdings(spec, graph, params, rule)
        if graph.weights is not None and np.any(graph.weights < 0):
            raise ValueError(f"{spec.id}: amounts owed (edge weights) must not be negative")
        if rule.process == "fire-sale":
            assert (rule.illiquid is not None and rule.liquid is not None and rule.capital_ratio is not None
                    and rule.price_impact is not None and rule.initial_price is not None)
            owed, pi_t = relative_liabilities(graph)
            return {"owed": owed, "pi_t": pi_t,
                    "illiquid": node_vector(spec, rule.illiquid, params[rule.illiquid], n),
                    "liquid": node_vector(spec, rule.liquid, params[rule.liquid], n),
                    "ratio": float(params[rule.capital_ratio]),
                    "impact": float(params[rule.price_impact]),
                    "price0": float(params[rule.initial_price])}
        if rule.process == "payments":
            assert rule.external is not None
            owed, pi_t = relative_liabilities(graph)
            alpha = 1.0 if rule.recovery_external is None else float(params[rule.recovery_external])
            beta = 1.0 if rule.recovery_interbank is None else float(params[rule.recovery_interbank])
            return {"owed": owed, "pi_t": pi_t, "alpha": alpha, "beta": beta,
                    "e": node_vector(spec, rule.external, params[rule.external], n)}
        assert rule.equity is not None and rule.shock is not None and rule.value is not None
        equity = node_vector(spec, rule.equity, params[rule.equity], n)
        a = graph.to_scipy()
        # impact of debtor u on creditor v: min(1, amount / equity of v)  (Methods, "impact of i on j")
        cols = a.indices
        impact = sp.csr_array((np.minimum(1.0, a.data / equity[cols]), cols, a.indptr), shape=a.shape)
        if params[rule.value] == "lending":
            lent = np.asarray(a.sum(axis=0), np.float64).ravel()
            if lent.sum() <= 0:
                raise ValueError(f"{spec.id}: the network has no obligations, so economic value "
                                 "by lending is undefined")
            value = lent / lent.sum()
        else:
            value = np.full(n, 1.0 / n)
        return {"impact_t": sp.csr_array(impact.T), "value": value, "equity": equity,
                "psi": float(params[rule.shock])}

    def _check_holdings(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
                        rule: ClearingRule) -> dict[str, Any]:
        """Cross-holdings matrix C (C[i, j] the share of j held by i), the outside
        shares 1 - column sums, and a factorisation of I - C (Elliott, Golub &
        Jackson, Sec. I.A-I.B and III.A)."""
        assert (rule.asset is not None and rule.holdings is not None and rule.integration is not None
                and rule.threshold is not None and rule.failure_cost is not None
                and rule.threshold_rule is not None and rule.failure_cost_rule is not None)
        n = graph.n_nodes
        a = sp.csr_array(graph.to_scipy(), dtype=np.float64)
        if params[rule.holdings] == "edge-weights":
            if a.nnz and a.data.min() < 0:
                raise ValueError(f"{spec.id}: shares held (edge weights) must not be negative")
            held = np.asarray(a.sum(axis=1), np.float64).ravel()
            if np.any(held >= 1.0):
                raise ValueError(f"{spec.id}: the shares of a node held by other nodes (the weights "
                                 "of its outgoing edges) must add up to less than 1")
            c = sp.csc_array(a.T)
        else:
            # a share `integration` of every node that has holders, split evenly among them
            holders = np.diff(a.indptr).astype(np.float64)
            share = np.zeros(n)
            share[holders > 0] = float(params[rule.integration]) / holders[holders > 0]
            pattern = sp.csr_array((np.ones(a.nnz), a.indices, a.indptr), shape=a.shape)
            c = sp.csc_array((sp.diags_array(share) @ pattern).T)
        outside = 1.0 - np.asarray(c.sum(axis=0), np.float64).ravel()
        return {"c": c, "outside": outside, "lu": spla.splu(sp.csc_array(sp.eye_array(n, format="csc") - c)),
                "asset": node_vector(spec, rule.asset, params[rule.asset], n),
                "threshold": node_vector(spec, rule.threshold, params[rule.threshold], n),
                "cost": node_vector(spec, rule.failure_cost, params[rule.failure_cost], n),
                "shock": float(params[rule.shock]) if rule.shock is not None else 0.0,
                "threshold_rule": str(params[rule.threshold_rule]),
                "cost_rule": str(params[rule.failure_cost_rule])}

    @staticmethod
    def market_values(data: dict[str, Any], assets: NDArray[np.float64]) -> NDArray[np.float64]:
        """v = C^ (I - C)^-1 y, the dependency matrix A applied to ``assets``
        (Elliott, Golub & Jackson Eqs. 3 and 5 with D = I)."""
        return np.asarray(data["outside"] * data["lu"].solve(np.asarray(assets, np.float64)), np.float64)

    # ---- description -----------------------------------------------------
    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, ClearingRule)
        if rule.process == "payments":
            return ("solvent", "in default")
        if rule.process == "cross-holdings":
            return ("solvent", "failed")
        if rule.process == "fire-sale":
            return ("not selling", "selling", "in default")
        return ("undistressed", "distressed", "inactive")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        if compiled.rule.process == "payments":
            return (*self.states(compiled), "total payments", "shortfall")
        if compiled.rule.process == "cross-holdings":
            return (*self.states(compiled), "total value", "failure costs")
        if compiled.rule.process == "fire-sale":
            return (*self.states(compiled), "price", "units sold", "shortfall")
        return (*self.states(compiled), "induced distress")

    #: DebtRank starts from chosen nodes; payment clearing has no free initial condition
    init_modes = ("random", "nodes")

    def init_modes_for(self, rule: Any) -> tuple[str, ...]:
        return () if rule.process in ("payments", "fire-sale") else self.init_modes

    # ---- run -------------------------------------------------------------
    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled
        n = c.graph.n_nodes
        if c.rule.process == "cross-holdings":
            self._begin_holdings(state, init)
            return
        if c.rule.process == "fire-sale":
            state.codes = np.zeros(n, np.int8)
            state.data["price"] = c.data["price0"]
            self._mark_to_market(state)
            return
        if c.rule.process == "payments":
            state.codes = np.zeros(n, np.int8)
            state.data.update(p=c.data["owed"].copy(), insolvent=np.zeros(n, np.bool_),
                              level=np.full(n, np.nan), waves=0)
            return
        start = choose_nodes(init, n, generator(state.seed))
        h = np.zeros(n)
        h[start] = c.data["psi"]
        state.codes = np.zeros(n, np.int8)
        state.codes[start] = 1
        first = np.full(n, np.nan)
        first[start] = 0.0
        state.data.update(h=h, start=start, h0=h.copy(), first=first)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled, state.data
        assert state.codes is not None
        if c.rule.process == "cross-holdings":
            counts = np.bincount(state.codes, minlength=2)
            return [float(counts[0]), float(counts[1]), float(d["v"].sum()),
                    float(d["beta"][d["failed"]].sum())]
        if c.rule.process == "fire-sale":
            counts = np.bincount(state.codes, minlength=3)
            return [*(float(x) for x in counts), float(d["price"]), float(d["sold"].sum()),
                    float(c.data["owed"].sum() - d["paid"].sum())]
        if c.rule.process == "payments":
            counts = np.bincount(state.codes, minlength=2)
            paid = float(d["p"].sum())
            return [float(counts[0]), float(counts[1]), paid, float(c.data["owed"].sum()) - paid]
        counts = np.bincount(state.codes, minlength=3)
        return [*(float(x) for x in counts), self._debtrank(state)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        state.time = float(state.step + 1)
        if state.compiled.rule.process == "payments":
            return self._payments_round(state)
        if state.compiled.rule.process == "cross-holdings":
            return self._holdings_round(state)
        if state.compiled.rule.process == "fire-sale":
            return self._price_round(state)
        return self._debtrank_round(state)

    # ---- cross-holdings --------------------------------------------------
    def _begin_holdings(self, state: SteppedState, init: InitSpec) -> None:
        """Asset values after the shock, thresholds and failure costs
        (Elliott, Golub & Jackson Sec. III.B, steps 3-4)."""
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        start = choose_nodes(init, n, generator(state.seed))
        before = self.market_values(c, c["asset"])
        asset = c["asset"].copy()
        asset[start] *= 1.0 - c["shock"]
        vbar = c["threshold"] * before if c["threshold_rule"] == "share-of-initial-value" else c["threshold"]
        if c["cost_rule"] == "share-of-threshold":
            beta = c["cost"] * vbar
        elif c["cost_rule"] == "share-of-asset":
            beta = c["cost"] * asset
        else:
            beta = c["cost"].copy()
        state.codes = np.zeros(n, np.int8)
        state.data.update(start=start, asset=asset, before=before, vbar=vbar, beta=beta,
                          failed=np.zeros(n, np.bool_), v=self.market_values(c, asset),
                          level=np.full(n, np.nan), waves=0)

    def _holdings_round(self, state: SteppedState) -> str | None:
        """One step of the algorithm of Elliott, Golub & Jackson, Sec. II.B: with
        the failure costs of the nodes that have failed so far taken off their
        assets, every node whose value is below its threshold fails."""
        c, d = state.compiled.data, state.data
        # values only fall as costs are added, so the failed set can only grow;
        # the union keeps it so under rounding
        failed = d["failed"] | (d["v"] < d["vbar"] - RTOL * np.abs(d["vbar"]))
        if np.array_equal(failed, d["failed"]):
            return "absorbed"
        d["waves"] += 1
        d["level"][failed & ~d["failed"]] = float(d["waves"])
        d["failed"] = failed
        d["v"] = self.market_values(c, d["asset"] - np.where(failed, d["beta"], 0.0))
        assert state.codes is not None
        state.codes[failed] = 1
        return None

    # ---- fire sales ------------------------------------------------------
    def _mark_to_market(self, state: SteppedState) -> None:
        """Payments, sales and node states at the current price."""
        c, d = state.compiled.data, state.data
        try:
            d.update(forced_sales(c["owed"], c["pi_t"], c["illiquid"], c["liquid"], c["ratio"], d["price"]))
        except ArithmeticError as exc:
            raise RuntimeError(f"{state.compiled.spec.id}: {exc}") from exc
        assert state.codes is not None
        state.codes[:] = np.where(d["insolvent"], 2, np.where(d["sold"] > 0.0, 1, 0))

    def _price_round(self, state: SteppedState) -> str | None:
        """One step of the price adjustment of Cifuentes, Ferrucci & Shin,
        Sec. 2.3: the units sold at the current price set the next price
        (their Eq. 5), at which all balance sheets are valued again."""
        c, d = state.compiled.data, state.data
        price = float(np.exp(-c["impact"] * d["sold"].sum()))
        if abs(price - d["price"]) <= PRICE_RTOL * d["price"]:
            return "absorbed"
        d["price"] = price
        self._mark_to_market(state)
        return None

    def _payments_round(self, state: SteppedState) -> str | None:
        """One pass of the default algorithm (see :func:`default_round`)."""
        c, d = state.compiled.data, state.data
        try:
            nxt = default_round(c["owed"], c["pi_t"], c["e"], c["alpha"], c["beta"], d["p"], d["insolvent"])
        except ArithmeticError as exc:
            raise RuntimeError(f"{state.compiled.spec.id}: {exc}") from exc
        if nxt is None:
            return "absorbed"
        p, insolvent = nxt
        d["waves"] += 1
        d["level"][insolvent & ~d["insolvent"]] = float(d["waves"])
        d.update(p=p, insolvent=insolvent)
        assert state.codes is not None
        state.codes[insolvent] = 1
        return None

    def _debtrank_round(self, state: SteppedState) -> str | None:
        """Eqs. (3) and (4) of Battiston et al.: distress first, then states."""
        c, d = state.compiled.data, state.data
        codes = state.codes
        assert codes is not None
        active = codes == 1
        h = np.minimum(1.0, d["h"] + c["impact_t"] @ np.where(active, d["h"], 0.0))
        newly = (codes == 0) & (h > 0.0)
        codes[active] = 2
        codes[newly] = 1
        d["first"][newly] = state.time
        d["h"] = h
        return None if np.any(newly) else "absorbed"

    def _debtrank(self, state: SteppedState) -> float:
        """R of Eq. (5): value-weighted distress now minus value-weighted initial distress."""
        c, d = state.compiled.data, state.data
        return float(np.sum((d["h"] - d["h0"]) * c["value"]))

    # ---- results ---------------------------------------------------------
    def _values(self, state: SteppedState) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Receipts from other nodes, and the value of every node (Rogers &
        Veraart Definition 2.9: receipts plus outside assets minus payments
        for a node that pays in full, zero for a node in default)."""
        c, d = state.compiled.data, state.data
        receipts = np.asarray(c["pi_t"] @ d["p"], np.float64)
        value = np.where(d["insolvent"], 0.0, receipts + c["e"] - d["p"])
        return receipts, value

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        n = state.compiled.graph.n_nodes
        if state.compiled.rule.process == "cross-holdings":
            n_failed = int(np.count_nonzero(d["failed"]))
            return {"n_nodes": n, "n_failed": n_failed, "failed_fraction": n_failed / n,
                    "n_start_failed": int(np.count_nonzero(d["failed"][d["start"]])),
                    "n_rounds": int(d["waves"]), "total_value": float(d["v"].sum()),
                    "initial_total_value": float(d["before"].sum()),
                    "failure_costs": float(d["beta"][d["failed"]].sum())}
        if state.compiled.rule.process == "fire-sale":
            owed = float(c["owed"].sum())
            paid = float(d["paid"].sum())
            n_bad = int(np.count_nonzero(d["insolvent"]))
            held = float(c["illiquid"].sum())
            sold = float(d["sold"].sum())
            return {"n_nodes": n, "price": float(d["price"]), "units_sold": sold,
                    "sold_fraction": sold / held if held > 0 else 0.0,
                    "n_selling": int(np.count_nonzero((d["sold"] > 0.0) & ~d["insolvent"])),
                    "n_default": n_bad, "default_fraction": n_bad / n, "n_rounds": int(state.step),
                    "total_obligations": owed, "total_payments": paid, "shortfall": owed - paid,
                    "total_equity": float(d["equity"].sum())}
        if state.compiled.rule.process == "payments":
            receipts, value = self._values(state)
            bad = d["insolvent"]
            costs = float(np.sum((1.0 - c["alpha"]) * c["e"][bad] + (1.0 - c["beta"]) * receipts[bad]))
            n_bad = int(np.count_nonzero(bad))
            owed = float(c["owed"].sum())
            paid = float(d["p"].sum())
            return {"n_nodes": n, "n_default": n_bad, "default_fraction": n_bad / n,
                    "n_rounds": int(d["waves"]), "total_obligations": owed, "total_payments": paid,
                    "shortfall": owed - paid, "total_value": float(value.sum()),
                    "default_costs": costs}
        h = d["h"]
        others = np.ones(n, np.bool_)
        others[d["start"]] = False
        return {"n_nodes": n, "debtrank": self._debtrank(state),
                "initial_distress": float(np.sum(d["h0"] * c["value"])),
                "n_affected": int(np.count_nonzero(others & (h > 0.0))),
                "n_defaulted": int(np.count_nonzero(others & (h >= 1.0))),
                "n_rounds": int(state.step)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        if state.compiled.rule.process == "cross-holdings":
            return {"final_state": state.codes.copy(), "value": d["v"].copy(),
                    "initial_value": d["before"], "threshold": d["vbar"],
                    "failure_cost": d["beta"], "failure_round": d["level"].copy()}
        if state.compiled.rule.process == "fire-sale":
            with np.errstate(invalid="ignore", divide="ignore"):
                recovery = np.where(c["owed"] > 0, d["paid"] / c["owed"], np.nan)
            return {"final_state": state.codes.copy(), "payment": d["paid"].copy(),
                    "obligation": c["owed"], "recovery_rate": recovery, "equity": d["equity"].copy(),
                    "units_sold": d["sold"].copy(), "cash_sold": d["cash_sold"].copy()}
        if state.compiled.rule.process == "payments":
            _receipts, value = self._values(state)
            with np.errstate(invalid="ignore", divide="ignore"):
                recovery = np.where(c["owed"] > 0, d["p"] / c["owed"], np.nan)
            return {"final_state": state.codes.copy(), "payment": d["p"].copy(),
                    "obligation": c["owed"], "value": value, "recovery_rate": recovery,
                    "default_round": d["level"].copy()}
        return {"final_state": state.codes.copy(), "distress": d["h"].copy(),
                "initial_distress": d["h0"], "economic_value": c["value"],
                "first_distress_round": d["first"].copy()}
