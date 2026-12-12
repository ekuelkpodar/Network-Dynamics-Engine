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
        if graph.weights is not None and np.any(graph.weights < 0):
            raise ValueError(f"{spec.id}: amounts owed (edge weights) must not be negative")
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

    # ---- description -----------------------------------------------------
    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, ClearingRule)
        if rule.process == "payments":
            return ("solvent", "in default")
        return ("undistressed", "distressed", "inactive")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        if compiled.rule.process == "payments":
            return (*self.states(compiled), "total payments", "shortfall")
        return (*self.states(compiled), "induced distress")

    #: DebtRank starts from chosen nodes; payment clearing has no free initial condition
    init_modes = ("random", "nodes")

    def init_modes_for(self, rule: Any) -> tuple[str, ...]:
        return () if rule.process == "payments" else self.init_modes

    # ---- run -------------------------------------------------------------
    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled
        n = c.graph.n_nodes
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
        return self._debtrank_round(state)

    def _payments_round(self, state: SteppedState) -> str | None:
        """One pass of steps 2-5 of the greatest clearing vector algorithm
        (Rogers & Veraart, Definition 3.6); with alpha = beta = 1 it is one
        iteration of Eisenberg & Noe's fictitious default sequence (FDS)."""
        c, d = state.compiled.data, state.data
        owed, pi_t, e = c["owed"], c["pi_t"], c["e"]
        # what each node has minus what it owes, if payments are as in the last round
        v = pi_t @ d["p"] + e - owed
        insolvent = d["insolvent"] | (v < -RTOL * owed)
        if np.array_equal(insolvent, d["insolvent"]):
            return "absorbed"
        d["waves"] += 1
        d["level"][insolvent & ~d["insolvent"]] = float(d["waves"])
        bad = np.flatnonzero(insolvent)
        good = np.flatnonzero(~insolvent)
        # insolvent nodes pay x = alpha e + beta (receipts); solvent nodes pay in full
        from_good = pi_t[bad][:, good] @ owed[good]
        among_bad = pi_t[bad][:, bad]
        lhs = sp.eye_array(bad.size, format="csc") - c["beta"] * sp.csc_array(among_bad)
        rhs = c["alpha"] * e[bad] + c["beta"] * from_good
        x = solve_payments(lhs, rhs, d["p"][bad])
        if not np.all(np.isfinite(x)):
            raise RuntimeError(f"{state.compiled.spec.id}: the payments of the defaulting nodes "
                               "are not determined (singular system)")
        p = owed.copy()
        p[bad] = x
        d.update(p=p, insolvent=insolvent)
        assert state.codes is not None
        state.codes[bad] = 1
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
