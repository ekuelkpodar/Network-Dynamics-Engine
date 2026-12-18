"""Engine E3, propagation of trust and distrust (R. Guha, R. Kumar,
P. Raghavan and A. Tomkins, WWW 2004).

Executes :class:`~unde.spec.TrustDistrustRule` on the given network, links
directed from the user who judges to the user judged (an undirected link
counts as two judgments, signed separately).  Like the source's experiments
(Sec. 5), it never forms the whole matrix F: each trial masks one judgment
(i, j) and carries the row vector of i through K steps of C with that
judgment removed, by sparse matrix-vector products.  After each step the
masked judgments are predicted with the three roundings, so the series
show the prediction error against the number of steps (Table 4).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ..analytic_trust import gk_round_majority, gk_round_top
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, TrustDistrustRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

Floats = NDArray[np.float64]


class TrustDistrustEngine(SteppedEngine):
    """Engine E3 for trust and distrust propagation (see the module docstring)."""

    code = "E3"
    default_max_steps = 1_000
    time_label = "Step"
    allow_directed = True

    def _values(self, params: dict[str, Any], rule: TrustDistrustRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in
                ("direct", "cocitation", "transpose", "coupling", "steps", "gamma", "distrust", "trials")}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TrustDistrustRule)
        v = self._values(params, rule)
        if min(v["direct"], v["cocitation"], v["transpose"], v["coupling"]) < 0:
            raise ValueError(f"{spec.id}: the weights of the atomic propagations must not be negative")
        for k in ("steps", "trials"):
            if v[k] != int(v[k]) or v[k] < 1:
                raise ValueError(f"{spec.id}: {getattr(rule, k + '_param')} must be a whole number of at least 1")
        if not 0 <= v["distrust"] <= 1 or v["gamma"] <= 0:
            raise ValueError(f"{spec.id}: the distrust share must lie in [0, 1] and gamma be positive")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, TrustDistrustRule)
        s = sp.csr_array(graph.to_scipy(), dtype=np.float64)
        s.setdiag(0.0)
        s.eliminate_zeros()
        if s.nnz == 0:
            raise ValueError(f"{spec.id}: the network has no links")
        return {**self._values(params, rule), "s": s, "n": int(graph.n_nodes),
                "signed": bool(np.any(s.data < 0))}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("error with global rounding", "error with local rounding", "error with majority rounding",
                "balanced error with majority rounding")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, rule = state.compiled.data, state.compiled.rule
        assert isinstance(rule, TrustDistrustRule)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 510])))
        s = c["s"].copy()
        if c["signed"]:
            s.data = np.sign(s.data)
        else:
            s.data = np.where(rng.random(s.nnz) < c["distrust"], -1.0, 1.0)
        t = s.copy()
        t.data = (t.data > 0).astype(np.float64)
        t.eliminate_zeros()
        b = s if rule.propagation == "propagated" else t
        coo = s.tocoo()
        m = min(int(c["trials"]), s.nnz)
        pick = rng.choice(s.nnz, size=m, replace=False)
        ii, jj, ss = coo.row[pick].astype(np.int64), coo.col[pick].astype(np.int64), coo.data[pick]
        bt = np.asarray(b[ii, jj]).ravel()
        trust_idx, dis_idx = np.flatnonzero(ss > 0), np.flatnonzero(ss < 0)
        half = min(len(trust_idx), len(dis_idx))
        balanced = np.concatenate([rng.choice(dis_idx, half, replace=False),
                                   rng.choice(trust_idx, half, replace=False)]) if half else np.zeros(0, int)
        tau = float((s.data > 0).mean())
        rows = []
        for i, j in zip(ii, jj, strict=True):
            lo, hi = s.indptr[i], s.indptr[i + 1]
            cols, labs = s.indices[lo:hi].astype(np.int64), s.data[lo:hi].astype(np.int64)
            keep = cols != j
            cols, labs = cols[keep], labs[keep]
            rows.append((cols, labs, float((labs > 0).mean()) if len(labs) else tau))
        v = np.zeros((m, c["n"]))
        v[np.arange(m), ii] = 1.0
        state.data.update(s=s, b=b, bT=sp.csr_array(b.T), sT=sp.csr_array(s.T), ii=ii, jj=jj, ss=ss, bt=bt,
                          V=v, F=np.zeros((m, c["n"])), balanced=balanced, tau=tau, rows=rows,
                          fallback=1 if tau >= 0.5 else -1, pred=np.zeros((3, m)), err=[np.nan] * 4)

    def _apply(self, state: SteppedState, v: Floats) -> Floats:
        """V C with each row's own judgment masked."""
        c, d = state.compiled.data, state.data
        ii, jj, bt, r = d["ii"], d["jj"], d["bt"], np.arange(len(d["ii"]))
        x = np.asarray((d["bT"] @ v.T).T)  # V B
        x[r, jj] -= v[r, ii] * bt
        y = np.asarray((d["b"] @ v.T).T)  # V B^T
        y[r, ii] -= v[r, jj] * bt
        out = c["direct"] * x + c["transpose"] * y
        if c["cocitation"]:
            co = np.asarray((d["bT"] @ y.T).T)  # V B^T B
            co[r, jj] -= y[r, ii] * bt
            out += c["cocitation"] * co
        if c["coupling"]:
            cp = np.asarray((d["b"] @ x.T).T)  # V B B^T
            cp[r, ii] -= x[r, jj] * bt
            out += c["coupling"] * cp
        res: Floats = out
        return res

    def _row(self, state: SteppedState) -> list[float]:
        return list(state.data["err"])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d, rule = state.compiled.data, state.data, state.compiled.rule
        assert isinstance(rule, TrustDistrustRule)
        k = state.step + 1
        v = self._apply(state, d["V"])
        if rule.iteration == "eig":  # only the order within each row matters: rescale to stay finite
            top = np.abs(v).max(axis=1, keepdims=True)
            v = v / np.where(top > 0, top, 1.0)
        d["V"] = v
        if rule.propagation == "one-step":
            r = np.arange(len(d["ii"]))
            pk = np.asarray((d["sT"] @ v.T).T)  # V (T - D)
            pk[r, d["jj"]] -= v[r, d["ii"]] * d["ss"]
        else:
            pk = v
        d["F"] = pk if rule.iteration == "eig" else d["F"] + c["gamma"] ** k * pk
        if not np.all(np.isfinite(d["F"])):
            return "diverged"
        self._predict(state)
        state.time = float(k)
        return "absorbed" if k >= int(c["steps"]) else None

    def _predict(self, state: SteppedState) -> None:
        d = state.data
        pred = d["pred"]
        for t, (i, j) in enumerate(zip(d["ii"], d["jj"], strict=True)):
            row = d["F"][t]
            cols, labs, tau_i = d["rows"][t]
            pred[0, t] = gk_round_top(row, int(j), int(i), d["tau"])
            pred[1, t] = gk_round_top(row, int(j), int(i), tau_i)
            pred[2, t] = gk_round_majority(row, int(j), cols, labs, d["fallback"])
        wrong = pred != d["ss"][None, :]
        bal = d["balanced"]
        d["err"] = [float(wrong[0].mean()), float(wrong[1].mean()), float(wrong[2].mean()),
                    float(wrong[2, bal].mean()) if len(bal) else float("nan")]

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        e = d["err"]
        wrong = d["pred"] != d["ss"][None, :]
        bal = d["balanced"]
        return {"trials": len(d["ii"]), "balanced_trials": len(bal),
                "distrust_share": float((d["s"].data < 0).mean()),
                "always_trust_error": float((d["ss"] < 0).mean()),
                "error_global": e[0], "error_local": e[1], "error_majority": e[2],
                "balanced_error_global": float(wrong[0, bal].mean()) if len(bal) else float("nan"),
                "balanced_error_local": float(wrong[1, bal].mean()) if len(bal) else float("nan"),
                "balanced_error_majority": e[3], "steps": int(state.time)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """One row per masked judgment: judge, judged, true sign, predictions."""
        d = state.data
        p = d["pred"].astype(np.int64)
        return {"judge": d["ii"].copy(), "judged": d["jj"].copy(), "sign": d["ss"].astype(np.int64),
                "global": p[0], "local": p[1], "majority": p[2]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        n = d["s"].shape[0]
        wrong = np.zeros(n)
        np.add.at(wrong, d["ii"], (d["pred"][2] != d["ss"]).astype(np.float64))
        return {"net_trust_received": np.asarray(d["s"].sum(axis=0)).ravel(),
                "majority_errors_as_judge": wrong}
