"""D14 backend ``gnn-sr``: a graph network, then symbolic regression on its messages (Cranmer et al. 2020).

On the known graph, a small message-passing network is trained to predict ``ds_i/dt``:

    m_ij = phi_e(s_i, s_j)  in R^K,        ds_i/dt ~ phi_v(s_i, sum_j w_ij m_ij) (+ a per-node constant)

with an L1 penalty on the messages, so that (if the true coupling is one function g) one
message component carries it. The component with the largest variance over the edges
is then fitted by the existing symbolic-regression backends of D11 (templates, sparse
library, gplearn when installed) over ``s_i``, ``s_j`` and ``s_j - s_i``; the simplest
candidate whose R^2 is within 0.01 of the best is taken.

A message is only determined up to an invertible map, so the fitted expression is
reduced to a *shape*: additive constants and an overall factor are removed. That term is
added to D14's coupling library, where STLSQ fits its coefficient beside the other
terms and forward simulation ranks the systems: the GNN proposes, D14 decides. The
result records the proposal, the message sparsity and the SR fit.

Needs PyTorch (optional extra ``gnn``); without it the backend is ``unavailable``. The
network is trained from scratch, seeded, on one thread with deterministic algorithms; no
weights are downloaded. One state only.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...expressions import (
    Binary,
    Const,
    Expr,
    ExpressionError,
    Unary,
    Var,
    complexity,
    free_constants,
    parse,
)
from ...expressions import to_infix as _infix
from .common import NodeGraph

FloatArray = NDArray[np.float64]

K_MESSAGES = 4
HIDDEN = 32
STEPS = 1500
LR = 3e-3
L1 = 0.1
MAX_TIMES = 100
#: a message component needs this share of the message variance to count as "the" coupling
SPARSE_SHARE = 0.9
SR_MIN_R2 = 0.9
SR_ROWS = 4000
#: candidates within this much of the best R^2 count as equally good
SR_R2_TOLERANCE = 0.01


def available() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
    except ImportError as e:
        return False, f"PyTorch is not installed (optional extra 'gnn'): {e}"
    return True, ""


@dataclass
class GnnSrResult:
    proposal: str | None
    proposal_expr: dict[str, Any] | None
    sr_expression: str | None
    sr_r2: float | None
    message_variance_share: list[float]
    sparse: bool
    train_loss: float
    fit_r2: float
    candidates: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[tuple[str, str]] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {"proposal": self.proposal, "proposal_expr": self.proposal_expr, "sr_expression": self.sr_expression,
                "sr_r2": self.sr_r2, "message_variance_share": self.message_variance_share, "sparse": self.sparse,
                "train_loss": self.train_loss, "network_r2": self.fit_r2, "sr_candidates": self.candidates,
                "settings": self.settings, "seconds": self.seconds,
                "method": "message-passing network with L1-sparse messages (Cranmer et al. 2020), then symbolic "
                          "regression of the dominant message component; the term's shape is proposed to D14"}


def _strip_factor(expr: Expr) -> Expr:
    while True:
        if isinstance(expr, Unary) and expr.op == "neg":
            expr = expr.arg
        elif isinstance(expr, Binary) and expr.op == "mul" and isinstance(expr.left, Const):
            expr = expr.right
        elif isinstance(expr, Binary) and expr.op in ("mul", "div") and isinstance(expr.right, Const):
            expr = expr.left
        else:
            return expr


def _terms(expr: Expr, sign: int = 1) -> list[tuple[int, Expr]]:
    if isinstance(expr, Binary) and expr.op in ("add", "sub"):
        return _terms(expr.left, sign) + _terms(expr.right, sign if expr.op == "add" else -sign)
    if isinstance(expr, Unary) and expr.op == "neg":
        return _terms(expr.arg, -sign)
    return [(sign, expr)]


def shape(expr: Expr) -> Expr:
    """``expr`` without additive constants and without an overall constant factor or sign.

    A sum is flattened and its constant terms dropped; a single remaining term loses its
    constant factor. Coefficients between several remaining terms are kept (they are the
    shape).
    """
    parts = [(sg, t) for sg, t in _terms(_strip_factor(expr)) if not isinstance(t, Const)]
    if not parts:
        return _strip_factor(expr)
    if len(parts) == 1:
        return _strip_factor(parts[0][1])
    out: Expr = parts[0][1] if parts[0][0] > 0 else Unary("neg", parts[0][1])
    for sg, t in parts[1:]:
        out = Binary("add" if sg > 0 else "sub", out, t)
    return out


def _rename(expr: Expr, state: str) -> Expr:
    text = _infix(expr)
    for old, new in (("dx", f"({state}_j - {state}_i)"), ("xi", f"{state}_i"), ("xj", f"{state}_j")):
        text = _replace_name(text, old, new)
    return parse(text, variables={f"{state}_i", f"{state}_j"})


def _replace_name(text: str, old: str, new: str) -> str:
    import re

    return re.sub(rf"(?<![A-Za-z0-9_]){old}(?![A-Za-z0-9_])", new, text)


def _train(xi: FloatArray, xj: FloatArray, w: FloatArray, rows: NDArray[np.int64], x_node: FloatArray,
           y: FloatArray, n_nodes: int, per_node: bool, seed: int, steps: int,
           check: Callable[[], None]) -> tuple[FloatArray, float, float]:
    """Train; return the messages of every (time, edge) row, the final loss and the R^2 of the fit."""
    import torch

    prev_threads = torch.get_num_threads()
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        g = torch.Generator().manual_seed(int(seed))
        torch.manual_seed(int(seed))
        n_t, _n_e = xi.shape
        edge_in = torch.tensor(np.stack([xi, xj], axis=-1), dtype=torch.float64)  # (T, E, 2)
        node_in = torch.tensor(x_node, dtype=torch.float64)  # (T, N)
        target = torch.tensor(y, dtype=torch.float64)  # (T, N)
        weights = torch.tensor(w, dtype=torch.float64)
        index = torch.tensor(rows, dtype=torch.int64)

        def mlp(n_in: int, n_out: int) -> Any:
            layers = [torch.nn.Linear(n_in, HIDDEN), torch.nn.SiLU(), torch.nn.Linear(HIDDEN, HIDDEN),
                      torch.nn.SiLU(), torch.nn.Linear(HIDDEN, n_out)]
            for layer in layers:
                if isinstance(layer, torch.nn.Linear):
                    bound = 1.0 / np.sqrt(layer.in_features)
                    with torch.no_grad():
                        layer.weight.uniform_(-bound, bound, generator=g)
                        layer.bias.uniform_(-bound, bound, generator=g)
            return torch.nn.Sequential(*layers).double()

        phi_e, phi_v = mlp(2, K_MESSAGES), mlp(1 + K_MESSAGES, 1)
        bias = torch.nn.Parameter(torch.zeros(n_nodes, dtype=torch.float64))
        params = list(phi_e.parameters()) + list(phi_v.parameters()) + ([bias] if per_node else [])
        opt = torch.optim.Adam(params, lr=LR)

        def forward() -> tuple[Any, Any]:
            msg = phi_e(edge_in)  # (T, E, K)
            agg = torch.zeros(n_t, n_nodes, K_MESSAGES, dtype=torch.float64)
            agg = agg.index_add(1, index, msg * weights[None, :, None])
            pred = phi_v(torch.cat([node_in[..., None], agg], dim=-1))[..., 0]
            if per_node:
                pred = pred + bias[None, :]
            return pred, msg

        loss_v = float("nan")
        for step in range(steps):
            if step % 100 == 0:
                check()
            opt.zero_grad()
            pred, msg = forward()
            loss = torch.mean((pred - target) ** 2) + L1 * torch.mean(torch.abs(msg))
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
            loss_v = float(loss.detach())
        with torch.no_grad():
            pred, msg = forward()
            resid = float(torch.mean((pred - target) ** 2))
            var = float(torch.var(target))
        return msg.numpy().astype(np.float64), loss_v, 1.0 - resid / var if var > 0 else float("nan")
    finally:
        torch.set_num_threads(prev_threads)
        torch.use_deterministic_algorithms(prev_det)


def _sr(xi: FloatArray, xj: FloatArray, m: FloatArray, seed: int,
        check: Callable[[], None]) -> tuple[list[dict[str, Any]], Expr | None, float | None]:
    from ..symbolic import gplearn_backend
    from ..symbolic.common import fit_constants, predict, rmse
    from ..symbolic.sparse import fit_sparse
    from ..symbolic.templates import fit_templates

    env = {"xi": xi, "xj": xj, "dx": xj - xi}
    inputs = ["xi", "xj", "dx"]
    cands = fit_templates(env, m, inputs, set(), set(), check=check)
    # the sparse library gets s_i and s_j only: with s_j - s_i as well its columns are exactly collinear
    cands += fit_sparse(env, m, ["xi", "xj"], set(), set(), check=check)
    ok, _ = gplearn_backend.available()
    if ok:
        cands += gplearn_backend.fit_gplearn(env, m, inputs, seed, population=300, generations=10, check=check)
    rows: list[dict[str, Any]] = []
    exprs: list[Expr] = []
    sd = float(np.std(m)) or 1.0
    for c in cands:
        try:
            e = fit_constants(c.expr, env, m)
            with np.errstate(all="ignore"):
                r = rmse(predict(e, env, m.size), m)
        except (ExpressionError, ValueError, FloatingPointError):
            continue
        if not np.isfinite(r):
            continue
        exprs.append(e)
        rows.append({"expression": _infix(e), "backend": c.backend, "rmse": r, "r2": 1.0 - (r / sd) ** 2,
                     "complexity": complexity(e), "n_constants": len(free_constants(e))})
    if not rows:
        return [], None, None
    # the simplest candidate within SR_R2_TOLERANCE of the best R^2 (a message is smooth but not exactly a
    # formula, so a relative-RMSE rule would favour long expressions fitting the network's own wiggles)
    best_r2 = max(r["r2"] for r in rows)
    close = [i for i, r in enumerate(rows) if r["r2"] >= best_r2 - SR_R2_TOLERANCE]
    k = min(close, key=lambda i: (rows[i]["complexity"], rows[i]["n_constants"], rows[i]["rmse"], i))
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["rmse"], rows[i]["complexity"]))[:10]
    if k not in order:
        order = [k, *order[:9]]
    return [rows[i] | {"chosen": i == k} for i in order], exprs[k], float(rows[k]["r2"])


def propose(x: FloatArray, xdot: FloatArray, graph: NodeGraph, state: str, *, per_node: bool, seed: int,
            steps: int = STEPS, check: Callable[[], None] = lambda: None) -> GnnSrResult:
    """Train on ``x`` and ``xdot`` (n_times, n_nodes) of one state and propose a coupling term."""
    t0 = time.perf_counter()
    ok, why = available()
    if not ok:
        raise RuntimeError(why)
    if graph.n_edges == 0:
        raise ValueError("gnn-sr needs a graph with edges")
    n_t = x.shape[0]
    take = np.unique(np.linspace(0, n_t - 1, min(n_t, MAX_TIMES)).round().astype(np.int64))
    xs, ys = x[take], xdot[take]
    mu, sd = float(np.mean(xs)), float(np.std(xs)) or 1.0
    ysd = float(np.std(ys)) or 1.0
    z = (xs - mu) / sd
    rows, cols = graph.rows, graph.indices
    zi, zj = z[:, rows], z[:, cols]
    msg, loss, r2 = _train(zi, zj, graph.weight_array(), rows, z, ys / ysd, graph.n_nodes, per_node, seed, steps,
                           check)
    var = msg.reshape(-1, K_MESSAGES).var(axis=0)
    share = (var / var.sum()).tolist() if var.sum() > 0 else [0.0] * K_MESSAGES
    top = int(np.argmax(var))
    warnings: list[tuple[str, str]] = []
    sparse = max(share) >= SPARSE_SHARE
    if not sparse:
        warnings.append(("messages-not-sparse", (
            f"the largest message component carries {max(share):.0%} of the message variance (below "
            f"{SPARSE_SHARE:.0%}): the coupling may need more than one function, and only the largest component "
            "is fitted")))
    # SR in original units of the states
    xi_o, xj_o, m = xs[:, rows].reshape(-1), xs[:, cols].reshape(-1), msg[..., top].reshape(-1)
    if m.size > SR_ROWS:
        pick = np.random.default_rng([seed, 11]).choice(m.size, SR_ROWS, replace=False)
        pick.sort()
        xi_o, xj_o, m = xi_o[pick], xj_o[pick], m[pick]
    cands, best, sr_r2 = _sr(xi_o, xj_o, m, seed, check)
    proposal_expr: Expr | None = None
    if best is not None:
        try:
            proposal_expr = _rename(shape(best), state)
        except ExpressionError:
            proposal_expr = None
    if proposal_expr is not None and f"{state}_j" not in {v for v in _vars(proposal_expr)}:
        warnings.append(("sr-poor-fit", "the fitted message does not depend on the neighbour's state; no proposal"))
        proposal_expr = None
    if sr_r2 is None or sr_r2 < SR_MIN_R2:
        warnings.append(("sr-poor-fit", (
            f"symbolic regression explains {0.0 if sr_r2 is None else sr_r2:.2f} of the dominant message's "
            f"variance (below {SR_MIN_R2}); the proposal is a rough shape")))
    from ...expressions import to_dict

    return GnnSrResult(
        proposal=None if proposal_expr is None else _infix(proposal_expr),
        proposal_expr=None if proposal_expr is None else to_dict(proposal_expr),
        sr_expression=None if best is None else _infix(best), sr_r2=sr_r2, message_variance_share=share,
        sparse=sparse, train_loss=loss, fit_r2=r2, candidates=cands, warnings=warnings,
        settings={"messages": K_MESSAGES, "hidden": HIDDEN, "steps": steps, "learning_rate": LR, "l1": L1,
                  "max_times": MAX_TIMES, "seed": seed, "per_node_constants": per_node,
                  "sr_inputs": ["s_i", "s_j", "s_j - s_i"], "sr_rows": int(m.size)},
        seconds=time.perf_counter() - t0)


def _vars(expr: Expr) -> set[str]:
    from ...expressions import variables

    return set(variables(expr))


__all__ = ["GnnSrResult", "Var", "available", "propose", "shape"]
