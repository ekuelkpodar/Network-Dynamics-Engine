"""Engine E3, production network: aggregate output of a multi-sector economy
whose sectors buy inputs from one another, under independent sector shocks.

Executes :class:`~unde.spec.ProductionNetworkRule` specs on a
:class:`~unde.substrates.static.StaticGraph`, directed or not, with
non-negative link weights.  It shares the engine code E3 with the linear
operator engine; :func:`unde.engines.engine_for` picks the implementation from
the kind of rule.

The model (Acemoglu, Carvalho, Ozdaglar, Tahbaz-Salehi, 'The Network Origins
of Aggregate Fluctuations').  Sector i produces
x_i = z_i^alpha l_i^alpha prod_j x_ij^((1 - alpha) w_ij) from labour l_i and
the goods x_ij of other sectors; the input shares w_ij of every sector add up
to one (the source's Assumption 1).  In the competitive equilibrium the
logarithm of real value added is y = v' eps (Eq. 3), eps_i = log z_i being the
sector shocks and

    v' = (alpha / n) 1' [I - (1 - alpha) W]^-1          (Eq. 4)

the influence vector, which is also the vector of the sectors' shares of total
sales (Eq. 5) and sums to one.  With independent shocks of standard deviation
sigma the standard deviation of y, the aggregate volatility, is
sigma ||v||_2.

The network.  A link from i to j of weight g_ij says that sector i supplies
sector j (the source draws its links from supplier to customer).  The shares
are w_ji = (1 - s_j) g_ij / sum_k g_kj off the diagonal and w_jj = s_j, where
s_j is the share of sector j's own product in its inputs.  The graph type
holds no links from a node to itself, so that share is a parameter; a sector
that nobody supplies uses its own product only (s_j = 1), which is what
Assumption 1 leaves for it and what the source's examples (the star of its
Fig. 2, the two economies of its Fig. 4) do.

Structural quantities of the source: the degree d_i = sum_j w_ji (the weighted
out-degree, Sec. 2), the second-order degree q_i = sum_j d_j w_ji (Eq. 11),
the coefficient of variation of the degrees (Definition 1) and the
second-order interconnectivity coefficient tau_2 (Eq. 9).

What a run does.  The model is an equilibrium and has no time.  A run draws
the shocks once and then builds the power series of the source's Eq. 15,
v' = (alpha / n) 1' sum_k (1 - alpha)^k W^k, one order of interconnection per
step, so that step 1 holds the first-order links (the degrees), step 2 the
second-order ones, and so on; it ends (*absorbed*) when the term added is
below 1e-13 of the sum.  Each term sums to alpha (1 - alpha)^k exactly, so the
work per step is fixed and the number of steps is about 30 / alpha.
Independently of how far the series was taken, the scalars and node values
are computed once from a sparse direct solution of the linear system.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, ProductionNetworkRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

#: the series ends when one term is below TOL x the sum
TOL = 1e-13
#: shock laws: name -> sampler of n values with mean 0 and standard deviation 1
SHOCK_LAWS = ("normal", "uniform", "laplace")


def unit_shocks(law: str, n: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """``n`` independent draws with mean 0 and standard deviation 1 from the
    named law: ``normal``; ``uniform`` on [-sqrt(3), sqrt(3)]; ``laplace``
    (two-sided exponential) with scale 1/sqrt(2)."""
    if law == "normal":
        return np.asarray(rng.standard_normal(n), np.float64)
    if law == "uniform":
        return np.asarray(rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), n), np.float64)
    if law == "laplace":
        return np.asarray(rng.laplace(0.0, 1.0 / np.sqrt(2.0), n), np.float64)
    raise ValueError(f"unknown shock law {law!r}; one of {SHOCK_LAWS}")


def input_shares(graph: Any, own_share: Any) -> sp.csr_array:
    """The transpose W' of the matrix of input shares of a supply network.

    Entry (i, j) is w_ji, the share of good i in the inputs of sector j:
    (1 - s_j) g_ij / sum_k g_kj for i != j and s_j on the diagonal, with
    g_ij the weight of the link from supplier i to customer j and s_j the own
    share (``own_share``: one number or one per node; 1 for a sector without
    suppliers).  Every column sums to one.
    """
    n = int(graph.n_nodes)
    g = sp.csr_array(graph.to_scipy(), dtype=np.float64)
    if g.nnz and g.data.min() < 0.0:
        raise ValueError("link weights must not be negative (a weight is an amount supplied)")
    own = np.asarray(own_share, np.float64)
    if own.ndim > 1 or (own.ndim == 1 and own.size != n):
        raise ValueError(f"own_share must be one number or one number per node ({n})")
    own = np.broadcast_to(own, (n,)).astype(np.float64)
    if np.any(own < 0.0) or np.any(own > 1.0):
        raise ValueError("own_share must lie between 0 and 1")
    bought = np.asarray(g.sum(axis=0), np.float64).ravel()
    supplied = bought > 0.0
    own = np.where(supplied, own, 1.0)
    scale = np.zeros(n)
    scale[supplied] = (1.0 - own[supplied]) / bought[supplied]
    return sp.csr_array(g @ sp.diags_array(scale) + sp.diags_array(own))


def structure(shares_t: sp.csr_array) -> dict[str, Any]:
    """Degrees, second-order degrees, their coefficient of variation and the
    second-order interconnectivity coefficient of the source, from W'."""
    n = shares_t.shape[0]
    degree = np.asarray(shares_t.sum(axis=1), np.float64).ravel()
    second = np.asarray(shares_t @ degree, np.float64).ravel()
    mean = float(degree.mean())
    cv = float(np.sqrt(np.sum((degree - mean) ** 2) / (n - 1)) / mean) if n > 1 and mean > 0 else 0.0
    off = sp.csr_array(shares_t - sp.diags_array(shares_t.diagonal()))
    reach = np.asarray(off @ degree, np.float64).ravel()
    pairs = np.asarray(off.multiply(off) @ degree**2, np.float64).ravel()
    # sum_i sum_{j != i} sum_{k != i, j} w_ji w_ki d_j d_k
    tau = float(np.sum(reach**2 - pairs))
    return {"degree": degree, "second": second, "cv": cv, "tau": max(tau, 0.0)}


class ProductionNetworkEngine(SteppedEngine):
    """Engine E3 for the multi-sector production economy (see the module docstring)."""

    code = "E3"
    default_max_steps = 100_000
    time_label = "Order of interconnection"
    substrate_kinds = ("static",)
    allow_directed = True
    init_modes = ()

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ProductionNetworkRule)
        alpha = float(params[rule.labour_share])
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"{spec.id}: {rule.labour_share} must lie strictly between 0 and 1")
        if float(params[rule.shock_sd]) < 0.0:
            raise ValueError(f"{spec.id}: {rule.shock_sd} must not be negative")
        if params[rule.shock_law] not in SHOCK_LAWS:
            raise ValueError(f"{spec.id}: {rule.shock_law} must be one of {SHOCK_LAWS}")
        own = np.asarray(params[rule.own_share], np.float64)
        if own.ndim > 1 or np.any(own < 0.0) or np.any(own > 1.0):
            raise ValueError(f"{spec.id}: {rule.own_share} must lie between 0 and 1 (one number, or "
                             "one per node)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ProductionNetworkRule)
        n = int(graph.n_nodes)
        if n < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        alpha = float(params[rule.labour_share])
        try:
            shares_t = input_shares(graph, params[rule.own_share])
        except ValueError as err:
            raise ValueError(f"{spec.id}: {err}") from err
        system = sp.csc_array(sp.eye_array(n, format="csr") - (1.0 - alpha) * shares_t)
        base = np.full(n, alpha / n)
        influence = np.asarray(spla.spsolve(system, base), np.float64).reshape(n)
        return {"shares_t": shares_t, "alpha": alpha, "sigma": float(params[rule.shock_sd]),
                "law": str(params[rule.shock_law]), "influence": influence, "base": base,
                **structure(shares_t)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("aggregate output", "aggregate volatility", "largest influence")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        shocks = c["sigma"] * unit_shocks(c["law"], n, generator(state.seed))
        state.data.update(partial=c["base"].copy(), term=c["base"].copy(), shocks=shocks, settled=False)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        v = d["partial"]
        return [float(v @ d["shocks"]), c["sigma"] * float(np.sqrt(v @ v)), float(v.max())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if d["settled"]:
            return "absorbed"
        # one more order: (alpha / n) (1 - alpha)^k (W')^k 1
        d["term"] = (1.0 - c["alpha"]) * (c["shares_t"] @ d["term"])
        d["partial"] = d["partial"] + d["term"]
        state.time = float(state.step + 1)
        if float(d["term"].sum()) <= TOL * float(d["partial"].sum()):
            d["settled"] = True
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        n = state.compiled.graph.n_nodes
        v = c["influence"]
        norm = float(np.sqrt(v @ v))
        return {
            "n_nodes": n, "orders_summed": int(state.step),
            "aggregate_output": float(v @ d["shocks"]),
            "aggregate_volatility": c["sigma"] * norm,
            "influence_norm": norm,
            "amplification": norm * float(np.sqrt(n)),
            "largest_influence": float(v.max()), "most_influential_sector": int(np.argmax(v)),
            "degree_variation": c["cv"], "largest_degree": float(c["degree"].max()),
            "largest_second_order_degree": float(c["second"].max()),
            "second_order_interconnectivity": c["tau"],
            "series_gap": float(np.abs(d["partial"] - v).sum()),
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        return {"influence": c["influence"].copy(), "degree": c["degree"].copy(),
                "second_order_degree": c["second"].copy(), "shock": d["shocks"].copy(),
                "contribution": c["influence"] * d["shocks"],
                "influence_summed": d["partial"].copy()}
