"""Engine E3, Push-Sum: a sum and a weight per node, split into shares and
pushed to other nodes in synchronous rounds.

Executes :class:`~unde.spec.PushSumRule`.  One round (:func:`push_round`):
every node i divides its pair (s_i, w_i) into shares alpha_ij that add up to
1, sends share alpha_ij to node j, and afterwards holds the total of what it
was sent.  The estimate of the average at node i is s_i / w_i.

The three mechanisms differ only in the shares (:func:`draw_shares`):
``uniform`` (1/2 to itself, 1/2 to a uniformly random node), ``neighbour``
(1/2 to itself, 1/2 to a uniformly random neighbour) and ``flooding``
(1 / (d_i + 1) to itself and to each neighbour).  A message that is lost
(probability ``loss``, independently per message) is kept by its sender.

Rounds are counted from the first exchange: the state after round k is the
source's state at its time k + 1 (its time 1 only receives the message every
node sent to itself at time 0).

The start (:func:`unde.engines.e3_consensus.initial_values`): one number per
node, ``random-values`` uniform on [0, 1], ``values`` given, ``random`` or
``nodes`` 1 on the chosen nodes and 0 elsewhere.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, PushSumRule
from .base import Compiled
from .e3_consensus import initial_values
from .stepped import SteppedEngine, SteppedState, generator

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

MECHANISMS = ("uniform", "neighbour", "flooding")
#: a run ends when (largest - smallest estimate) <= TOL x the largest initial magnitude
TOL = 1e-12


def push_round(state: Floats, senders: Ints, receivers: Ints, shares: Floats) -> Floats:
    """One round of pushing.  ``state`` has one row per node (any number of
    columns: sums, weights, or whole contribution vectors); message m carries
    the fraction ``shares[m]`` of the row of ``senders[m]`` to ``receivers[m]``.
    The shares of every sender must add up to 1.  Returns the new rows: for
    every node the total of what was sent to it."""
    out = np.zeros_like(state)
    np.add.at(out, receivers, state[senders] * shares.reshape(-1, *([1] * (state.ndim - 1))))
    return out


def flooding_messages(indptr: Ints, indices: Ints) -> tuple[Ints, Ints, Floats]:
    """Senders, receivers and shares of the flooding mechanism: node i sends
    1 / (d_i + 1) to itself and to each of its d_i neighbours."""
    n = indptr.size - 1
    degree = np.diff(indptr)
    senders = np.concatenate([np.arange(n, dtype=np.int64), np.repeat(np.arange(n, dtype=np.int64), degree)])
    receivers = np.concatenate([np.arange(n, dtype=np.int64), indices.astype(np.int64)])
    shares = 1.0 / (degree[senders] + 1.0)
    return senders, receivers, shares


def flooding_matrix(indptr: Ints, indices: Ints) -> Floats:
    """The share matrix A of the flooding mechanism (row i: what i sends), dense."""
    n = indptr.size - 1
    senders, receivers, shares = flooding_messages(indptr, indices)
    a = np.zeros((n, n))
    np.add.at(a, (senders, receivers), shares)
    return a


def draw_shares(mechanism: str, indptr: Ints, indices: Ints, loss: float,
                rng: np.random.Generator) -> tuple[Ints, Ints, Floats]:
    """The messages of one round: senders, receivers and shares.  A lost
    message has its receiver replaced by its sender."""
    n = indptr.size - 1
    own = np.arange(n, dtype=np.int64)
    if mechanism == "flooding":
        senders, receivers, shares = flooding_messages(indptr, indices)
        if loss > 0.0:
            lost = rng.random(senders.size) < loss
            receivers = np.where(lost, senders, receivers)
        return senders, receivers, shares
    if mechanism == "uniform":
        target = rng.integers(0, n, size=n).astype(np.int64)
    elif mechanism == "neighbour":
        degree = np.diff(indptr)
        target = indices[indptr[:-1] + (rng.random(n) * degree).astype(np.int64)].astype(np.int64)
    else:
        raise ValueError(f"unknown mechanism {mechanism!r}; one of {MECHANISMS}")
    if loss > 0.0:
        target = np.where(rng.random(n) < loss, own, target)
    return np.concatenate([own, own]), np.concatenate([own, target]), np.full(2 * n, 0.5)


class PushSumEngine(SteppedEngine):
    """Engine E3 for :class:`~unde.spec.PushSumRule` (see the module docstring)."""

    code = "E3"
    default_max_steps = 100_000
    time_label = "Round"
    substrate_kinds = ("static",)
    init_modes = ("random-values", "random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, PushSumRule)
        if params[rule.mechanism] not in MECHANISMS:
            raise ValueError(f"{spec.id}: {rule.mechanism} must be one of {MECHANISMS}")
        if not 0.0 <= float(params[rule.loss]) < 1.0:
            raise ValueError(f"{spec.id}: {rule.loss} must be at least 0 and below 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, PushSumRule)
        n = int(graph.n_nodes)
        if n < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        a = sp.csr_array(graph.to_scipy())
        a.sort_indices()
        indptr, indices = a.indptr.astype(np.int64), a.indices.astype(np.int64)
        mechanism = str(params[rule.mechanism])
        if mechanism == "neighbour" and n and int(np.diff(indptr).min()) == 0:
            raise ValueError(f"{spec.id}: some nodes have no links: with the mechanism 'neighbour' "
                             "they would have nobody to send to")
        return {"n": n, "indptr": indptr, "indices": indices, "mechanism": mechanism,
                "loss": float(params[rule.loss])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("largest relative error of an estimate", "largest minus smallest estimate",
                "smallest weight")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.data["n"]
        rng = generator(state.seed)
        x = initial_values(init, n, rng)
        state.data.update(pair=np.column_stack([x, np.ones(n)]), x0=x, rng=rng,
                          average=float(x.mean()), scale=max(float(np.abs(x).max()), 1e-300))

    @staticmethod
    def _estimates(state: SteppedState) -> Floats:
        pair = state.data["pair"]
        out: Floats = pair[:, 0] / pair[:, 1]
        return out

    def _error(self, state: SteppedState) -> float:
        """Largest |estimate - average|, relative to |average| (absolute if the average is 0)."""
        average = state.data["average"]
        worst = float(np.abs(self._estimates(state) - average).max())
        return worst / abs(average) if average != 0.0 else worst

    def _spread(self, state: SteppedState) -> float:
        e = self._estimates(state)
        return float(e.max() - e.min())

    def _row(self, state: SteppedState) -> list[float]:
        return [self._error(state), self._spread(state), float(state.data["pair"][:, 1].min())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if self._spread(state) <= TOL * d["scale"]:
            return "absorbed"
        senders, receivers, shares = draw_shares(c["mechanism"], c["indptr"], c["indices"], c["loss"],
                                                 d["rng"])
        d["pair"] = push_round(d["pair"], senders, receivers, shares)
        state.time = float(state.step + 1)
        return "absorbed" if self._spread(state) <= TOL * d["scale"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        pair = d["pair"]
        return {"n_nodes": int(c["n"]), "rounds": int(state.time), "average": float(d["average"]),
                "mean_estimate": float(self._estimates(state).mean()),
                "largest_relative_error": self._error(state), "spread": self._spread(state),
                "total_sum": float(pair[:, 0].sum()), "total_weight": float(pair[:, 1].sum()),
                "smallest_weight": float(pair[:, 1].min()),
                "agreed": int(self._spread(state) <= TOL * d["scale"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"estimate": self._estimates(state), "sum": d["pair"][:, 0].copy(),
                "weight": d["pair"][:, 1].copy(), "initial_value": d["x0"].copy()}


__all__ = ["MECHANISMS", "PushSumEngine", "draw_shares", "flooding_matrix", "flooding_messages",
           "push_round"]
