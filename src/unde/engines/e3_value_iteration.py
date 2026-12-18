"""Engine E3, value iteration (R. Bellman, 'A Markovian decision process',
J. Math. Mech. 6 (1957)).

Executes :class:`~unde.spec.ValueIterationRule`.  The decision process is
drawn once per run from the seed: for node i and decision q, the reward is
uniform on [0, 1] and the move probabilities to i and its neighbours are
uniform [0, 1] weights normalised to sum to one.  The run stops when the
largest and smallest one-step increase f_N(i) - f_(N-1)(i) agree to 1e-10:
both bound the long-run average r.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ..analytic_value_iteration import vi_policy_gain
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, ValueIterationRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

MAX_DENSE = 400


def draw_process(indptr: NDArray[np.int64], indices: NDArray[np.int64], k: int,
                 rng: np.random.Generator) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Rewards (M, K) and move probabilities (K, M, M) for the module's rule."""
    m = len(indptr) - 1
    b = rng.random((m, k))
    a = np.zeros((k, m, m))
    for i in range(m):
        targets = np.unique(np.concatenate([[i], indices[indptr[i]:indptr[i + 1]]]))
        w = rng.random((k, len(targets))) + 1e-12
        a[:, i, targets] = w / w.sum(axis=1, keepdims=True)
    return b, a


class ValueIterationEngine(SteppedEngine):
    """Engine E3 for value iteration (see the module docstring)."""

    code = "E3"
    default_max_steps = 100_000
    time_label = "Stage"

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ValueIterationRule)
        k = float(params[rule.actions_param])
        if k != int(k) or not 1 <= k <= 20:
            raise ValueError(f"{spec.id}: {rule.actions_param} must be a whole number from 1 to 20")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ValueIterationRule)
        n = int(graph.n_nodes)
        if not 1 <= n <= MAX_DENSE:
            raise ValueError(f"{spec.id}: the network needs 1 to {MAX_DENSE} nodes")
        adj = sp.csr_array(graph.to_scipy())
        adj.sort_indices()
        return {"n": n, "k": int(float(params[rule.actions_param])),
                "indptr": adj.indptr.astype(np.int64), "indices": adj.indices.astype(np.int64)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("largest one-stage increase", "smallest one-stage increase", "mean of f_N / N")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 494])))
        b, a = draw_process(c["indptr"], c["indices"], c["k"], rng)
        f0 = (np.asarray(init.values, np.float64).copy()
              if init.mode == "values" and init.values is not None and len(init.values) == c["n"]
              else np.zeros(c["n"]))
        state.data.update(b=b, a=a, f=f0, f0=f0.copy(), inc=np.full(c["n"], np.nan),
                          policy=np.zeros(c["n"], np.int64))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        n_stage = max(state.step, 1)
        return [float(np.nanmax(d["inc"])) if state.step else float("nan"),
                float(np.nanmin(d["inc"])) if state.step else float("nan"), float(d["f"].mean() / n_stage)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        cand = d["b"] + np.einsum("qij,j->iq", d["a"], d["f"])
        best = np.argmax(cand, axis=1)
        f = cand[np.arange(len(best)), best]
        d["inc"] = f - d["f"]
        d["f"], d["policy"] = f, best.astype(np.int64)
        state.time = float(state.step + 1)
        return "absorbed" if float(d["inc"].max() - d["inc"].min()) <= 1e-10 else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        r, _x = vi_policy_gain(d["b"], d["a"], d["policy"])
        return {"stages": int(state.time), "largest_increase": float(np.nanmax(d["inc"])),
                "smallest_increase": float(np.nanmin(d["inc"])), "policy_gain": r}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"value": d["f"].copy(), "decision": d["policy"].copy(), "initial_value": d["f0"].copy()}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        a = state.data["a"]
        q, i, j = np.nonzero(a)
        return {"rewards": state.data["b"].ravel().copy(), "move_decision": q.astype(np.int64),
                "move_from": i.astype(np.int64), "move_to": j.astype(np.int64), "move_probability": a[q, i, j]}
