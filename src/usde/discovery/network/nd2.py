"""Adapter INTERFACE for an ND2-style network-dynamics foundation model (task 4: unknown network AND dynamics).

A pretrained model of dynamics on networks (in the spirit of "ND2": a transformer that
reads node time series and proposes both links and symbolic node/coupling terms) could
address the hardest network task, where neither the graph nor the dynamics is known.
This module defines only the interface USDE would call; **no model is bundled, loaded
or downloaded**. A checkpoint is used only if the owner has placed one on disk and
named it, through the environment variable :data:`ENV_VAR` or the ``checkpoint_path``
argument (D14 option ``nd2_checkpoint``). Downloading a checkpoint needs the owner's
explicit approval and is never done by this code.

Expected inputs and outputs of :meth:`ND2Adapter.infer`:

* ``t``: sample times, shape ``(n_times,)``, increasing;
* ``x``: node states, shape ``(n_times, n_states, n_nodes)`` (the layout of
  :class:`~usde.discovery.network.common.NodeSeries`), every node observed;
* ``states`` and ``node_ids``: names in that layout;
* returns :class:`ND2Output`: inferred edges (:class:`~usde.schemas.InferredEdge`,
  evidence status ``inferred``, method ``"nd2"``), and candidate node and coupling terms
  per state as expression texts over the USDE conventions (``<state>`` for the node term,
  ``<state>_i``/``<state>_j`` for the coupling term), to be parsed with
  :func:`usde.expressions.parse` and refitted by D14 on the inferred graph. Nothing the
  model returns is executed: terms are text for the safe parser only.

Until an implementation is integrated, :meth:`ND2Adapter.available` returns
``(False, reason)`` and :meth:`ND2Adapter.status` a backend run with status
``unavailable``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ...schemas import BackendRun, InferredEdge

FloatArray = NDArray[np.float64]

#: environment variable naming a local ND2 checkpoint file
ENV_VAR = "USDE_ND2_CHECKPOINT"
NAME = "nd2"


class ND2Unavailable(RuntimeError):
    """The ND2 backend cannot run here (no checkpoint, or no integrated implementation)."""


@dataclass
class ND2Output:
    """What an ND2-style model returns (see the module docstring)."""

    edges: list[InferredEdge] = field(default_factory=list)
    #: state -> candidate node-term texts
    node_terms: dict[str, list[str]] = field(default_factory=dict)
    #: state -> candidate coupling-term texts
    coupling_terms: dict[str, list[str]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class ND2Adapter:
    """Interface to an ND2-style foundation model. Never downloads anything."""

    def __init__(self, checkpoint_path: str | os.PathLike[str] | None = None) -> None:
        raw = checkpoint_path if checkpoint_path is not None else os.environ.get(ENV_VAR) or None
        self.checkpoint_path: Path | None = None if raw is None else Path(raw)
        self._model: object | None = None

    def available(self) -> tuple[bool, str]:
        """``(True, "")`` only if a checkpoint exists locally AND an implementation is integrated."""
        if self.checkpoint_path is None:
            return False, (f"no ND2 checkpoint configured (set {ENV_VAR} or option nd2_checkpoint to a local file); "
                           "checkpoints are never downloaded automatically: the owner must approve a download")
        if not self.checkpoint_path.is_file():
            return False, (f"the ND2 checkpoint {str(self.checkpoint_path)!r} does not exist; checkpoints are never "
                           "downloaded automatically: the owner must approve a download")
        return False, ("an ND2 checkpoint is present but no ND2 inference code is integrated in this build "
                       "(interface only)")

    def status(self) -> BackendRun:
        """The backend run to report in a result."""
        ok, why = self.available()
        return BackendRun(backend=NAME, status="ok" if ok else "unavailable", message=why)

    def load(self, checkpoint_path: str | os.PathLike[str] | None = None) -> None:
        """Load the checkpoint (raises :class:`ND2Unavailable` until an implementation is integrated)."""
        if checkpoint_path is not None:
            self.checkpoint_path = Path(checkpoint_path)
        ok, why = self.available()
        if not ok:
            raise ND2Unavailable(why)
        raise ND2Unavailable("ND2 loading is not implemented (interface only)")  # pragma: no cover

    def infer(self, t: FloatArray, x: FloatArray, states: list[str], node_ids: list[str],
              max_edges: int | None = None) -> ND2Output:
        """Inferred edges and candidate terms for node series ``x`` (see the module docstring)."""
        t = np.asarray(t, np.float64)
        x = np.asarray(x, np.float64)
        if x.ndim != 3 or x.shape[0] != t.size or x.shape[1] != len(states) or x.shape[2] != len(node_ids):
            raise ValueError("x must have shape (n_times, n_states, n_nodes) matching t, states and node_ids")
        del max_edges
        ok, why = self.available()
        if not ok or self._model is None:
            raise ND2Unavailable(why if not ok else "no ND2 model is loaded")
        raise ND2Unavailable("ND2 inference is not implemented (interface only)")  # pragma: no cover


__all__ = ["ENV_VAR", "NAME", "ND2Adapter", "ND2Output", "ND2Unavailable"]
