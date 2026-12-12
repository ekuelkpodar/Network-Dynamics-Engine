"""Run configuration: everything needed to repeat a run exactly."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class InitSpec(BaseModel):
    """Initial condition.

    * ``random``: ``count`` distinct nodes chosen uniformly, afresh in every
      realisation, are seeded (E1, E2), carry equal initial mass (E3 iterate and
      flow) or are the walker's start (E3 walker, ``count`` must be 1).
    * ``nodes``: the listed nodes are seeded, the same in every realisation.
    * ``values``: an explicit initial vector (E3 only).
    * ``random-values``: independent uniform [0, 1] values per node (E3 only).
    """

    model_config = ConfigDict(extra="forbid")
    mode: Literal["random", "nodes", "values", "random-values"] = "random"
    count: int = Field(default=1, ge=1)
    nodes: list[int] = Field(default_factory=list)
    values: list[float] | None = None


class StopSpec(BaseModel):
    """Limits on a run.  A run ends at the first of: no further change possible
    (``absorbed``), ``max_time`` reached (``time-limit``) or ``max_steps``
    state changes, rounds or iterations done (``step-limit``).  When ``max_steps``
    is not given the engine's own finite default applies and is written back into
    the stored configuration."""

    model_config = ConfigDict(extra="forbid")
    max_time: float | None = Field(default=None, gt=0)
    max_steps: int | None = Field(default=None, ge=1)


class RunConfig(BaseModel):
    """A complete, serialisable description of a run or an ensemble."""

    model_config = ConfigDict(extra="forbid")
    model: str
    variant: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    graph: dict[str, Any] | None = None
    graph_fingerprint: str = ""
    init: InitSpec = Field(default_factory=InitSpec)
    stop: StopSpec = Field(default_factory=StopSpec)
    seed: int = 0
    realisation: int = Field(default=0, ge=0)
    n_realisations: int = Field(default=1, ge=1)
    n_grid: int = Field(default=201, ge=2)
    keep_series: bool = False
    keep_node_times: bool = False
