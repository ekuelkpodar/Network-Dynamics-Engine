"""The empty substrate, for models with no network (aggregate or population models)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

from .static import GraphSpec


@dataclass(frozen=True)
class NoGraph:
    """Stands in for a graph when a model has none."""

    spec: GraphSpec | None = field(default_factory=lambda: GraphSpec("none"))

    kind: ClassVar[str] = "none"
    n_nodes: ClassVar[int] = 0
    n_edges: ClassVar[int] = 0
    directed: ClassVar[bool] = False

    def fingerprint(self) -> str:
        return "none"

    def __repr__(self) -> str:
        return "NoGraph()"
