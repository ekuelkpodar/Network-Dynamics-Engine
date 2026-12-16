"""Readers: uploaded bytes plus a :class:`~usde.schemas.ReaderConfig` -> :class:`LoadedData`.

(Interface stub: the readers themselves are added in the ingestion work.)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..schemas import DataKind, DataSchema

if TYPE_CHECKING:
    from unde.substrates import StaticGraph


@dataclass
class LoadedData:
    """Data read into memory: a table (``frame``), a network (``graph``) or an ``array``."""

    kind: DataKind
    schema: DataSchema
    frame: pd.DataFrame | None = None
    graph: StaticGraph | None = None
    array: NDArray[np.float64] | None = None
    #: node labels of a network, in node-index order
    node_labels: list[str] = field(default_factory=list)
