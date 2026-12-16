"""The protocol every discovery engine implements, and the context a run receives."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from ..schemas import (
    Compatibility,
    DiscoveryConfiguration,
    DiscoveryEngineSpec,
    DiscoveryResult,
    ResourceEstimate,
)

if TYPE_CHECKING:
    from ..ingestion.readers import LoadedData


class Cancelled(Exception):
    """Raised inside an engine when the run was cancelled or ran out of time."""


@dataclass
class RunContext:
    """What a running engine may use: progress reports, cancellation and a deadline."""

    #: called with (fraction done in [0, 1], message)
    progress: Callable[[float, str], None] = field(default=lambda f, m: None)
    #: returns True once cancellation was requested
    cancelled: Callable[[], bool] = field(default=lambda: False)
    #: monotonic time after which the engine must stop
    deadline: float | None = None
    #: the USDE data root of the experiment store running the engine (datasets/, candidates/);
    #: engines that read other stored records (D14 graph datasets, D21/D22 candidates) use it
    data_root: Path | None = None

    def check(self) -> None:
        """Raise :class:`Cancelled` if the run was cancelled or the deadline has passed."""
        if self.cancelled():
            raise Cancelled("cancelled")
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise Cancelled("time limit reached")

    def report(self, fraction: float, message: str) -> None:
        self.progress(min(1.0, max(0.0, fraction)), message)
        self.check()

    def remaining(self) -> float | None:
        return None if self.deadline is None else self.deadline - time.monotonic()


@runtime_checkable
class DiscoveryEngine(Protocol):
    """A discovery engine: metadata, a compatibility check, a cost estimate and a run."""

    def metadata(self) -> DiscoveryEngineSpec: ...

    def check_compatibility(self, data: LoadedData, config: DiscoveryConfiguration) -> Compatibility: ...

    def estimate_resources(self, data: LoadedData, config: DiscoveryConfiguration) -> ResourceEstimate: ...

    def run(self, data: LoadedData, config: DiscoveryConfiguration, ctx: RunContext) -> DiscoveryResult: ...


# ------------------------------------------------------------------ options


def opt_int(options: dict[str, Any], key: str, default: int, lo: int | None = None, hi: int | None = None) -> int:
    v = options.get(key, default)
    if isinstance(v, bool) or not isinstance(v, int | float) or float(v) != int(v):
        raise ValueError(f"option {key!r} must be an integer")
    out = int(v)
    if (lo is not None and out < lo) or (hi is not None and out > hi):
        raise ValueError(f"option {key!r} must be between {lo} and {hi}")
    return out


def opt_float(options: dict[str, Any], key: str, default: float, lo: float | None = None,
              hi: float | None = None) -> float:
    v = options.get(key, default)
    if isinstance(v, bool) or not isinstance(v, int | float):
        raise ValueError(f"option {key!r} must be a number")
    out = float(v)
    if out != out or (lo is not None and out < lo) or (hi is not None and out > hi):
        raise ValueError(f"option {key!r} must be between {lo} and {hi}")
    return out


def opt_list(options: dict[str, Any], key: str, default: list[str], allowed: set[str] | None = None) -> list[str]:
    v = options.get(key, default)
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise ValueError(f"option {key!r} must be a list of strings")
    if allowed is not None:
        bad = [x for x in v if x not in allowed]
        if bad:
            raise ValueError(f"option {key!r}: unknown value(s) {bad}; allowed: {sorted(allowed)}")
    return list(v)


def opt_str(options: dict[str, Any], key: str, default: str, allowed: set[str] | None = None) -> str:
    v = options.get(key, default)
    if not isinstance(v, str):
        raise ValueError(f"option {key!r} must be text")
    if allowed is not None and v not in allowed:
        raise ValueError(f"option {key!r} must be one of {sorted(allowed)}")
    return v
