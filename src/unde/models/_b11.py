"""Small helpers shared by the batch B11 catalogue modules."""

from __future__ import annotations

from ..spec import ParamSpec


def p(name: str, symbol: str, meaning: str, default: float, reason: str,
      origin: str = "chosen", unit: str | None = None, lower: float = 0.0,
      upper: float | None = None) -> ParamSpec:
    """A scalar parameter with a stated default."""
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


def wiring(*names: str) -> dict[str, str]:
    """The ``<name>_param`` fields of a rule, each naming the parameter ``name``."""
    return {f"{k}_param": k for k in names}
