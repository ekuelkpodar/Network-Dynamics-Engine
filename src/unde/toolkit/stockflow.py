"""C1 stock and flow: dimensioned states and rates (an extension near E4).

A model is a set of *stocks* (each with a unit) and *flows* (each moving quantity from one
stock to another, or from/to outside when an end is ``None``). A flow's rate has the unit
``<stock unit>/<time unit>``; a flow between two stocks of different units is rejected.
Units are parsed from strings such as ``"load"``, ``"m/s^2"`` or ``"kg*m/s^2"`` by a small
tokenizer; nothing is evaluated.

Integration is classical RK4 (or Euler) on a fixed step. Every rate in one stage is evaluated
from the *same* snapshot of the state, so no flow sees another flow's update. Stocks marked
``nonnegative`` raise :class:`NegativeStock` when they go below ``-NEG_TOL``: nothing is
clipped, so conservation errors cannot be hidden. :func:`refine` halves the step and reports
the change, the solver-control check of the brief.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from numpy.typing import NDArray

NEG_TOL = 1e-9
Unit = dict[str, Fraction]
Rate = Callable[[float, Mapping[str, float]], float]

_TOKEN = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*)(?:\^(-?\d+))?\s*")


class UnitError(ValueError):
    pass


class NegativeStock(ArithmeticError):
    pass


def parse_unit(text: str) -> Unit:
    """``"kg*m/s^2"`` -> {kg: 1, m: 1, s: -2}; ``"1"`` or ``""`` is dimensionless."""
    text = text.strip()
    out: Unit = {}
    if text in ("", "1"):
        return out
    num, *den = text.split("/")
    if len(den) > 1:
        raise UnitError(f"unit {text!r}: use at most one '/'")
    for part, sign in ((num, 1), *((d, -1) for d in den)):
        for tok in part.split("*"):
            if tok.strip() == "1":
                continue
            m = _TOKEN.fullmatch(tok)
            if not m:
                raise UnitError(f"cannot parse unit {text!r}")
            exp = Fraction(int(m.group(2) or 1) * sign)
            out[m.group(1)] = out.get(m.group(1), Fraction(0)) + exp
    return {k: v for k, v in out.items() if v != 0}


def unit_div(a: Unit, b: Unit) -> Unit:
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, Fraction(0)) - v
    return {k: v for k, v in out.items() if v != 0}


@dataclass(frozen=True)
class Stock:
    name: str
    unit: str
    initial: float
    nonnegative: bool = True


@dataclass(frozen=True)
class Flow:
    name: str
    source: str | None
    target: str | None
    rate: Rate
    unit: str


@dataclass
class StockFlowModel:
    stocks: list[Stock]
    flows: list[Flow]
    time_unit: str = "hour"
    _idx: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        names = [s.name for s in self.stocks]
        if len(set(names)) != len(names):
            raise ValueError("stock names must be unique")
        self._idx = {n: i for i, n in enumerate(names)}
        tu = parse_unit(self.time_unit)
        for s in self.stocks:
            if not np.isfinite(s.initial):
                raise ValueError(f"stock {s.name!r} has a non-finite initial value")
            if s.nonnegative and s.initial < 0:
                raise NegativeStock(f"stock {s.name!r} starts negative")
        for f in self.flows:
            ends = [e for e in (f.source, f.target) if e is not None]
            if not ends:
                raise ValueError(f"flow {f.name!r} connects nothing")
            for e in ends:
                if e not in self._idx:
                    raise ValueError(f"flow {f.name!r} refers to unknown stock {e!r}")
            units = {frozenset(parse_unit(self.stocks[self._idx[e]].unit).items()) for e in ends}
            if len(units) > 1:
                raise UnitError(f"flow {f.name!r} joins stocks of different units")
            expect = unit_div(parse_unit(self.stocks[self._idx[ends[0]]].unit), tu)
            if parse_unit(f.unit) != expect:
                raise UnitError(f"flow {f.name!r} has unit {f.unit!r}; expected stock unit per {self.time_unit}")

    @property
    def names(self) -> list[str]:
        return [s.name for s in self.stocks]

    def derivative(self, t: float, x: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """d x / dt and the flow rates, all from one snapshot of ``x``."""
        snap = dict(zip(self.names, x.tolist(), strict=True))
        rates = np.array([float(f.rate(t, snap)) for f in self.flows])
        dx = np.zeros(len(x))
        for f, r in zip(self.flows, rates, strict=True):
            if f.source is not None:
                dx[self._idx[f.source]] -= r
            if f.target is not None:
                dx[self._idx[f.target]] += r
        return dx, rates

    def external_rate(self, rates: NDArray[np.float64]) -> float:
        """Net inflow from outside (sources) minus outflow to outside (sinks)."""
        return float(sum(r * ((f.source is None) - (f.target is None)) for f, r in zip(self.flows, rates, strict=True)))

    def simulate(self, t_end: float, dt: float, method: str = "rk4") -> dict[str, NDArray[np.float64]]:
        if dt <= 0 or t_end <= 0:
            raise ValueError("need dt > 0 and t_end > 0")
        n = round(t_end / dt)
        if abs(n * dt - t_end) > 1e-9 * max(1.0, t_end):
            raise ValueError("dt must divide t_end")
        x = np.array([s.initial for s in self.stocks], dtype=np.float64)
        xs = np.empty((n + 1, len(x)))
        xs[0] = x
        ext = 0.0
        ext_cum = np.zeros(n + 1)
        nonneg = np.array([s.nonnegative for s in self.stocks])
        for k in range(n):
            t = k * dt
            if method == "euler":
                d, r = self.derivative(t, x)
                x = x + dt * d
                ext += dt * self.external_rate(r)
            elif method == "rk4":
                k1, r1 = self.derivative(t, x)
                k2, r2 = self.derivative(t + dt / 2, x + dt / 2 * k1)
                k3, r3 = self.derivative(t + dt / 2, x + dt / 2 * k2)
                k4, r4 = self.derivative(t + dt, x + dt * k3)
                x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                ext += dt / 6 * (self.external_rate(r1) + 2 * self.external_rate(r2)
                                 + 2 * self.external_rate(r3) + self.external_rate(r4))
            else:
                raise ValueError("method must be 'rk4' or 'euler'")
            if np.any(x[nonneg] < -NEG_TOL):
                bad = [self.names[i] for i in np.nonzero(nonneg & (x < -NEG_TOL))[0]]
                raise NegativeStock(f"stocks {bad} went negative at t={(k + 1) * dt:g} {self.time_unit}")
            xs[k + 1] = x
            ext_cum[k + 1] = ext
        total = xs.sum(axis=1)
        return {"t": np.arange(n + 1) * dt, "x": xs, "external": ext_cum,
                "conservation_error": total - total[0] - ext_cum}


def refine(model: StockFlowModel, t_end: float, dt: float, method: str = "rk4") -> dict[str, float]:
    """Final-state change when the step is halved (an estimate of the discretisation error)."""
    a = model.simulate(t_end, dt, method)["x"][-1]
    b = model.simulate(t_end, dt / 2, method)["x"][-1]
    return {"max_change": float(np.max(np.abs(a - b))), "dt": dt, "dt_half": dt / 2}


def transfer_chain(rates: list[float], initial: list[float], unit: str = "atom", time_unit: str = "hour") -> StockFlowModel:
    """A closed chain S0 -> S1 -> ... -> Sn with first-order rates (e.g. a decay chain whose
    last member is stable). Total stock is conserved."""
    if len(initial) != len(rates) + 1:
        raise ValueError("need one more stock than rates")
    stocks = [Stock(f"S{i}", unit, float(v)) for i, v in enumerate(initial)]
    def first_order(k: float, name: str) -> Rate:
        return lambda t, s: k * s[name]

    flows = [Flow(f"S{i}->S{i + 1}", f"S{i}", f"S{i + 1}", first_order(k, f"S{i}"), f"{unit}/{time_unit}")
             for i, k in enumerate(rates)]
    return StockFlowModel(stocks, flows, time_unit)


def mass_spring(k_over_m: float, x0: float, v0: float = 0.0) -> StockFlowModel:
    """x'' = -(k/m) x as two stocks (position m, velocity m/s) with signed external flows."""
    return StockFlowModel(
        [Stock("x", "m", x0, nonnegative=False), Stock("v", "m/s", v0, nonnegative=False)],
        [Flow("velocity", None, "x", lambda t, s: s["v"], "m/s"),
         Flow("spring", None, "v", lambda t, s: -k_over_m * s["x"], "m/s^2")],
        time_unit="s")
