"""The integration experiment: connected freight hubs with transfers and staffing feedback.

Units: time in hours, work in loads, rates in loads/hour. Each hub i has waiting loads B_i,
external arrivals a_i and service capacity C_i. A directed *lane* i -> j carries loads in
transit P_ij. Per step of length dt (explicit Euler, every quantity from one snapshot):

* **Local service first.** S_i = min(C_i, a_i + inflow_i + B_i / dt): a hub cannot serve
  more than the work available to it in the step.
* **Transfers** only move work that local service leaves over. For a lane out of hub i,
  F = min(max_rate, max(0, (B_i - threshold) / adjust), leftover_i / n_lanes_i).
* **Transit.** ``transit="exponential"``: R = P / delay (exponential residence time, mean
  ``delay``). ``transit="fixed"``: every load arrives exactly ``delay`` hours after it left
  (a pipeline of delay/dt steps). The two are different models and are never mixed.
* **Staffing** (optional). desired_i = max(0, forecast_i + (B_i - target) / T), and
  dC_i/dt = (desired_i - C_i) / L. ``forecast_includes_transfers`` states whether the
  forecast of hub i adds the transfers currently arriving at it. Capacity never goes below 0.

**Conservation ledger.** Every step checks
    sum B + sum P = initial + arrivals - completions
to round-off; a violation raises :class:`ConservationError`. A policy that lowers a queue by
moving loads into transit has not improved anything by that alone, so results always report
in-transit stock and total outstanding work beside the local queues.

With the defaults (two hubs, 60 loads each, arrivals 120 and 80, capacities 100, transfers
off) hub 2 empties at hour 3 and total outstanding work at hour 48 is exactly 1,020 loads.
With capacity 90 at hub 2 total arrivals exceed total capacity by 10 loads/hour, so every
policy ends with at least 120 + 48 * 10 = 600 loads outstanding, transit included.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np

from .result import ToolResult, timed
from .topology import LabelledGraph, two_hubs


class ConservationError(AssertionError):
    pass


@dataclass(frozen=True)
class TransferPolicy:
    enabled: bool = True
    threshold: float = 60.0       # loads
    adjust: float = 1.0           # hours
    max_rate: float = 30.0        # loads/hour per lane
    delay: float = 2.0            # hours
    transit: Literal["exponential", "fixed"] = "exponential"


@dataclass(frozen=True)
class Staffing:
    enabled: bool = False
    target: float = 60.0          # loads
    T: float = 4.0                # hours to work off a backlog
    L: float = 8.0                # hours to adjust capacity
    forecast_includes_transfers: bool = False


@dataclass(frozen=True)
class FreightConfig:
    hubs: tuple[str, ...] = ("hub1", "hub2")
    lanes: tuple[tuple[str, str], ...] = (("hub1", "hub2"),)
    initial_queue: tuple[float, ...] = (60.0, 60.0)
    arrivals: tuple[float, ...] = (120.0, 80.0)
    capacity: tuple[float, ...] = (100.0, 100.0)
    horizon: float = 48.0
    dt: float = 0.125
    transfer: TransferPolicy = field(default_factory=TransferPolicy)
    staffing: Staffing = field(default_factory=Staffing)
    max_steps: int = 2_000_000

    def __post_init__(self) -> None:
        n = len(self.hubs)
        if n < 1 or len(set(self.hubs)) != n:
            raise ValueError("hub names must be unique and non-empty")
        for name, v in (("initial_queue", self.initial_queue), ("arrivals", self.arrivals),
                        ("capacity", self.capacity)):
            if len(v) != n:
                raise ValueError(f"{name} needs one value per hub")
            if any(not math.isfinite(x) or x < 0 for x in v):
                raise ValueError(f"{name} must be finite and >= 0 (loads or loads/hour)")
        for a, b in self.lanes:
            if a not in self.hubs or b not in self.hubs or a == b:
                raise ValueError(f"lane {a}->{b} must join two different listed hubs")
        if self.dt <= 0 or self.horizon <= 0:
            raise ValueError("dt and horizon must be > 0 hours")
        steps = round(self.horizon / self.dt)
        if abs(steps * self.dt - self.horizon) > 1e-9:
            raise ValueError("dt must divide the horizon")
        if steps > self.max_steps:
            raise ValueError(f"{steps} steps exceed max_steps={self.max_steps}")
        tp = self.transfer
        if tp.enabled:
            if tp.delay < self.dt:
                raise ValueError("transit delay must be at least one step")
            if tp.transit == "fixed" and abs(round(tp.delay / self.dt) * self.dt - tp.delay) > 1e-9:
                raise ValueError("a fixed delay must be a whole number of steps")
            if tp.adjust <= 0 or tp.max_rate < 0:
                raise ValueError("adjust must be > 0 and max_rate >= 0")
        st = self.staffing
        if st.enabled and (st.T <= 0 or st.L <= 0):
            raise ValueError("staffing T and L must be > 0 hours")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FreightConfig:
        d = dict(d)
        d["transfer"] = TransferPolicy(**d.get("transfer", {}))
        d["staffing"] = Staffing(**d.get("staffing", {}))
        for k in ("hubs", "initial_queue", "arrivals", "capacity"):
            if k in d:
                d[k] = tuple(d[k])
        if "lanes" in d:
            d["lanes"] = tuple(tuple(x) for x in d["lanes"])
        return cls(**d)

    @classmethod
    def on_graph(cls, g: LabelledGraph, **kw: Any) -> FreightConfig:
        """Hubs are the graph's nodes; lanes its edges (both directions if undirected)."""
        lanes = [(g.labels[i], g.labels[j]) for i, j in g.edges]
        if not g.directed:
            lanes += [(b, a) for a, b in lanes]
        return cls(hubs=g.labels, lanes=tuple(lanes), **kw)


def simulate(cfg: FreightConfig) -> dict[str, Any]:
    n, dt = len(cfg.hubs), cfg.dt
    steps = round(cfg.horizon / dt)
    idx = {h: i for i, h in enumerate(cfg.hubs)}
    lanes = [(idx[a], idx[b]) for a, b in cfg.lanes] if cfg.transfer.enabled else []
    out_lanes = np.bincount([a for a, _ in lanes], minlength=n) if lanes else np.zeros(n, int)
    a = np.array(cfg.arrivals)
    B = np.array(cfg.initial_queue, dtype=np.float64)
    C = np.array(cfg.capacity, dtype=np.float64)
    tp, st = cfg.transfer, cfg.staffing
    fixed = tp.transit == "fixed"
    lag = round(tp.delay / dt) if lanes and fixed else 0
    pipe = np.zeros((len(lanes), max(lag, 1)))        # fixed: loads due in k steps
    P = np.zeros(len(lanes))                           # exponential: stock per lane
    initial = float(B.sum())
    arrived = completed = effort = 0.0
    q_area = np.zeros(n)
    transit_area = 0.0
    peak_q = B.copy()
    peak_transit = 0.0
    empty_at: list[float | None] = [None] * n
    series_t, series_B, series_P, series_C = [0.0], [B.copy()], [0.0], [C.copy()]
    max_err = 0.0
    for k in range(steps):
        transit_now = float(pipe.sum() if fixed else P.sum())
        q_area += dt * B
        transit_area += dt * transit_now
        # deliveries from lanes this step (rate, loads/hour)
        if fixed:
            R = pipe[:, 0] / dt if lanes else np.zeros(0)
        else:
            R = P / tp.delay if lanes else np.zeros(0)
        inflow = np.zeros(n)
        for (_, j), r in zip(lanes, R, strict=True):
            inflow[j] += r
        S = np.minimum(C, a + inflow + B / dt)
        F = np.zeros(len(lanes))
        if lanes:
            left = a + inflow + B / dt - S
            for e, (i, _) in enumerate(lanes):
                F[e] = min(tp.max_rate, max(0.0, (B[i] - tp.threshold) / tp.adjust), left[i] / out_lanes[i])
        outflow = np.zeros(n)
        for (i, _), f in zip(lanes, F, strict=True):
            outflow[i] += f
        if st.enabled:
            fc = a + (inflow if st.forecast_includes_transfers else 0.0)
            desired = np.maximum(0.0, fc + (B - st.target) / st.T)
            dC = (desired - C) / st.L
        B = B + dt * (a + inflow - S - outflow)
        if fixed and lanes:
            pipe = np.roll(pipe, -1, axis=1)
            pipe[:, -1] = 0.0
            pipe[:, lag - 1] += dt * F
        elif lanes:
            P = P + dt * (F - R)
        if st.enabled:
            Cn = np.maximum(0.0, C + dt * dC)
            effort += float(np.abs(Cn - C).sum())
            C = Cn
        arrived += dt * float(a.sum())
        completed += dt * float(S.sum())
        transit_now = float(pipe.sum() if fixed else P.sum())
        if np.any(B < -1e-8) or transit_now < -1e-8:
            raise ConservationError(f"negative stock at t={(k + 1) * dt:g} h")
        err = abs(float(B.sum()) + transit_now - (initial + arrived - completed))
        max_err = max(max_err, err)
        if err > 1e-7 * max(1.0, initial + arrived):
            raise ConservationError(f"ledger off by {err:g} loads at t={(k + 1) * dt:g} h")
        t = (k + 1) * dt
        for i in range(n):
            if empty_at[i] is None and B[i] <= 1e-9:
                empty_at[i] = t
        peak_q = np.maximum(peak_q, B)
        peak_transit = max(peak_transit, transit_now)
        series_t.append(t)
        series_B.append(B.copy())
        series_P.append(transit_now)
        series_C.append(C.copy())
    transit_end = float(pipe.sum() if fixed else P.sum())
    return {
        "final_queue": dict(zip(cfg.hubs, B.tolist(), strict=True)),
        "final_transit": transit_end,
        "outstanding": float(B.sum()) + transit_end,
        "completed": completed, "arrived": arrived,
        "peak_queue": dict(zip(cfg.hubs, peak_q.tolist(), strict=True)),
        "peak_transit": peak_transit,
        "queue_load_hours": dict(zip(cfg.hubs, q_area.tolist(), strict=True)),
        "transit_load_hours": transit_area,
        "total_load_hours": float(q_area.sum()) + transit_area,
        "hub_empty_at_hour": dict(zip(cfg.hubs, empty_at, strict=True)),
        "final_capacity": dict(zip(cfg.hubs, C.tolist(), strict=True)),
        "staffing_effort": effort,
        "max_ledger_error": max_err,
        "series": {"t": series_t, "queues": np.array(series_B).tolist(), "transit": series_P,
                   "capacity": np.array(series_C).tolist()},
    }


def run(cfg: FreightConfig, *, keep_series: bool = False) -> ToolResult:
    with timed() as elapsed:
        out = simulate(cfg)
    if not keep_series:
        out.pop("series")
    warns = []
    if cfg.staffing.enabled:
        warns.append("forecast includes transfers" if cfg.staffing.forecast_includes_transfers
                     else "forecast uses external arrivals only (transfers excluded)")
    return ToolResult(method="freight-hubs/euler", parameters=cfg.to_dict(), seed=None,
                      units={"time": "hour", "work": "load", "rate": "load/hour"},
                      solver={"method": "explicit-euler", "dt": cfg.dt, "horizon": cfg.horizon},
                      values=out, errors={"max_ledger_error": out["max_ledger_error"]},
                      warnings=warns, termination="time-limit", runtime_s=elapsed())


def rerun(result: ToolResult) -> ToolResult:
    """Repeat a saved run from its stored configuration."""
    if result.method != "freight-hubs/euler":
        raise ValueError("not a freight result")
    return run(FreightConfig.from_dict(result.parameters), keep_series="series" in result.values)


POLICIES: dict[str, TransferPolicy] = {
    "no-transfers": TransferPolicy(enabled=False),
    "transfers-2h": TransferPolicy(delay=2.0),
    "transfers-6h": TransferPolicy(delay=6.0),
    "transfers-6h-fixed": TransferPolicy(delay=6.0, transit="fixed"),
}


def compare_policies(capacity2: float = 100.0, dt: float = 0.125, graph: LabelledGraph | None = None
                     ) -> list[dict[str, Any]]:
    """The policy table of the experiment; ``graph`` defaults to the two-hub fixture."""
    g = graph or two_hubs()
    rows = []
    for name, pol in POLICIES.items():
        cfg = FreightConfig.on_graph(g, capacity=(100.0, capacity2), transfer=pol, dt=dt)
        v = simulate(cfg)
        rows.append({"policy": name, "capacity2": capacity2, "dt": dt, "outstanding": v["outstanding"],
                     "completed": v["completed"], "peak_local": max(v["peak_queue"].values()),
                     "peak_transit": v["peak_transit"], "load_hours": v["total_load_hours"],
                     "transit_load_hours": v["transit_load_hours"]})
    return rows


def staffing_sweep(Ts: tuple[float, ...] = (2.0, 4.0, 8.0), Ls: tuple[float, ...] = (2.0, 8.0),
                   include_transfers: bool = False, capacity2: float = 100.0) -> list[dict[str, Any]]:
    """Sweep T and L with the same arrival paths and the 2 h transfer policy."""
    rows = []
    for T in Ts:
        for L in Ls:
            cfg = FreightConfig(capacity=(100.0, capacity2), transfer=POLICIES["transfers-2h"],
                                staffing=Staffing(enabled=True, T=T, L=L,
                                                  forecast_includes_transfers=include_transfers))
            v = simulate(cfg)
            rows.append({"T": T, "L": L, "forecast_includes_transfers": include_transfers,
                         "peak_local": max(v["peak_queue"].values()), "queue_load_hours": sum(v["queue_load_hours"].values()),
                         "transit_load_hours": v["transit_load_hours"], "staffing_effort": v["staffing_effort"],
                         "completed": v["completed"], "outstanding": v["outstanding"],
                         "max_ledger_error": v["max_ledger_error"]})
    return rows
