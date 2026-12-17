"""Engine E2, an infection that crosses each link after a random delay.

Executes :class:`~unde.spec.TransmissionDelayRule`: the continuous-time
diffusion model of Gomez-Rodriguez, Balduzzi and Schölkopf (Sec. 2 and the
experimental set-up of Sec. 4.1 of the source).  Every directed link j -> i
has a transmission rate; once j is infected, the time until it would infect
i is drawn from the link's transmission density (exponential, power-law or
Rayleigh, the source's Table 1), and a node is infected at the first of
these times over its infected in-neighbours.

The run is exact and event by event.  When a node becomes infected, one
delay is drawn for each of its out-links to a node that is not yet infected
and the resulting time is put on a heap; the earliest time on the heap whose
target is still uninfected is the next infection.  A delay drawn for a link
is independent of everything else, so drawing it when its source becomes
infected (and not at all when the target is infected already) gives the same
process as drawing all delays beforehand and taking shortest paths.

One step is one infection.  Every link is used at most once, so a run does
at most (number of links) heap operations.  A delay that is not finite (a
rate of 0, or a power-law delay beyond the largest floating-point number)
means that the link does not transmit.
"""

from __future__ import annotations

import heapq
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, TransmissionDelayRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

TRANSMISSIONS = ("exponential", "power-law", "rayleigh")
RATE_SOURCES = ("uniform-draw", "edge-weights")
#: seed of the generator that draws the rates of ``uniform-draw``; fixed, so that the
#: rates belong to the network and are the same in every run (the source draws them once)
RATE_SEED = 0

NOT_INFECTED, INFECTED = 0, 1


def link_rates(graph: Any, source: str, low: float, high: float) -> NDArray[np.float64]:
    """The transmission rate of every stored directed link, in the order of
    ``graph.indices`` (an undirected link is stored once per direction)."""
    m = int(np.asarray(graph.indices).size)
    if source == "edge-weights":
        if graph.weights is None:
            raise ValueError("link weights were asked for as transmission rates but the network has no weights")
        rates = np.asarray(graph.weights, np.float64).copy()
        if np.any(rates < 0) or not np.all(np.isfinite(rates)):
            raise ValueError("link weights used as transmission rates must be finite and not negative")
        return rates
    return np.random.Generator(np.random.PCG64(RATE_SEED)).uniform(low, high, m)


def draw_delays(kind: str, rates: NDArray[np.float64], delta: float,
                rng: np.random.Generator) -> NDArray[np.float64]:
    """One delay per rate, by inverting the survival functions of the source's
    Table 1: exp(-a d), (d / delta)^(-a) for d > delta, exp(-a d^2 / 2)."""
    u = 1.0 - rng.random(rates.size)  # in (0, 1]
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        if kind == "exponential":
            d = -np.log(u) / rates
        elif kind == "power-law":
            d = delta * u ** (-1.0 / rates)
        else:
            d = np.sqrt(-2.0 * np.log(u) / rates)
    d = np.asarray(d, np.float64)
    d[~(rates > 0)] = np.inf
    d[np.isnan(d)] = np.inf
    return d


class TransmissionDelayEngine(SteppedEngine):
    """Engine E2 for :class:`~unde.spec.TransmissionDelayRule` (see the module docstring)."""

    code = "E2"
    default_max_steps = 50_000_000  # infections; a run has at most n_nodes of them
    time_label = "Time"
    allow_directed = True
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TransmissionDelayRule)
        if params[rule.transmission] not in TRANSMISSIONS:
            raise ValueError(f"{spec.id}: {rule.transmission} must be one of {TRANSMISSIONS}")
        if params[rule.rates] not in RATE_SOURCES:
            raise ValueError(f"{spec.id}: {rule.rates} must be one of {RATE_SOURCES}")
        low, high = float(params[rule.rate_low]), float(params[rule.rate_high])
        if not (np.isfinite(low) and np.isfinite(high) and 0.0 <= low <= high):
            raise ValueError(f"{spec.id}: the rates must satisfy 0 <= {rule.rate_low} <= {rule.rate_high}")
        delta = float(params[rule.delta])
        if not (np.isfinite(delta) and delta > 0):
            raise ValueError(f"{spec.id}: {rule.delta} must be greater than 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, TransmissionDelayRule)
        try:
            rates = link_rates(graph, str(params[rule.rates]), float(params[rule.rate_low]),
                               float(params[rule.rate_high]))
        except ValueError as exc:
            raise ValueError(f"{spec.id}: {exc}") from None
        return {"rates": rates, "kind": str(params[rule.transmission]), "delta": float(params[rule.delta]),
                "targets": np.asarray(graph.indices, np.int64),
                "indptr": np.asarray(graph.indptr, np.int64)}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("not infected", "infected")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("infected", "not infected")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = int(state.compiled.graph.n_nodes)
        rng = generator(state.seed)
        start = choose_nodes(init, n, rng)
        codes = np.zeros(n, np.int8)
        codes[start] = INFECTED
        times = np.full(n, np.nan)
        times[start] = 0.0
        state.codes = codes
        state.data.update(rng=rng, times=times, parent=np.full(n, -1, np.int64), heap=[],
                          n_infected=int(start.size), n_start=int(start.size))
        for node in start:
            self._schedule(state, int(node), 0.0)

    def _schedule(self, state: SteppedState, node: int, now: float) -> None:
        """Draw the delays of the links out of the newly infected ``node``."""
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        lo, hi = int(c["indptr"][node]), int(c["indptr"][node + 1])
        targets = c["targets"][lo:hi]
        open_ = state.codes[targets] == NOT_INFECTED
        if not open_.any():
            return
        delays = draw_delays(c["kind"], c["rates"][lo:hi][open_], c["delta"], d["rng"])
        when = now + delays
        keep = np.isfinite(when)
        for t, target in zip(when[keep].tolist(), targets[open_][keep].tolist(), strict=True):
            heapq.heappush(d["heap"], (t, target, node))

    def _next(self, state: SteppedState) -> tuple[float, int, int] | None:
        """The earliest scheduled infection of a node that is still uninfected
        (left on the heap), or ``None``."""
        heap = state.data["heap"]
        assert state.codes is not None
        while heap:
            if state.codes[heap[0][1]] == NOT_INFECTED:
                return heap[0]  # type: ignore[no-any-return]
            heapq.heappop(heap)
        return None

    def _accept(self, state: SteppedState) -> None:
        d = state.data
        assert state.codes is not None
        t, node, parent = heapq.heappop(d["heap"])
        state.codes[node] = INFECTED
        d["times"][node] = t
        d["parent"][node] = parent
        d["n_infected"] += 1
        state.time = float(t)
        self._schedule(state, int(node), float(t))

    def _row(self, state: SteppedState) -> list[float]:
        k = int(state.data["n_infected"])
        return [float(k), float(int(state.compiled.graph.n_nodes) - k)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        if self._next(state) is None:
            return "absorbed"
        self._accept(state)
        return None

    def advance(self, state: SteppedState, stop: StopSpec) -> str:
        """Infect nodes in order of time until no infection is scheduled, the
        step limit, or the next infection would come after ``max_time`` (it
        then stays scheduled, so the run can be continued with a later limit)."""
        limit = self.default_max_steps if stop.max_steps is None else int(stop.max_steps)
        if state.stop_reason in ("step-limit", "time-limit"):
            state.stop_reason = None
        while state.stop_reason is None:
            nxt = self._next(state)
            if nxt is None:
                state.stop_reason = "absorbed"
                break
            if state.step >= limit:
                return "step-limit"
            if stop.max_time is not None and nxt[0] > stop.max_time:
                return "time-limit"
            self._accept(state)
            state.step += 1
            self._record(state)
        return state.stop_reason

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return max(1, int(state.compiled.graph.n_nodes) // max(1, n_frames))

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        n = int(state.compiled.graph.n_nodes)
        return {"n_infected": int(d["n_infected"]), "infected_fraction": d["n_infected"] / n,
                "n_start": int(d["n_start"]), "last_infection_time": float(np.nanmax(d["times"]))}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "infection_time": d["times"].copy(),
                "infected_by": d["parent"].copy()}
