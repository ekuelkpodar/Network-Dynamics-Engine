"""Engine E1, SIR epidemics with synergy (Pérez-Reche, Ludlam, Taraskin,
Gilligan 2011).

Executes :class:`~unde.spec.SynergyRule` on an undirected, unweighted
:class:`~unde.substrates.static.StaticGraph`.  Hosts are S, I or R; an
infected host stays infected for exactly tau and then is removed.  Each
infected donor d passes infection to each susceptible neighbour r at rate
lambda_dr(t) = max(0, alpha + beta_dr(t)), which changes whenever the
neighbourhood changes:

* ``recipient`` synergy (r-synergy): beta_dr = beta (n_r - 1), n_r the
  number of infected neighbours of r;
* ``donor`` synergy (d-synergy): beta_dr = beta n_d, n_d the number of
  infected hosts joined to d by a transmission (the host that infected d,
  and the hosts d has infected, while they are infected): the source's
  'connections of this host to other infectious hosts' (Fig. 1b), the bonds
  of its Appendix F.

The rates are constant between events, so the run is exact: the next
infection is drawn from the total rate and races the next removal (removals
come in the order of infection).  The whole epidemic is drawn when the run
starts, by the same kernel as ensembles, and then played one event per step.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SynergyRule
from .base import BatchOutput, Compiled, check_nodes
from .rng import exponential, randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState


@njit(cache=True)
def _infected_around(u, state, indptr, indices):  # type: ignore[no-untyped-def]
    c = 0
    for j in range(indptr[u], indptr[u + 1]):
        if state[indices[j]] == 1:
            c += 1
    return c


@njit(cache=True)
def _linked_around(d, state, donor, indptr, indices):  # type: ignore[no-untyped-def]
    """Infected neighbours of d joined to it by a transmission (d's infector, or
    hosts d infected)."""
    c = 0
    for j in range(indptr[d], indptr[d + 1]):
        w = indices[j]
        if state[w] == 1 and (donor[w] == d or donor[d] == w):
            c += 1
    return c


@njit(cache=True)
def _pair_rate(d, r, donor_mode, alpha, beta, state, donor, indptr, indices):  # type: ignore[no-untyped-def]
    """lambda_dr for infected d and susceptible r."""
    if donor_mode:
        lam = alpha + beta * _linked_around(d, state, donor, indptr, indices)
    else:
        lam = alpha + beta * (_infected_around(r, state, indptr, indices) - 1)
    return lam if lam > 0.0 else 0.0


@njit(cache=True)
def _rate(r, donor_mode, alpha, beta, state, donor, indptr, indices):  # type: ignore[no-untyped-def]
    """Total rate at which susceptible r is infected."""
    if state[r] != 0:
        return 0.0
    total = 0.0
    for j in range(indptr[r], indptr[r + 1]):
        d = indices[j]
        if state[d] == 1:
            total += _pair_rate(d, r, donor_mode, alpha, beta, state, donor, indptr, indices)
    return total


@njit(cache=True)
def _touch(u, donor_mode, alpha, beta, state, donor, rates, indptr, indices):  # type: ignore[no-untyped-def]
    """Recompute the rates of every node within two links of u (u included)."""
    rates[u] = _rate(u, donor_mode, alpha, beta, state, donor, indptr, indices)
    for j in range(indptr[u], indptr[u + 1]):
        v = indices[j]
        rates[v] = _rate(v, donor_mode, alpha, beta, state, donor, indptr, indices)
        for k in range(indptr[v], indptr[v + 1]):
            w = indices[k]
            rates[w] = _rate(w, donor_mode, alpha, beta, state, donor, indptr, indices)


@njit(cache=True)
def epidemic(n, nodes, n_random, alpha, beta, tau, donor_mode, indptr, indices, rng):  # type: ignore[no-untyped-def]
    """One epidemic to its end.  Returns the infection time and donor of every
    node (NaN and -1 when never infected; donor -1 for initial hosts) and the
    events in order: time, node, kind (1 infection, 2 removal), donor."""
    state = np.zeros(n, np.int8)
    t_inf = np.full(n, np.nan)
    donor = np.full(n, -1, np.int64)
    queue = np.empty(n, np.int64)
    tail = 0
    for v in nodes:
        state[v] = 1
        t_inf[v] = 0.0
        queue[tail] = v
        tail += 1
    while tail - nodes.shape[0] < n_random:
        v = randint(rng, n)
        if state[v] == 0:
            state[v] = 1
            t_inf[v] = 0.0
            queue[tail] = v
            tail += 1
    rates = np.zeros(n)
    for v in range(n):
        rates[v] = _rate(v, donor_mode, alpha, beta, state, donor, indptr, indices)
    ev_t = np.empty(2 * n)
    ev_v = np.empty(2 * n, np.int64)
    ev_k = np.empty(2 * n, np.int8)
    ev_d = np.empty(2 * n, np.int64)
    m = 0
    for i in range(tail):
        ev_t[m] = 0.0
        ev_v[m] = queue[i]
        ev_k[m] = 1
        ev_d[m] = -1
        m += 1
    head = 0
    t = 0.0
    while head < tail:
        total = rates.sum()
        t_rec = t_inf[queue[head]] + tau
        dt = exponential(rng, total) if total > 0.0 else np.inf
        if t + dt < t_rec:
            t += dt
            x = uniform(rng) * total
            r = -1
            acc = 0.0
            for v in range(n):
                if rates[v] > 0.0:
                    r = v
                    acc += rates[v]
                    if acc > x:
                        break
            y = uniform(rng) * rates[r]
            acc = 0.0
            d = -1
            for j in range(indptr[r], indptr[r + 1]):
                w = indices[j]
                if state[w] == 1:
                    lam = _pair_rate(w, r, donor_mode, alpha, beta, state, donor, indptr, indices)
                    if lam > 0.0:
                        d = w
                        acc += lam
                        if acc > y:
                            break
            state[r] = 1
            t_inf[r] = t
            donor[r] = d
            queue[tail] = r
            tail += 1
            ev_t[m] = t
            ev_v[m] = r
            ev_k[m] = 1
            ev_d[m] = d
            m += 1
            _touch(r, donor_mode, alpha, beta, state, donor, rates, indptr, indices)
        else:
            u = queue[head]
            head += 1
            t = t_rec
            state[u] = 2
            ev_t[m] = t
            ev_v[m] = u
            ev_k[m] = 2
            ev_d[m] = -1
            m += 1
            _touch(u, donor_mode, alpha, beta, state, donor, rates, indptr, indices)
    return t_inf, donor, ev_t[:m], ev_v[:m], ev_k[:m], ev_d[:m]


@njit(cache=True, parallel=True)
def _batch(seeds, n, nodes, n_random, alpha, beta, tau, donor_mode, limit, indptr, indices):  # type: ignore[no-untyped-def]
    n_real = seeds.shape[0]
    ever = np.zeros(n_real, np.int64)
    end = np.zeros(n_real)
    cut = np.zeros(n_real, np.bool_)
    for r in prange(n_real):
        rng = seed_state(seeds[r])
        t_inf, _, ev_t, _, _, _ = epidemic(n, nodes, n_random, alpha, beta, tau, donor_mode, indptr,
                                           indices, rng)
        c = 0
        for v in range(n):
            if t_inf[v] <= limit:
                c += 1
        ever[r] = c
        last = ev_t[ev_t.shape[0] - 1]
        if last > limit:
            cut[r] = True
            end[r] = limit
        else:
            end[r] = last
    return ever, end, cut


def _seeds(init: InitSpec, n: int) -> tuple[NDArray[np.int64], int]:
    if init.mode == "nodes":
        return check_nodes(init.nodes, n), 0
    if init.mode == "random":
        if init.count > n:
            raise ValueError("more initial nodes than nodes")
        return np.empty(0, np.int64), int(init.count)
    raise ValueError(f"init mode {init.mode!r} is not available for this model")


class SynergyEngine(SteppedEngine):
    """Engine E1 for SIR epidemics with synergy (see the module docstring)."""

    code = "E1"
    default_max_steps = 10_000_000
    time_label = "Time"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SynergyRule)
        if not float(params[rule.rate_param]) >= 0.0:
            raise ValueError(f"{spec.id}: {rule.rate_param} must be zero or positive")
        if not np.isfinite(float(params[rule.synergy_param])):
            raise ValueError(f"{spec.id}: {rule.synergy_param} must be a number")
        if not float(params[rule.period_param]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.period_param} must be positive")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SynergyRule)
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights")
        return {"indptr": np.asarray(graph.indptr, np.int64), "indices": np.asarray(graph.indices, np.int64),
                "alpha": float(params[rule.rate_param]), "beta": float(params[rule.synergy_param]),
                "tau": float(params[rule.period_param]), "donor": rule.synergy == "donor"}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("S", "I", "R")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("S", "I", "R", "ever infected")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        nodes, n_random = _seeds(init, n)
        rng = seed_state(np.uint64(state.seed))
        t_inf, donor, ev_t, ev_v, ev_k, ev_d = epidemic(n, nodes, n_random, c["alpha"], c["beta"],
                                                        c["tau"], c["donor"], c["indptr"],
                                                        c["indices"], rng)
        n0 = int(np.sum((ev_k == 1) & (ev_t == 0.0)))
        codes = np.zeros(n, np.int8)
        codes[ev_v[:n0]] = 1
        state.codes = codes
        state.data.update(t_inf=t_inf, donor=donor, ev_t=ev_t, ev_v=ev_v, ev_k=ev_k, ev_d=ev_d,
                          pos=n0, n0=n0, ever=n0)

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        counts = np.bincount(state.codes, minlength=3)
        return [float(counts[0]), float(counts[1]), float(counts[2]), float(state.data["ever"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        assert state.codes is not None
        if d["pos"] >= d["ev_t"].size:
            return "absorbed"
        i = d["pos"]
        v = int(d["ev_v"][i])
        state.codes[v] = d["ev_k"][i]
        if d["ev_k"][i] == 1:
            d["ever"] += 1
        state.time = float(d["ev_t"][i])
        d["pos"] = i + 1
        return "absorbed" if d["pos"] >= d["ev_t"].size else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        n = state.compiled.graph.n_nodes
        return {"n_nodes": int(n), "initially_infected": int(d["n0"]), "ever_infected": int(d["ever"]),
                "infected_fraction": d["ever"] / n, "end_time": float(state.time),
                "events": int(d["pos"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        assert state.codes is not None
        shown = d["ev_v"][:d["pos"]][d["ev_k"][:d["pos"]] == 1]
        t_inf = np.full(d["t_inf"].size, np.nan)
        donor = np.full(d["t_inf"].size, -1, np.int64)
        t_inf[shown] = d["t_inf"][shown]
        donor[shown] = d["donor"][shown]
        return {"infection_time": t_inf, "donor": donor, "final_state": state.codes.copy()}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        k = d["pos"]
        return {"time": d["ev_t"][:k].copy(), "node": d["ev_v"][:k].copy(),
                "kind": d["ev_k"][:k].astype(np.int64), "donor": d["ev_d"][:k].copy()}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        n = int(state.compiled.graph.n_nodes)
        return max(1, (2 * n) // max(n_frames, 1))

    def run_batch(self, compiled: Compiled, init: InitSpec, seeds: NDArray[np.uint64], stop: StopSpec,
                  *, n_grid: int = 0, keep_series: bool = False,
                  keep_node_times: bool = False) -> BatchOutput:
        if keep_series or keep_node_times:
            raise ValueError(f"engine {self.code} ensembles return scalars only; "
                             "run single realisations for series and node data")
        c = compiled.data
        n = int(compiled.graph.n_nodes)
        nodes, n_random = _seeds(init, n)
        limit = np.inf if stop.max_time is None else float(stop.max_time)
        ever, end, cut = _batch(np.asarray(seeds, np.uint64), n, nodes, n_random, c["alpha"], c["beta"],
                                c["tau"], c["donor"], limit, c["indptr"], c["indices"])
        n0 = nodes.size + n_random
        return BatchOutput(
            scalars={"n_nodes": np.full(ever.size, n, np.int64),
                     "initially_infected": np.full(ever.size, n0, np.int64), "ever_infected": ever,
                     "infected_fraction": ever / n, "end_time": end},
            stop_reason=np.where(cut, 1, 0).astype(np.int64))
