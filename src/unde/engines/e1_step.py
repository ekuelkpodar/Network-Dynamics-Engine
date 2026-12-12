"""Engine E1, one-step contagion: discrete time, a node passes on what it
carries for exactly one time step.

Executes :class:`~unde.spec.StepContagionRule` specs on static undirected
graphs.  It shares the engine code E1 with the event-driven compartmental
engine (:mod:`unde.engines.e1_discrete`); :func:`unde.engines.engine_for`
picks the implementation from the kind of rule.

Two families of models are parameterisations of this rule:

* Reed-Frost epidemics, one or several at once on the same network, each with
  its own transmission probability and its own time step (Karrer and Newman
  2011).  A node that has carried a contagion never carries another.
* Excitable cellular automata: one contagion, a node that has fired is
  refractory for a fixed number of steps and then susceptible again, and
  every node can also fire spontaneously (Kinouchi and Copelli 2006).

One step of the engine is one instant at which at least one contagion ticks.
Everything that happens at an instant is decided from the node states just
before it:

1. every carrier of a ticking contagion tries each susceptible neighbour once;
2. with a drive, each susceptible node that was not reached fires with
   probability 1 - exp(-rate * time step);
3. the carriers move to the ``after`` state, the nodes reached become
   carriers (a node reached by several contagions takes one, by the tie
   rule), and nodes whose refractory time is over become susceptible.

Ticks of different contagions count as the same instant when their times
differ by less than one part in 10^9 (0.3 * 10 and 3 are the same instant).

Randomness: the choice of initial nodes and the link probabilities come from
the realisation's NumPy generator; the transmission draws inside the compiled
kernels come from a xoshiro256++ stream seeded with the same realisation seed
(:mod:`unde.engines.rng`).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, StepContagionRule
from .base import Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

#: relative tolerance within which two tick times are the same instant
SAME_INSTANT = 1e-9


@njit(cache=True, nogil=True)
def _transmit(indptr, indices, link_p, p_all, carriers, code, mark, bit, reached, n_reached, rng):  # type: ignore[no-untyped-def]
    """Carriers try their susceptible (code 0) neighbours.  A node reached by
    this contagion gets ``bit`` set in ``mark`` and, if no other contagion had
    reached it at this instant, is appended to ``reached``."""
    per_link = link_p.shape[0] > 0
    for i in range(carriers.shape[0]):
        u = carriers[i]
        for j in range(indptr[u], indptr[u + 1]):
            v = indices[j]
            if code[v] != 0 or mark[v] & bit:
                continue
            p = link_p[j] if per_link else p_all
            if uniform(rng) < p:
                if mark[v] == 0:
                    reached[n_reached] = v
                    n_reached += 1
                mark[v] |= bit
    return n_reached


@njit(cache=True, nogil=True)
def _drive(lam, code, mark, bit, reached, n_reached, rng):  # type: ignore[no-untyped-def]
    """Each susceptible node not yet reached fires with probability ``lam``.

    Nodes are visited by geometric jumps: every node is hit independently with
    probability ``lam`` and hits on nodes that are not susceptible are ignored,
    which is the same law as one draw per susceptible node."""
    n = code.shape[0]
    if lam <= 0.0:
        return n_reached
    if lam >= 1.0:
        for v in range(n):
            if code[v] == 0 and mark[v] == 0:
                reached[n_reached] = v
                n_reached += 1
                mark[v] |= bit
        return n_reached
    log_q = math.log1p(-lam)
    v = -1
    while True:
        jump = math.log(1.0 - uniform(rng)) / log_q  # nodes passed over before the next hit
        if jump >= n - v - 1:
            break
        v += 1 + int(jump)
        if code[v] == 0 and mark[v] == 0:
            reached[n_reached] = v
            n_reached += 1
            mark[v] |= bit
    return n_reached


@njit(cache=True, nogil=True)
def _resolve(reached, n_reached, mark, n_contagions, tie, winner, rng):  # type: ignore[no-untyped-def]
    """Decide which contagion each reached node takes; clears ``mark``.

    ``tie`` is the index of the contagion that wins a tie, or -1 for a fair
    draw among the contagions that reached the node."""
    for i in range(n_reached):
        v = reached[i]
        m = mark[v]
        mark[v] = 0
        count = 0
        first = -1
        for k in range(n_contagions):
            if m & (1 << k):
                count += 1
                if first < 0:
                    first = k
        if count == 1:
            winner[i] = first
        elif tie >= 0 and m & (1 << tie):
            winner[i] = tie
        else:
            pick = randint(rng, count)
            for k in range(n_contagions):
                if m & (1 << k):
                    if pick == 0:
                        winner[i] = k
                        break
                    pick -= 1


def _mates(graph: Any) -> NDArray[np.int64]:
    """For every stored link u -> v of an undirected graph, the position of v -> u."""
    n = graph.n_nodes
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(graph.indptr))
    cols = graph.indices.astype(np.int64)
    forward = np.argsort(rows * n + cols, kind="stable")
    backward = np.argsort(cols * n + rows, kind="stable")
    mate = np.empty(rows.size, np.int64)
    mate[backward] = forward
    return mate


class StepContagionEngine(SteppedEngine):
    """Engine E1 for :class:`~unde.spec.StepContagionRule`; see the module docstring."""

    code = "E1"
    #: chosen: such a model can run for ever (a driven excitable network has no end state)
    default_max_steps = 10_000
    time_label = "Time"
    init_modes = ("random", "nodes")
    threaded = True

    # ---- description -----------------------------------------------------
    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, StepContagionRule)
        return (rule.susceptible, *(s for c in rule.contagions for s in (c.name, c.after)))

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return self.states(compiled)

    # ---- checks ----------------------------------------------------------
    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, StepContagionRule)
        for c in rule.contagions:
            s = float(params[c.strength])
            if s < 0 or (rule.strength_is == "link-probability" and s > 1):
                raise ValueError(f"{spec.id}: {c.strength} must be "
                                 + ("a probability" if rule.strength_is == "link-probability"
                                    else "non-negative"))
            if c.period is not None and not float(params[c.period]) > 0:
                raise ValueError(f"{spec.id}: {c.period} is a time step and must be positive")
        if rule.cycle is not None:
            n = float(params[rule.cycle])
            if n != int(n) or n < 2:
                raise ValueError(f"{spec.id}: {rule.cycle} must be a whole number, at least 2")
        if rule.drive is not None and float(params[rule.drive]) < 0:
            raise ValueError(f"{spec.id}: {rule.drive} is a rate and cannot be negative")
        if rule.links is not None and params[rule.links] not in ("equal", "uniform-random"):
            raise ValueError(f"{spec.id}: {rule.links} must be 'equal' or 'uniform-random'")
        if rule.tie is not None:
            allowed = ("random", *(c.name for c in rule.contagions))
            if params[rule.tie] not in allowed:
                raise ValueError(f"{spec.id}: {rule.tie} must be one of {allowed}")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, StepContagionRule)
        n = graph.n_nodes
        if n < 1:
            raise ValueError(f"{spec.id}: the graph has no nodes")
        if len(rule.contagions) > 7:
            raise ValueError(f"{spec.id}: at most 7 contagions")
        mean_degree = graph.indices.size / n
        random_links = rule.links is not None and params[rule.links] == "uniform-random"
        mean_p = []
        for c in rule.contagions:
            s = float(params[c.strength])
            if rule.strength_is == "branching-ratio":
                if mean_degree == 0:
                    if s > 0:
                        raise ValueError(f"{spec.id}: the graph has no links, so {c.strength} must be 0")
                else:
                    s /= mean_degree
            top = 2 * s if random_links else s
            if top > 1:
                what = ("twice " if random_links else "") + f"{c.strength} divided by the mean degree"
                raise ValueError(
                    f"{spec.id}: {what} ({mean_degree:.4g}) is the largest link probability and "
                    f"cannot exceed 1; lower {c.strength} or use a denser graph")
            mean_p.append(s)
        periods = [1.0 if c.period is None else float(params[c.period]) for c in rule.contagions]
        tie = -1
        if rule.tie is not None and params[rule.tie] != "random":
            tie = [c.name for c in rule.contagions].index(str(params[rule.tie]))
        return {
            "mean_p": mean_p, "periods": periods, "tie": tie, "random_links": random_links,
            "mate": _mates(graph) if random_links else None,
            "cycle": None if rule.cycle is None else int(params[rule.cycle]),
            "drive": 0.0 if rule.drive is None else float(params[rule.drive]),
            "indptr": graph.indptr, "indices": graph.indices,
        }

    # ---- run -------------------------------------------------------------
    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        k = len(c["periods"])
        gen = generator(state.seed)
        nodes = choose_nodes(init, n, gen)
        if init.mode == "random":
            gen.shuffle(nodes)  # so that which contagion a node gets does not depend on its number
        codes = np.zeros(n, np.int8)
        carriers = [nodes[i::k].astype(np.int32) for i in range(k)]
        for i, who in enumerate(carriers):
            codes[who] = 1 + 2 * i
        no_p = np.empty(0, np.float64)
        link_p = [no_p] * k
        if c["random_links"]:
            # one probability per undirected link, uniform on [0, 2 * mean], the same both ways
            mate = c["mate"]
            lower = np.arange(mate.size) <= mate
            for i in range(k):
                u = gen.random(mate.size) * (2.0 * c["mean_p"][i])
                link_p[i] = np.where(lower, u, u[mate])
        state.codes = codes
        state.data.update(
            rng=seed_state(np.uint64(state.seed)), carriers=carriers, link_p=link_p,
            ticks=[0] * k, counts=np.bincount(codes, minlength=1 + 2 * k).astype(np.int64),
            acquired=np.array([who.size for who in carriers], np.int64),
            mark=np.zeros(n, np.int8), reached=np.empty(n, np.int32), winner=np.empty(n, np.int8),
            resting=deque(), initial=codes.copy(), activity=0.0, last_active=0.0,
        )

    def _alive(self, state: SteppedState) -> bool:
        d = state.data
        return bool(state.compiled.data["drive"] > 0 or d["resting"]
                    or any(who.size for who in d["carriers"]))

    def _row(self, state: SteppedState) -> list[float]:
        return [float(v) for v in state.data["counts"]]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        codes = state.codes
        assert codes is not None
        if not self._alive(state):
            return "absorbed"
        k = len(c["periods"])
        drive = c["drive"]
        # the next instant: the earliest tick among contagions that still have carriers
        # (a single contagion with a drive or a refractory time ticks as long as the run lasts)
        live = [i for i in range(k) if d["carriers"][i].size or k == 1]
        times = {i: (d["ticks"][i] + 1) * c["periods"][i] for i in live}
        t = min(times.values())
        now = [i for i in live if times[i] - t <= SAME_INSTANT * max(1.0, t)]
        rng, mark, reached = d["rng"], d["mark"], d["reached"]
        n_reached = 0
        for i in now:
            n_reached = _transmit(c["indptr"], c["indices"], d["link_p"][i], c["mean_p"][i],
                                  d["carriers"][i], codes, mark, 1 << i, reached, n_reached, rng)
        if drive > 0:
            lam = -math.expm1(-drive * c["periods"][0])
            n_reached = _drive(lam, codes, mark, 1, reached, n_reached, rng)
        winner = d["winner"]
        _resolve(reached, n_reached, mark, k, c["tie"], winner, rng)
        got, won = reached[:n_reached], winner[:n_reached]
        cycle = c["cycle"]
        for i in now:
            old = d["carriers"][i]
            d["ticks"][i] += 1
            if cycle is None:
                codes[old] = 2 + 2 * i
            elif cycle == 2:
                codes[old] = 0
            else:
                codes[old] = 2
                if old.size:
                    d["resting"].append((d["ticks"][0] + cycle - 2, old))
            new = got[won == i].copy() if k > 1 else got.copy()
            codes[new] = 1 + 2 * i
            d["carriers"][i] = new
            d["acquired"][i] += new.size
        while d["resting"] and d["resting"][0][0] <= d["ticks"][0]:
            codes[d["resting"].popleft()[1]] = 0
        d["counts"] = np.bincount(codes, minlength=1 + 2 * k).astype(np.int64)
        state.time = float(t)
        carrying = int(sum(who.size for who in d["carriers"]))
        d["activity"] += carrying
        if carrying:
            d["last_active"] = state.time
        return None if self._alive(state) else "absorbed"

    # ---- results ---------------------------------------------------------
    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        rule = state.compiled.rule
        n = state.compiled.graph.n_nodes
        out: dict[str, Any] = {"n_nodes": n, "steps": state.step, "duration": float(d["last_active"])}
        for name, v in zip(self.states(state.compiled), d["counts"], strict=True):
            out[f"final_{name.replace(' ', '_')}"] = int(v)
        for i, con in enumerate(rule.contagions):
            key = con.name.replace(" ", "_")
            out[f"total_{key}"] = int(d["acquired"][i])
            if rule.cycle is None:
                out[f"fraction_{key}"] = float(d["acquired"][i]) / n
        if len(rule.contagions) == 1:
            # the mean over the steps made of the fraction of nodes carrying the contagion
            out["mean_activity"] = d["activity"] / (n * state.step) if state.step else float("nan")
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "initial_state": state.data["initial"]}
