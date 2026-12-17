"""Engine E1, local fields: two-state nodes set by the sign of a local field.

Two rule kinds live here.  They share the engine code E1 with the event-driven
compartmental engine (:mod:`unde.engines.e1_discrete`);
:func:`unde.engines.engine_for` picks the implementation from the kind of rule.

* :class:`FieldSweepEngine` executes :class:`~unde.spec.FieldSweepRule`: spins
  with random local fields at zero temperature while an external field is
  swept slowly (Sethna et al. 1993).  One step is one avalanche.
* :class:`ThresholdUnitEngine` executes :class:`~unde.spec.ThresholdUnitRule`:
  0/1 units examined one at a time at random moments and set by comparing
  their input with a threshold (Hopfield 1982).  One step is one mean interval
  between two examinations of the same unit.

Field sweep, exactly.  Let g_i = sum_j J_ij s_j + f_i be the local field of
node i without the external field H.  On a rising leg the next node to flip is
the -1 node with the largest g; it flips when H reaches -g_i.  H is set to that
value and the node flips; each flip adds 2 J_ij to the g of its neighbours, and
every -1 node whose g + H is now >= 0 flips as well.  Flips are processed in
shells (the nodes destabilised by one shell form the next), but with couplings
that are not negative the set of nodes that flip does not depend on the order.
A falling leg is the mirror image.  The nodes waiting to flip are kept in a
binary heap ordered by g; an entry whose g has changed since it was pushed is
recognised as stale when it reaches the top and dropped.

Randomness: the random fields, the starting state and the order of
examinations come from the realisation's NumPy generator.  The stored states
of the threshold units come from a generator seeded with the model's own
``memory_seed``, so that they are the same in every realisation.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import FieldSweepRule, ModelSpec, ThresholdUnitRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


# ------------------------------------------------------------ field sweep
@njit(cache=True, nogil=True)
def _push(key: Floats, ids: Ints, size: int, k: float, i: int) -> int:
    """Add (k, i) to the max-heap held in ``key``/``ids``; returns the new size."""
    j = size
    key[j] = k
    ids[j] = i
    while j > 0:
        p = (j - 1) >> 1
        if key[p] >= key[j]:
            break
        key[p], key[j] = key[j], key[p]
        ids[p], ids[j] = ids[j], ids[p]
        j = p
    return size + 1


@njit(cache=True, nogil=True)
def _sift_down(key: Floats, ids: Ints, size: int, j: int) -> None:
    while True:
        left = 2 * j + 1
        right = left + 1
        m = j
        if left < size and key[left] > key[m]:
            m = left
        if right < size and key[right] > key[m]:
            m = right
        if m == j:
            return
        key[m], key[j] = key[j], key[m]
        ids[m], ids[j] = ids[j], ids[m]
        j = m


@njit(cache=True, nogil=True)
def _pop(key: Floats, ids: Ints, size: int) -> int:
    """Remove the top of the heap; returns the new size."""
    size -= 1
    if size > 0:
        key[0] = key[size]
        ids[0] = ids[size]
        _sift_down(key, ids, size, 0)
    return size


@njit(cache=True, nogil=True)
def load_heap(spins: NDArray[np.int8], g: Floats, d: int, key: Floats, ids: Ints) -> int:
    """Fill the heap with every node that can flip on a leg of direction ``d``
    (+1 rising, -1 falling): the nodes at -d, keyed by d * g.  Returns its size."""
    size = 0
    for i in range(spins.size):
        if spins[i] == -d:
            key[size] = d * g[i]
            ids[size] = i
            size += 1
    for j in range(size // 2 - 1, -1, -1):
        _sift_down(key, ids, size, j)
    return size


@njit(cache=True, nogil=True)
def sweep(spins: NDArray[np.int8], g: Floats, indptr: Ints, indices: NDArray[np.int32], coupling: Floats,
          key: Floats, ids: Ints, heap_size: Ints, field: Floats, d: int, target: float, limit: int,
          out_field: Floats, out_size: Ints, out_duration: Ints, queue: Ints) -> tuple[int, bool]:
    """Up to ``limit`` avalanches of a leg of direction ``d`` towards the field ``target``.

    ``heap_size[0]`` and ``field[0]`` carry the heap size and the external field
    in and out.  For each avalanche the field at which it started, the number
    of nodes that flipped and the number of shells are written to the ``out_``
    arrays.  Returns (avalanches done, whether the leg is over: no node left
    to flip, or the next one would flip beyond ``target``).
    """
    size = heap_size[0]
    h = field[0]
    count = 0
    over = False
    while count < limit:
        while size > 0:
            i = ids[0]
            if spins[i] == -d and key[0] == d * g[i]:
                break
            size = _pop(key, ids, size)  # flipped already, or pushed again with a newer g
        if size == 0:
            over = True
            break
        trigger = -d * key[0]
        if d * trigger > d * target:
            over = True
            break
        if d * trigger > d * h:
            h = trigger
        first = ids[0]
        size = _pop(key, ids, size)
        spins[first] = d
        queue[0] = first
        head = 0
        tail = 1
        shells = 0
        while head < tail:
            end = tail
            shells += 1
            for q in range(head, end):
                u = queue[q]
                for e in range(indptr[u], indptr[u + 1]):
                    v = indices[e]
                    g[v] += 2.0 * d * coupling[e]
                    if spins[v] == -d:
                        if d * (g[v] + h) >= 0.0:
                            spins[v] = d
                            queue[tail] = v
                            tail += 1
                        else:
                            size = _push(key, ids, size, d * g[v], v)
            head = end
        out_field[count] = h
        out_size[count] = tail
        out_duration[count] = shells
        count += 1
    heap_size[0] = size
    field[0] = h
    return count, over


def _new_tally() -> dict[str, float]:
    return {"avalanches": 0, "flipped": 0, "largest": 0, "field_at_largest": math.nan, "longest": 0,
            "steps": 0}


class FieldSweepEngine(SteppedEngine):
    """Engine E1 for field sweeps (see the module docstring).  The model has no
    free initial condition: every run starts with all nodes in ``states[0]``."""

    code = "E1"
    default_max_steps = 10_000_000
    time_label = "Avalanche"
    substrate_kinds = ("static",)
    #: avalanches per kernel call when a whole run is done at once
    chunk = 4096

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, FieldSweepRule)
        if float(params[rule.coupling]) < 0:
            raise ValueError(f"{spec.id}: the coupling must not be negative")
        if float(params[rule.disorder]) < 0:
            raise ValueError(f"{spec.id}: the disorder must not be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, FieldSweepRule)
        weights = np.ones(graph.indices.size) if graph.weights is None else np.asarray(graph.weights, np.float64)
        if weights.size and float(weights.min()) < 0:
            raise ValueError(f"{spec.id}: link weights must not be negative (with negative couplings the "
                             "result of an avalanche would depend on the order of the flips)")
        coupling = float(params[rule.coupling]) * weights
        legs: list[tuple[int, float]]
        mode = params[rule.sweep]
        if mode == "up":
            legs = [(1, math.inf)]
        elif mode == "loop":
            legs = [(1, math.inf), (-1, -math.inf)]
        else:
            legs = []
            at = -math.inf
            for value in np.atleast_1d(np.asarray(params[rule.turning_fields], np.float64)):
                if value != at:
                    legs.append((1 if value > at else -1, float(value)))
                    at = float(value)
        strength = np.bincount(np.repeat(np.arange(graph.n_nodes), np.diff(graph.indptr)), weights=coupling,
                               minlength=graph.n_nodes)
        return {"coupling": coupling, "strength": strength, "legs": legs,
                "disorder": float(params[rule.disorder])}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, FieldSweepRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "external field", "magnetization", "avalanche size")

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return max(1, int(state.compiled.graph.n_nodes) // n_frames)

    # ---- the sweep ---------------------------------------------------------
    def _setup(self, compiled: Compiled, seed: int) -> dict[str, Any]:
        """All nodes at -1, fresh random fields, the external field at the value
        where the first leg starts to matter (the first flip, or the first
        turning point if that comes earlier)."""
        g, c = compiled.graph, compiled.data
        n = g.n_nodes
        rng = generator(seed)
        random_field = c["disorder"] * rng.standard_normal(n)
        local = random_field - c["strength"]
        _, first_target = c["legs"][0]
        start = min(float(-local.max()), first_target)
        return {"spins": np.full(n, -1, np.int8), "g": local, "random_field": random_field,
                "key": np.empty(n + g.indices.size, np.float64), "ids": np.empty(n + g.indices.size, np.int64),
                "heap_size": np.zeros(1, np.int64), "field": np.array([start]), "queue": np.empty(n, np.int64),
                "leg": 0, "loaded": False, "up": 0, "tally": _new_tally(), "last_size": 0}

    def _avalanches(self, compiled: Compiled, d: dict[str, Any], limit: int, out: tuple[Floats, Ints, Ints]
                    ) -> tuple[int, bool]:
        """Run up to ``limit`` avalanches of the current leg and update the tally.
        Returns (avalanches done, whether the leg ended)."""
        g, c = compiled.graph, compiled.data
        direction, target = c["legs"][d["leg"]]
        if not d["loaded"]:
            d["heap_size"][0] = load_heap(d["spins"], d["g"], direction, d["key"], d["ids"])
            d["loaded"] = True
        count, over = sweep(d["spins"], d["g"], g.indptr, g.indices, c["coupling"], d["key"], d["ids"],
                            d["heap_size"], d["field"], direction, target, limit, *out, d["queue"])
        tally = d["tally"]
        if count:
            sizes = out[1][:count]
            flipped = int(sizes.sum())
            d["up"] += direction * flipped
            tally["avalanches"] += count
            tally["flipped"] += flipped
            tally["steps"] += count
            tally["longest"] = max(tally["longest"], int(out[2][:count].max()))
            top = int(np.argmax(sizes))
            if int(sizes[top]) > tally["largest"]:
                tally["largest"] = int(sizes[top])
                tally["field_at_largest"] = float(out[0][top])
        n = g.n_nodes
        if not over and math.isinf(target) and d["up"] == (n if direction > 0 else 0):
            over = True  # every node has flipped: nothing is left on this leg
        if over:
            if math.isfinite(target):
                d["field"][0] = target
                tally["steps"] += 1  # arriving at a turning point is a step of its own
            d["leg"] += 1
            d["loaded"] = False
        return int(count), bool(over)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        state.data.update(self._setup(state.compiled, state.seed))
        state.data.update(out=(np.empty(1), np.empty(1, np.int64), np.empty(1, np.int64)),
                          ev_field=[], ev_size=[], ev_duration=[], ev_direction=[])
        state.codes = np.zeros(state.compiled.graph.n_nodes, np.int8)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        n = state.compiled.graph.n_nodes
        return [float(n - d["up"]), float(d["up"]), float(d["field"][0]), (2 * d["up"] - n) / n,
                float(d["last_size"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled, state.data
        legs = c.data["legs"]
        direction = legs[d["leg"]][0]
        count, _ = self._avalanches(c, d, 1, d["out"])
        d["last_size"] = int(d["out"][1][0]) if count else 0
        if count:
            d["ev_field"].append(float(d["out"][0][0]))
            d["ev_size"].append(d["last_size"])
            d["ev_duration"].append(int(d["out"][2][0]))
            d["ev_direction"].append(direction)
        state.time = float(state.step + 1)
        assert state.codes is not None
        state.codes[d["queue"][:d["last_size"]]] = 1 if direction > 0 else 0  # the nodes that just flipped
        return "absorbed" if d["leg"] >= len(legs) else None

    def _scalars(self, compiled: Compiled, d: dict[str, Any]) -> dict[str, Any]:
        n = compiled.graph.n_nodes
        t = d["tally"]
        b = compiled.rule.states[1].replace(" ", "_")
        return {"n_nodes": n, "avalanches": int(t["avalanches"]), "spins_flipped": int(t["flipped"]),
                "largest_avalanche": int(t["largest"]), "largest_avalanche_fraction": t["largest"] / n,
                "field_at_largest_avalanche": float(t["field_at_largest"]),
                "mean_avalanche_size": t["flipped"] / t["avalanches"] if t["avalanches"] else math.nan,
                "longest_avalanche": int(t["longest"]), f"final_{b}": int(d["up"]),
                "magnetization": (2 * d["up"] - n) / n, "external_field": float(d["field"][0])}

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        return self._scalars(state.compiled, state.data)

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "random_field": state.data["random_field"].copy()}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"field": np.asarray(d["ev_field"], np.float64), "size": np.asarray(d["ev_size"], np.int64),
                "duration": np.asarray(d["ev_duration"], np.int64),
                "direction": np.asarray(d["ev_direction"], np.int64)}

    def _one(self, compiled: Compiled, init: InitSpec, seed: int, stop: StopSpec) -> tuple[dict[str, Any], int]:
        """A whole run in a few kernel calls (same result as stepping; used by ensembles)."""
        limit = self.default_max_steps if stop.max_steps is None else int(stop.max_steps)
        if stop.max_time is not None:
            return super()._one(compiled, init, seed, stop)
        d = self._setup(compiled, seed)
        out = (np.empty(self.chunk), np.empty(self.chunk, np.int64), np.empty(self.chunk, np.int64))
        legs = compiled.data["legs"]
        while d["leg"] < len(legs):
            self._avalanches(compiled, d, self.chunk, out)
            if d["tally"]["steps"] > limit:
                return super()._one(compiled, init, seed, stop)  # the limit ends the run early: step and check
        return self._scalars(compiled, d), 0


# -------------------------------------------------------- threshold units
@njit(cache=True, nogil=True)
def _input_of(i: int, v: NDArray[np.int8], indptr: Ints, indices: NDArray[np.int32], strength: Floats) -> float:
    """sum_j T_ij V_j, added up afresh over the units j that are on (in the
    order of the adjacency list), so that no rounding is carried from one
    examination to the next and a unit with no active input gets exactly 0."""
    x = 0.0
    for e in range(indptr[i], indptr[i + 1]):
        if v[indices[e]] == 1:
            x += strength[e]
    return x


@njit(cache=True, nogil=True)
def examine(v: NDArray[np.int8], indptr: Ints, indices: NDArray[np.int32], strength: Floats,
            threshold: float, who: Ints) -> tuple[int, int]:
    """Examine the units listed in ``who`` in order.

    A unit whose input is above the threshold is set to 1, below to 0, equal is
    left alone.  ``indptr``/``indices`` list, for every unit i, the units j
    with a connection to i, and ``strength[e]`` is T_ij for that entry.
    Returns (position in ``who`` of the last examination that changed a unit,
    or -1; number of changes).
    """
    changes = 0
    last = -1
    for k in range(who.size):
        i = who[k]
        x = _input_of(i, v, indptr, indices, strength)
        if x > threshold and v[i] == 0:
            v[i] = 1
        elif x < threshold and v[i] == 1:
            v[i] = 0
        else:
            continue
        changes += 1
        last = k
    return last, changes


@njit(cache=True, nogil=True)
def is_stable(v: NDArray[np.int8], indptr: Ints, indices: NDArray[np.int32], strength: Floats,
              threshold: float) -> bool:
    """Whether no unit would change if examined."""
    for i in range(v.size):
        x = _input_of(i, v, indptr, indices, strength)
        if (x > threshold and v[i] == 0) or (x < threshold and v[i] == 1):
            return False
    return True


def stored_states(n_units: int, memories: int, memory_seed: int) -> NDArray[np.int8]:
    """The ``memories`` stored states of a network of ``n_units`` units: random
    0/1 words, one per row, from NumPy's PCG64 seeded with ``SeedSequence([memory_seed])``."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(memory_seed)])))
    return rng.integers(0, 2, size=(int(memories), int(n_units)), dtype=np.int8)


def _whole(spec: ModelSpec, params: dict[str, Any], name: str) -> int:
    value = float(params[name])
    if value != int(value) or value < 0:
        raise ValueError(f"{spec.id}: {name} must be a whole number, 0 or more")
    return int(value)


class ThresholdUnitEngine(SteppedEngine):
    """Engine E1 for threshold units (see the module docstring)."""

    code = "E1"
    default_max_steps = 100_000
    time_label = "Time"
    substrate_kinds = ("static",)
    allow_directed = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ThresholdUnitRule)
        memories = _whole(spec, params, rule.memories)
        _whole(spec, params, rule.memory_seed)
        _whole(spec, params, rule.start_errors)
        if float(params[rule.rate]) <= 0:
            raise ValueError(f"{spec.id}: the attempt rate must be positive")
        if params[rule.start] == "memory" and memories == 0:
            raise ValueError(f"{spec.id}: a start at a stored state needs at least one stored state "
                             f"(set {rule.memories}, or start at random)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ThresholdUnitRule)
        n = graph.n_nodes
        memories = _whole(spec, params, rule.memories)
        errors = _whole(spec, params, rule.start_errors)
        if errors > n:
            raise ValueError(f"{spec.id}: {rule.start_errors} cannot exceed the number of nodes")
        # the strengths are kept on the in-adjacency: for every unit i, the units j acting on it
        indptr, indices = graph.in_indptr, graph.in_indices
        target = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
        if memories:
            if graph.weights is not None:
                raise ValueError(f"{spec.id}: with stored states the connection strengths come from the "
                                 f"stored states, so the network must not have link weights (set "
                                 f"{rule.memories} to 0 to use the weights)")
            stored = stored_states(n, memories, _whole(spec, params, rule.memory_seed))
            signs = 2 * stored.astype(np.int64) - 1
            strength = np.zeros(indices.size, np.float64)
            for row in signs:
                strength += row[target] * row[indices]
        else:
            stored = np.empty((0, n), np.int8)
            strength = (np.ones(indices.size) if graph.in_weights is None
                        else np.asarray(graph.in_weights, np.float64).copy())
        return {"strength": strength, "target": target, "indptr": indptr, "indices": indices,
                "stored": stored, "threshold": float(params[rule.threshold]),
                "rate": float(params[rule.rate]), "start": params[rule.start], "start_errors": errors}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, ThresholdUnitRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "energy", "errors")

    def _input(self, compiled: Compiled, v: NDArray[np.int8]) -> Floats:
        """The input sum_j T_ij V_j of every unit i."""
        c = compiled.data
        return np.bincount(c["target"], weights=c["strength"] * v[c["indices"]],
                           minlength=compiled.graph.n_nodes).astype(np.float64)

    def _stable(self, compiled: Compiled, v: NDArray[np.int8]) -> bool:
        c = compiled.data
        return bool(is_stable(v, c["indptr"], c["indices"], c["strength"], c["threshold"]))

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        rng = generator(state.seed)
        stored = c["stored"]
        if c["start"] == "memory":
            reference = int(rng.integers(stored.shape[0]))
            v = stored[reference].copy()
            flip = rng.choice(n, size=c["start_errors"], replace=False)
            v[flip] = 1 - v[flip]
        else:
            v = rng.integers(0, 2, size=n, dtype=np.int8)
            # the stored state nearest to the start (the first of them, if several are equally near)
            reference = int(np.argmin((stored != v).sum(axis=1))) if stored.shape[0] else -1
        target = stored[reference] if reference >= 0 else v.copy()
        state.codes = v
        state.data.update(rng=rng, reference=reference, target=target,
                          initial=v.copy(), initial_distance=int(np.count_nonzero(v != target)),
                          attempts=0, changes=0, stable_at=0.0 if self._stable(state.compiled, v) else None)

    def _energy(self, state: SteppedState) -> float:
        """E = -1/2 sum_{i != j} T_ij V_i V_j, computed afresh from the state."""
        assert state.codes is not None
        return float(-0.5 * np.dot(state.codes, self._input(state.compiled, state.codes)))

    def _errors(self, state: SteppedState) -> int:
        assert state.codes is not None
        return int(np.count_nonzero(state.codes != state.data["target"]))

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        firing = int(state.codes.sum())
        return [float(state.codes.size - firing), float(firing), self._energy(state), float(self._errors(state))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if d["stable_at"] is not None:
            return "absorbed"
        assert state.codes is not None
        rng = d["rng"]
        n = state.codes.size
        # one interval of length 1/rate: the examinations of all units together form a Poisson
        # stream of rate n * rate, so their number is Poisson(n) and their moments are uniform
        k = int(rng.poisson(n))
        who = rng.integers(0, n, size=k)
        moments = np.sort(rng.random(k))
        last, changes = examine(state.codes, c["indptr"], c["indices"], c["strength"], c["threshold"], who)
        d["changes"] += int(changes)
        if last >= 0 and self._stable(state.compiled, state.codes):
            # nothing changed after examination number ``last``: the state became stable there
            d["attempts"] += int(last) + 1
            state.time += float(moments[last]) / c["rate"]
            d["stable_at"] = state.time
            return "absorbed"
        d["attempts"] += k
        state.time += 1.0 / c["rate"]
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        v = state.codes
        n = v.size
        stored = c["stored"]
        out: dict[str, Any] = {
            "n_nodes": n, f"final_{state.compiled.rule.states[1].replace(' ', '_')}": int(v.sum()),
            "stable": int(d["stable_at"] is not None),
            "time_to_stable": float(d["stable_at"]) if d["stable_at"] is not None else math.nan,
            "attempts": int(d["attempts"]), "changes": int(d["changes"]), "energy": self._energy(state),
            "changed_from_start": int(np.count_nonzero(v != d["initial"])),
        }
        if stored.shape[0]:
            distance = (stored != v).sum(axis=1)
            nearest = int(np.argmin(distance))
            errors = self._errors(state)
            out.update(reference_memory=int(d["reference"]), initial_distance=int(d["initial_distance"]),
                       errors=errors, recalled=int(errors == 0), nearest_memory=nearest,
                       nearest_distance=int(distance[nearest]),
                       nearest_distance_or_inverse=int(min(distance.min(), (n - distance).min())))
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "initial_state": state.data["initial"].copy(),
                "input": self._input(state.compiled, state.codes)}
