"""Engine E12, the evolution of technology by combination (W. B. Arthur and
W. Polak, 'The evolution of technology within a simple computer model',
Santa Fe Institute working paper 2004-12-042; published in Complexity 11(5)
(2006) 23-31).

Executes :class:`~unde.spec.TechnologyEvolutionRule`.  Technologies are logic
circuits built from one primitive, the NAND gate.  A list of needs (Table 1:
not, imply, n-way xor/or/and, m-bitwise xor/or/and, full adder, k-bit adder,
equality and comparison) says which truth tables are wanted.  Each step
(Experimental Conditions):

1. Between 2 and 12 components are drawn (the number uniformly; the source
   says only "up to a maximum of 12").  Each is the primitive or a technology
   that exactly meets a need with probability 0.5, the constant 0 or 1 with
   probability 0.015, and another active technology with probability 0.485,
   uniformly within each set.
2. The components are combined one at a time: every input of the circuit
   built so far stays an input; each input of the next component becomes a new
   input with probability 0.2 and is otherwise wired to a random output of the
   circuit so far.  All outputs stay outputs.
3. After each combination the circuit is tested against the needs with as
   many inputs as it has.  For each output g of a need the circuit's best wire
   is the one whose truth table differs from g's in the fewest rows; the
   circuit's distance vector lists those numbers.  It is useful for the need
   unless a technology already kept for the need is at least as close on
   every output and, where it is equally close on all of them, costs no more.
   A useful circuit is encapsulated: a new technology whose outputs are its
   best wires for the need.  Kept technologies it beats are replaced; where the
   new one computes exactly the same functions, it also takes their place in
   every technology that uses them.  The step ends at the first useful circuit.

The source compares approximations by a partial order (closer on every
output); kept technologies here form the set that no other is at least as
close to on all outputs, with cost breaking full ties (REGISTRY_ISSUES 41.B.6).
The cost of a circuit is the sum of its components' costs: 1 for the primitive
and the constants, and for an encapsulated technology the number of its
components.  A circuit is compared only with needs that have exactly as many
inputs as it has, and its input wires are not candidate outputs.

A technology is active while it is kept for a need or used by an active
technology; one that loses both drops out, and so may its components in turn
(an avalanche of collapse).  The standing reserve counts every technology ever
encapsulated.  The truth tables of technologies are stored whole, so a circuit
built from technologies is evaluated by table lookup; the source uses binary
decision diagrams for the same purpose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, TechnologyEvolutionRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("components", "primitive", "constant", "fresh")
#: the largest number of inputs a circuit may have (the 8-bit adder's 16)
MAX_INPUTS = 16
NAND, ZERO, ONE = -1, -2, -3


@dataclass
class Need:
    name: str
    n_in: int
    outputs: list[NDArray[np.bool_]]

    @property
    def packed(self) -> NDArray[np.uint8]:
        return np.packbits(np.asarray(self.outputs), axis=1)


def _bits(n: int) -> NDArray[np.int64]:
    return np.arange(1 << n, dtype=np.int64)


@cache
def _in(n: int, k: int) -> NDArray[np.bool_]:
    """Truth table of input k of a circuit with n inputs (read-only, shared)."""
    out = ((_bits(n) >> k) & 1).astype(bool)
    out.flags.writeable = False
    return out


def _pairs(m: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The two numbers of m bits each held by 2m interleaved inputs (x0, y0, x1, y1, ...)."""
    r = _bits(2 * m)
    x = np.zeros_like(r)
    y = np.zeros_like(r)
    for i in range(m):
        x |= ((r >> (2 * i)) & 1) << i
        y |= ((r >> (2 * i + 1)) & 1) << i
    return x, y


def make_need(name: str) -> Need:
    """The need ``name`` of Table 1: 'not', 'imply', 'full-adder', '<n>-way-<op>',
    '<m>-bitwise-<op>' (op xor, or, and), '<k>-bit-adder', '<k>-bit-equal' or
    '<k>-bit-less'.  Input j of row r is bit j of r; multi-bit inputs are
    interleaved, low-order bit first."""
    ops = {"xor": np.logical_xor, "or": np.logical_or, "and": np.logical_and}
    if name == "not":
        return Need(name, 1, [~_in(1, 0)])
    if name == "imply":
        return Need(name, 2, [~_in(2, 0) | _in(2, 1)])
    if name == "full-adder":
        s = _in(3, 0).astype(int) + _in(3, 1) + _in(3, 2)
        return Need(name, 3, [(s & 1).astype(bool), (s >> 1).astype(bool)])
    head, _, tail = name.partition("-")
    n = int(head)
    if tail.startswith("way-"):
        op = ops[tail[4:]]
        out = _in(n, 0)
        for k in range(1, n):
            out = op(out, _in(n, k))
        return Need(name, n, [out])
    if tail.startswith("bitwise-"):
        op = ops[tail[8:]]
        return Need(name, 2 * n, [op(_in(2 * n, 2 * i), _in(2 * n, 2 * i + 1)) for i in range(n)])
    x, y = _pairs(n)
    if tail == "bit-adder":
        s = x + y
        return Need(name, 2 * n, [((s >> i) & 1).astype(bool) for i in range(n + 1)])
    if tail == "bit-equal":
        return Need(name, 2 * n, [x == y])
    if tail == "bit-less":
        return Need(name, 2 * n, [x < y])
    raise ValueError(f"unknown need {name!r}")


def need_names(goals: str, max_inputs: int = MAX_INPUTS) -> list[str]:
    """The needs of a goal set: 'all' (Table 1), 'adders' (the source's
    streamlined set: not, imply, 2-way-or, 2-way-xor, full-adder, k-bit-adder) or
    'adders_no_full' (the same without the full adder); needs with more than
    ``max_inputs`` inputs are left out."""
    adders = [f"{k}-bit-adder" for k in range(1, 9)]
    if goals == "all":
        names = (["not", "imply"]
                 + [f"{n}-way-{op}" for op in ("xor", "or", "and") for n in range(2, 16)]
                 + [f"{m}-bitwise-{op}" for op in ("xor", "or", "and") for m in range(2, 8)]
                 + ["full-adder"]
                 + [f"{k}-bit-{op}" for op in ("adder", "equal", "less") for k in range(1, 9)])
    elif goals == "adders":
        names = ["not", "imply", "2-way-or", "2-way-xor", "full-adder", *adders]
    elif goals == "adders_no_full":
        names = ["not", "imply", "2-way-or", "2-way-xor", *adders]
    else:
        raise ValueError(f"unknown goal set {goals!r}")
    return [s for s in names if make_need(s).n_in <= max_inputs]


@dataclass
class Tech:
    id: int
    n_in: int
    tables: list[NDArray[np.bool_]]
    parts: list[int]          # component ids (NAND, ZERO, ONE or technology ids)
    cost: int                 # cost as a component: the number of its components
    circuit_cost: int         # cost of the circuit it encapsulates
    need: int
    dist: tuple[int, ...]
    born: int
    users: set[int] = field(default_factory=set)
    kept: bool = True
    active: bool = True

    @property
    def exact(self) -> bool:
        return not any(self.dist)


@dataclass
class Circuit:
    """A circuit being built: its components, and the truth tables of their outputs
    over all rows of the circuit's inputs so far."""

    n_in: int = 0
    comps: list[int] = field(default_factory=list)
    #: truth tables of every component output, in order
    tables: list[NDArray[np.bool_]] = field(default_factory=list)


def _arity(comp: int, techs: dict[int, Tech]) -> tuple[int, int]:
    if comp == NAND:
        return 2, 1
    if comp in (ZERO, ONE):
        return 0, 1
    t = techs[comp]
    return t.n_in, len(t.tables)


def combine(circ: Circuit, comp: int, techs: dict[int, Tech], rng: np.random.Generator,
            fresh: float) -> None:
    """Add ``comp`` to ``circ``: each of its inputs becomes a new circuit input with
    probability ``fresh`` (always, for the first component) and is otherwise wired
    to a random existing wire, an input of the circuit or an output of a component.
    New inputs are the high-order bits of the row number, so the tables already
    computed are repeated to cover the new rows."""
    k, _ = _arity(comp, techs)
    n0 = circ.n_in
    n_wires = n0 + len(circ.tables)
    feed: list[int] = []      # >= 0: circuit input; < 0: component output -1 - index
    for _ in range(k):
        if not n_wires or rng.random() < fresh:
            feed.append(circ.n_in)
            circ.n_in += 1
        else:
            w = int(rng.integers(n_wires))
            feed.append(w if w < n0 else n0 - 1 - w)
    n = circ.n_in
    if n > n0 and circ.tables:
        circ.tables = list(np.tile(np.asarray(circ.tables), (1, 1 << (n - n0))))
    if n > MAX_INPUTS:
        return
    args = [_in(n, f) if f >= 0 else circ.tables[-1 - f] for f in feed]
    rows = 1 << n
    if comp == NAND:
        out = [~(args[0] & args[1])]
    elif comp == ZERO:
        out = [np.zeros(rows, bool)]
    elif comp == ONE:
        out = [np.ones(rows, bool)]
    else:
        idx = np.zeros(rows, np.int64)
        for j, a in enumerate(args):
            idx |= a.astype(np.int64) << j
        out = [tab[idx] for tab in techs[comp].tables]
    circ.comps.append(comp)
    circ.tables.extend(out)


def distances(wires: NDArray[np.uint8], need: NDArray[np.uint8]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """For each output of a need (packed rows), the fewest differing rows over the
    circuit's wires (packed) and the wire that attains it."""
    d = np.bitwise_count(need[:, None, :] ^ wires[None, :, :]).sum(axis=2, dtype=np.int64)
    best = d.argmin(axis=1)
    return d[np.arange(d.shape[0]), best], best


class TechnologyEvolutionEngine(SteppedEngine):
    """Engine E12 for Arthur and Polak's technology evolution (see the module
    docstring)."""

    code = "E12"
    default_max_steps = 250_000
    time_label = "Steps"
    substrate_kinds = ("none",)
    needs_max_time = True

    def _values(self, params: dict[str, Any], rule: TechnologyEvolutionRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TechnologyEvolutionRule)
        v = self._values(params, rule)
        if v["components"] != int(v["components"]) or not 2 <= v["components"] <= 30:
            raise ValueError(f"{spec.id}: the most components combined in a step must be a "
                             "whole number from 2 to 30")
        for name in ("primitive", "constant", "fresh"):
            if not 0.0 <= v[name] <= 1.0:
                raise ValueError(f"{spec.id}: {name} is a probability")
        if v["primitive"] + v["constant"] > 1.0:
            raise ValueError(f"{spec.id}: the primitive and constant probabilities add to "
                             "at most 1")
        if not 1 <= rule.max_inputs <= MAX_INPUTS:
            raise ValueError(f"{spec.id}: max_inputs lies from 1 to {MAX_INPUTS}")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        needs = [make_need(s) for s in need_names(rule.goals, rule.max_inputs)]
        return {**self._values(params, rule), "needs": needs,
                "packed": [n.packed for n in needs],
                "by_inputs": {k: [i for i, n in enumerate(needs) if n.n_in == k]
                              for k in {n.n_in for n in needs}},
                "max_in": max(n.n_in for n in needs)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("standing reserve", "active repertoire", "cumulative replacements",
                "satisfied needs")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        state.data.update(rng=generator(state.seed), techs={}, next_id=0,
                          kept=[[] for _ in c["needs"]], satisfied={}, replacements=0,
                          avalanches=[], active=[], exact=[])

    @staticmethod
    def _refresh(d: dict[str, Any]) -> None:
        techs = d["techs"].values()
        d["active"] = [t.id for t in techs if t.active]
        d["exact"] = [t.id for t in techs if t.active and t.kept and t.exact]

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["next_id"]), float(sum(t.active for t in d["techs"].values())),
                float(d["replacements"]), float(len(d["satisfied"]))]

    # ---- one step ----------------------------------------------------------
    def _draw(self, d: dict[str, Any], c: dict[str, Any]) -> int:
        """One component: the primitive pool, a constant or an active technology."""
        rng = d["rng"]
        u = rng.random()
        if c["primitive"] <= u < c["primitive"] + c["constant"]:
            return ZERO if rng.random() < 0.5 else ONE
        active: list[int] = d["active"]
        if u >= c["primitive"] + c["constant"] and active:
            return active[int(rng.integers(len(active)))]
        pool: list[int] = d["exact"]
        k = int(rng.integers(len(pool) + 1))
        return NAND if k == len(pool) else pool[k]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        rng, techs = d["rng"], d["techs"]
        m = int(rng.integers(2, int(c["components"]) + 1))
        circ = Circuit()
        for j in range(m):
            combine(circ, self._draw(d, c), techs, rng, 1.0 if j == 0 else c["fresh"])
            if circ.n_in > c["max_in"]:
                break
            if j == 0 or circ.n_in not in c["by_inputs"]:
                continue
            if self._test(state, circ):
                break
        state.time = float(state.step + 1)
        return None

    def _cost(self, comp: int, techs: dict[int, Tech]) -> int:
        return 1 if comp < 0 else techs[comp].cost

    def _test(self, state: SteppedState, circ: Circuit) -> bool:
        c, d = state.compiled.data, state.data
        techs = d["techs"]
        wires = circ.tables
        packed = np.packbits(np.asarray(wires), axis=1)
        cost = sum(self._cost(x, techs) for x in circ.comps)
        useful = False
        for g in c["by_inputs"][circ.n_in]:
            dist, best = distances(packed, c["packed"][g])
            dv = tuple(int(x) for x in dist)
            beaten, dominated = [], False
            for tid in d["kept"][g]:
                t = techs[tid]
                if all(a <= b for a, b in zip(t.dist, dv, strict=True)) and (t.dist != dv or t.circuit_cost <= cost):
                    dominated = True
                    break
                if all(a <= b for a, b in zip(dv, t.dist, strict=True)):
                    beaten.append(tid)
            if dominated or (d["kept"][g] and not beaten):
                continue
            useful = True
            new = self._encapsulate(state, circ, wires, best, g, dv, cost)
            ancestry = self._ancestry(new, techs)
            for tid in beaten:
                if tid not in ancestry:
                    self._replace(state, techs[tid], new)
        if useful:
            self._refresh(d)
        return useful

    def _ancestry(self, t: Tech, techs: dict[int, Tech]) -> set[int]:
        seen: set[int] = set()
        stack = [p for p in t.parts if p >= 0]
        while stack:
            p = stack.pop()
            if p in seen:
                continue
            seen.add(p)
            stack.extend(q for q in techs[p].parts if q >= 0)
        return seen

    def _encapsulate(self, state: SteppedState, circ: Circuit, wires: list[NDArray[np.bool_]],
                     best: NDArray[np.int64], g: int, dv: tuple[int, ...], cost: int) -> Tech:
        d = state.data
        techs = d["techs"]
        t = Tech(id=d["next_id"], n_in=circ.n_in, tables=[wires[int(b)].copy() for b in best],
                 parts=list(circ.comps), cost=len(circ.comps), circuit_cost=cost, need=g,
                 dist=dv, born=state.step + 1)
        d["next_id"] += 1
        techs[t.id] = t
        for p in set(t.parts):
            if p >= 0:
                techs[p].users.add(t.id)
        d["kept"][g].append(t.id)
        if t.exact and g not in d["satisfied"]:
            d["satisfied"][g] = state.step + 1
        return t

    def _replace(self, state: SteppedState, old: Tech, new: Tech) -> None:
        d = state.data
        techs = d["techs"]
        d["kept"][old.need].remove(old.id)
        old.kept = False
        d["replacements"] += 1
        same = all(np.array_equal(a, b) for a, b in zip(old.tables, new.tables, strict=True))
        if same:
            for uid in list(old.users):
                u = techs[uid]
                u.parts = [new.id if p == old.id else p for p in u.parts]
                new.users.add(uid)
            old.users.clear()
        size = self._collapse(techs, old)
        if size:
            d["avalanches"].append(size)

    def _collapse(self, techs: dict[int, Tech], t: Tech) -> int:
        """Remove ``t`` and, in turn, components left with no use; the number removed."""
        if t.kept or t.users or not t.active:
            return 0
        t.active = False
        n = 1
        for p in set(t.parts):
            if p >= 0:
                q = techs[p]
                q.users.discard(t.id)
                n += self._collapse(techs, q)
        return n

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        techs = d["techs"]
        active = [t for t in techs.values() if t.active]
        names = [n.name for n in c["needs"]]
        uses = [len(t.users) for t in active]
        return {
            "standing_reserve": d["next_id"],
            "active_repertoire": len(active),
            "replacements": d["replacements"],
            "satisfied": len(d["satisfied"]),
            "needs": len(names),
            "satisfied_at": {names[g]: s for g, s in sorted(d["satisfied"].items(),
                                                            key=lambda x: x[1])},
            "avalanches": list(d["avalanches"]),
            "largest_avalanche": max(d["avalanches"], default=0),
            "most_uses": max(uses, default=0),
            "uses": uses,
        }
