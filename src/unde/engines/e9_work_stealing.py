"""Engine E9, randomized work stealing (R. D. Blumofe and C. E. Leiserson,
'Scheduling multithreaded computations by work stealing', J. ACM 46 (1999)
720-748).

Executes :class:`~unde.spec.WorkStealingRule`.  A multithreaded computation
is a tree of threads.  Each thread is a list of unit-time instructions:
ordinary work, a spawn (which creates a child thread) or a join (which can
run only when every child of the thread has died).  Every join edge goes
from a child to its parent, so the computation is fully strict.

The scheduler is the Work-Stealing Algorithm of Section 4.  Each of the P
processors keeps a ready deque (bottom and top).  A processor works on one
thread at a time and, when the thread

1. spawns a child, puts the thread on the bottom of its deque and works on
   the child;
2. stalls (reaches a join whose children are not all done) or
3. dies, takes the bottom thread of its own deque, or, if the deque is
   empty, steals: it picks a victim uniformly at random and takes the top
   thread of the victim's deque, trying again at the next step if that deque
   is empty;
4. enables its stalled parent (by dying as the last child), puts the parent
   on the bottom of its own deque.

The root starts in one processor's deque.  Each step every processor either
executes one instruction or makes one steal attempt.  When several thieves
choose the same victim in a step, one of them, picked at random, is served;
the others fail, in place of the queueing of the source's atomic-access
model (the recycling game of Section 5).  Taking work from one's own deque
costs no step.

Theorems checked: the space is at most S_1 P (Theorem 5, S_1 the stack depth
with unit activation frames), the expected time is T_1/P + O(T_inf)
(Theorem 13), and the expected number of steal attempts O(P T_inf) (the
proof of Theorem 14); Lemma 4 (the deque holds a chain of parents) is
checked at every step when ``audit`` is on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, WorkStealingRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("processors", "depth", "work", "leaf")
WORK, SPAWN, JOIN = 0, 1, 2


@dataclass(eq=False)
class Thread:
    """A thread: its instruction list and progress.  ``kids`` are the sizes (or depths) of
    the children it spawns, in order."""

    code: list[int]
    kids: list[int]
    parent: Thread | None
    pc: int = 0
    spawned: int = 0
    pending: int = 0
    stalled: bool = False
    children: list[Thread] = field(default_factory=list)


class Computation:
    """A fork-join computation: how to build each thread, its work and critical path."""

    def __init__(self, shape: str, depth: int, work: int, leaf: int) -> None:
        self.shape, self.depth, self.work, self.leaf = shape, depth, work, leaf

    def code(self, level: int) -> tuple[list[int], list[int]]:
        if self.shape == "balanced":
            if level == 0:
                return [WORK] * self.leaf, []
            kids = [level - 1, level - 1]
        else:                                    # fibonacci: fib(n) spawns fib(n-1), fib(n-2)
            if level < 2:
                return [WORK] * self.leaf, []
            kids = [level - 1, level - 2]
        return [WORK] * self.work + [SPAWN, SPAWN, JOIN] + [WORK] * self.work, kids

    def new(self, level: int, parent: Thread | None) -> Thread:
        code, kids = self.code(level)
        return Thread(code=code, kids=kids, parent=parent)

    def measures(self) -> tuple[int, int, int]:
        """(T_1 work, T_inf critical-path length, S_1 stack depth in threads)."""
        memo: dict[int, tuple[int, int, int]] = {}

        def go(level: int) -> tuple[int, int, int]:
            if level in memo:
                return memo[level]
            code, kids = self.code(level)
            sub = [go(k) for k in kids]
            t1 = len(code) + sum(s[0] for s in sub)
            t, done, it = 0, [], iter(sub)
            for ins in code:
                if ins == SPAWN:
                    done.append(t + 1 + next(it)[1])
                    t += 1
                elif ins == JOIN:
                    t = max([t, *done]) + 1
                else:
                    t += 1
            depth = 1 + max((s[2] for s in sub), default=0)
            memo[level] = (t1, t, depth)
            return memo[level]

        return go(self.depth)


class WorkStealingSimulation:
    """One execution of the Work-Stealing Algorithm."""

    def __init__(self, comp: Computation, processors: int, rng: np.random.Generator,
                 audit: bool = False) -> None:
        self.comp, self.P, self.rng, self.audit = comp, processors, rng, audit
        self.deques: list[list[Thread]] = [[] for _ in range(processors)]
        self.current: list[Thread | None] = [None] * processors
        self.root = comp.new(comp.depth, None)
        self.deques[0].append(self.root)
        self.time = 0
        self.executed = 0
        self.steal_attempts = 0
        self.steals = 0
        self.live = 1
        self.max_live = 1
        self.done = False

    def _take_own(self, p: int) -> None:
        if self.current[p] is None and self.deques[p]:
            self.current[p] = self.deques[p].pop()

    def _execute(self, p: int) -> None:
        g = self.current[p]
        assert g is not None
        ins = g.code[g.pc]
        if ins == JOIN and g.pending > 0:     # stalls: rule 2, then look again
            g.stalled = True
            self.current[p] = None
            self._take_own(p)
            if self.current[p] is not None:
                self._execute(p)
            return
        self.executed += 1
        g.pc += 1
        if ins == SPAWN:                       # rule 1
            child = self.comp.new(g.kids[g.spawned], g)
            g.spawned += 1
            g.pending += 1
            self.live += 1
            self.max_live = max(self.max_live, self.live)
            self.deques[p].append(g)
            self.current[p] = child
            return
        if g.pc == len(g.code):                # dies: rule 3 (after rule 4)
            self.live -= 1
            self.current[p] = None
            parent = g.parent
            if parent is None:
                self.done = True
                return
            parent.pending -= 1
            if parent.pending == 0 and parent.stalled:    # rule 4: enables its parent
                parent.stalled = False
                self.deques[p].append(parent)

    def check_lemma_4(self) -> None:
        for p in range(self.P):
            g = self.current[p]
            if g is None:
                continue
            chain = g
            for h in reversed(self.deques[p]):           # bottom to top
                if h is not chain.parent:
                    raise AssertionError("Lemma 4 violated: deque is not a chain of parents")
                chain = h

    def step(self) -> None:
        self.time += 1
        thieves: dict[int, list[int]] = {}
        for p in range(self.P):
            self._take_own(p)
            if self.current[p] is not None:
                self._execute(p)
            else:
                self.steal_attempts += 1
                victim = int(self.rng.integers(self.P - 1)) if self.P > 1 else 0
                victim += victim >= p
                thieves.setdefault(victim, []).append(p)
        for victim, who in thieves.items():
            if victim < self.P and self.deques[victim]:
                p = who[int(self.rng.integers(len(who)))]
                self.current[p] = self.deques[victim].pop(0)       # the top thread
                self.steals += 1
        if self.audit:
            self.check_lemma_4()


class WorkStealingEngine(SteppedEngine):
    """Engine E9 for randomized work stealing (see the module docstring)."""

    code = "E9"
    default_max_steps = 10_000_000
    time_label = "Steps"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: WorkStealingRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, WorkStealingRule)
        v = self._values(params, rule)
        for name in NAMES:
            if v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number")
        if v["processors"] < 1:
            raise ValueError(f"{spec.id}: at least one processor")
        if v["leaf"] < 1 or v["work"] < 0 or v["depth"] < 0:
            raise ValueError(f"{spec.id}: leaves need work; depth and work are non-negative")
        size = 2 ** v["depth"] if rule.shape == "balanced" else 1.62 ** v["depth"]
        if size > 2e5:
            raise ValueError(f"{spec.id}: the computation would have more than 200,000 threads")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        comp = Computation(rule.shape, int(v["depth"]), int(v["work"]), int(v["leaf"]))
        t1, tinf, s1 = comp.measures()
        return {**v, "comp": comp, "T1": t1, "Tinf": tinf, "S1": s1}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("instructions executed", "steal attempts", "live threads")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        state.data["sim"] = WorkStealingSimulation(c["comp"], int(c["processors"]),
                                                   generator(state.seed))

    def _row(self, state: SteppedState) -> list[float]:
        s: WorkStealingSimulation = state.data["sim"]
        return [float(s.executed), float(s.steal_attempts), float(s.live)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        s: WorkStealingSimulation = state.data["sim"]
        s.step()
        state.time = float(s.time)
        return "absorbed" if s.done else None

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return max(1, int(state.compiled.data["T1"] / max(state.compiled.data["processors"], 1)
                          / max(n_frames, 1)))

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c = state.compiled.data
        s: WorkStealingSimulation = state.data["sim"]
        P = int(c["processors"])
        return {"processors": P, "work_T1": c["T1"], "critical_path_Tinf": c["Tinf"],
                "stack_depth_S1": c["S1"], "time": s.time, "finished": s.done,
                "instructions": s.executed, "steal_attempts": s.steal_attempts,
                "steals": s.steals, "max_space": s.max_live,
                "speedup": c["T1"] / max(s.time, 1),
                "excess_over_T1_per_P_in_Tinf": (s.time - c["T1"] / P) / c["Tinf"]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
