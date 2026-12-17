"""Engine E1, Dijkstra's self-stabilizing token ring (Comm. ACM 17, 643
(1974)).

Executes :class:`~unde.spec.TokenRingRule`.  There is no given network:
machines 0 (bottom) to N (top) sit on a ring; L, S and R are the states of
a machine's left neighbour, itself and its right neighbour.  Privileges and
moves, written "if privilege then move":

* K-state machines (0 <= S < K): bottom "if L = S then S := (S+1) mod K";
  others "if L != S then S := L".
* three-state machines: bottom "if (S+1) mod 3 = R then S := (S-1) mod 3";
  top "if L = R and (L+1) mod 3 != S then S := (L+1) mod 3"; others
  "if (S+1) mod 3 = L then S := L" and "if (S+1) mod 3 = R then S := R".
* four-state machines (booleans x and up; up is true at the bottom and
  false at the top, and bottom and top are not neighbours): bottom
  "if xS = xR and not upR then xS := not xS"; top "if xS != xL then
  xS := not xS"; others "if xS != xL then xS := not xS; upS := true" and
  "if xS = xR and upS and not upR then upS := false".

At every move a central daemon picks one of the present privileges, here
uniformly at random.  A state is legitimate when exactly one privilege is
present.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, TokenRingRule
from .base import Compiled
from .rng import randint, seed_state
from .stepped import SteppedEngine, SteppedState

KSTATE, THREE, FOUR = 0, 1, 2


@njit(cache=True)
def privileges(kind, s, up, k, who, which):  # type: ignore[no-untyped-def]
    """List the present privileges (machine, which of its privileges); returns how many."""
    n1 = s.shape[0]
    top = n1 - 1
    c = 0
    for i in range(n1):
        left = s[(i - 1) % n1]
        right = s[(i + 1) % n1]
        me = s[i]
        if kind == KSTATE:
            if (i == 0 and left == me) or (i > 0 and left != me):
                who[c] = i
                which[c] = 0
                c += 1
        elif kind == THREE:
            if i == 0:
                if (me + 1) % 3 == right:
                    who[c] = i
                    which[c] = 0
                    c += 1
            elif i == top:
                if left == right and (left + 1) % 3 != me:
                    who[c] = i
                    which[c] = 0
                    c += 1
            else:
                if (me + 1) % 3 == left:
                    who[c] = i
                    which[c] = 0
                    c += 1
                if (me + 1) % 3 == right:
                    who[c] = i
                    which[c] = 1
                    c += 1
        else:
            if i == 0:
                if me == s[1] and not up[1]:
                    who[c] = i
                    which[c] = 0
                    c += 1
            elif i == top:
                if me != s[top - 1]:
                    who[c] = i
                    which[c] = 0
                    c += 1
            else:
                if me != s[i - 1]:
                    who[c] = i
                    which[c] = 0
                    c += 1
                if me == s[i + 1] and up[i] and not up[i + 1]:
                    who[c] = i
                    which[c] = 1
                    c += 1
    return c


@njit(cache=True)
def move(kind, s, up, k, i, which):  # type: ignore[no-untyped-def]
    """Machine i makes the move of its privilege ``which``."""
    n1 = s.shape[0]
    left = s[(i - 1) % n1]
    right = s[(i + 1) % n1]
    if kind == KSTATE:
        s[i] = (s[i] + 1) % k if i == 0 else left
    elif kind == THREE:
        if i == 0:
            s[i] = (s[i] - 1) % 3
        elif i == n1 - 1:
            s[i] = (left + 1) % 3
        else:
            s[i] = left if which == 0 else right
    else:
        if i == 0 or i == n1 - 1:
            s[i] = 1 - s[i]
        elif which == 0:
            s[i] = 1 - s[i]
            up[i] = 1
        else:
            up[i] = 0


@njit(cache=True)
def daemon_moves(kind, s, up, k, moves, who, which, rng, counts, movers):  # type: ignore[no-untyped-def]
    """``moves`` moves of the random central daemon; records the privileges
    present before each move and the machine that moved."""
    for t in range(moves):
        c = privileges(kind, s, up, k, who, which)
        counts[t] = c
        if c == 0:
            movers[t] = -1
            return t
        j = randint(rng, c)
        movers[t] = who[j]
        move(kind, s, up, k, who[j], which[j])
    return moves


class TokenRingEngine(SteppedEngine):
    """Engine E1 for Dijkstra's self-stabilizing token ring (see the module docstring)."""

    code = "E1"
    default_max_steps = 2_000
    substrate_kinds = ("none",)
    time_label = "Move"
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TokenRingRule)
        n = float(params[rule.machines_param])
        if n != int(n) or n < 2:
            raise ValueError(f"{spec.id}: {rule.machines_param} must be a whole number, at least 2")
        k = float(params[rule.states_param])
        if k != int(k) or k < 2:
            raise ValueError(f"{spec.id}: {rule.states_param} must be a whole number, at least 2")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, TokenRingRule)
        kind = {"k-state": KSTATE, "three-state": THREE, "four-state": FOUR}[rule.machine]
        return {"n": int(float(params[rule.machines_param])), "k": int(float(params[rule.states_param])),
                "kind": kind}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("privileges", "machine that moved")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n1 = c["n"] + 1
        setup = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 371])))
        values = {KSTATE: c["k"], THREE: 3, FOUR: 2}[c["kind"]]
        s = setup.integers(0, values, n1).astype(np.int64)
        up = setup.integers(0, 2, n1).astype(np.int64)
        up[0], up[-1] = 1, 0
        state.data.update(rng=seed_state(np.uint64(state.seed)), s=s, up=up,
                          who=np.zeros(2 * n1, np.int64), which=np.zeros(2 * n1, np.int64),
                          counts=[], movers=[], buf=np.zeros(1, np.int64), mbuf=np.zeros(1, np.int64))
        state.data["now"] = int(privileges(c["kind"], s, up, c["k"], state.data["who"], state.data["which"]))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["now"]), float(d["movers"][-1]) if d["movers"] else -1.0]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        done = daemon_moves(c["kind"], d["s"], d["up"], c["k"], 1, d["who"], d["which"], d["rng"], d["buf"],
                            d["mbuf"])
        if done == 0:
            return "absorbed"  # no privilege left: the system is deadlocked
        d["counts"].append(int(d["buf"][0]))
        d["movers"].append(int(d["mbuf"][0]))
        d["now"] = int(privileges(c["kind"], d["s"], d["up"], c["k"], d["who"], d["which"]))
        state.time = float(state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        counts = np.asarray(d["counts"] + [d["now"]])
        bad = np.flatnonzero(counts != 1)
        stab = int(bad[-1] + 1) if bad.size else 0
        return {"moves": len(d["movers"]), "privileges": d["now"], "legitimate": d["now"] == 1,
                "moves_to_legitimate": stab if stab < counts.size else -1,
                "min_privileges": int(counts.min())}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"privileges": np.asarray(d["counts"], np.int64), "mover": np.asarray(d["movers"], np.int64)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"state": state.data["s"].copy(), "up": state.data["up"].copy()}
