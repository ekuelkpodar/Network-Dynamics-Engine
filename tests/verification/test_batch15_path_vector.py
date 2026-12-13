"""Verification of path-vector routing on the stable paths problem (PM-299).

Source: Griffin, Shepherd, Wilfong, 'The Stable Paths Problem and
Interdomain Routing', IEEE/ACM Trans. Networking 10, 232 (2002).  Checks
against the source's figures (the stable assignments of every named
instance, Figs. 1 to 4; the oscillation of BAD GADGET, Fig. 6), against its
statements about the protocol SPVP (it reaches the solution of the instances
without conflict, cannot settle on BAD GADGET, can cycle on NAUGHTY GADGET,
and any state it settles in is a stable assignment, Theorem V.6), and a run
worked by hand.  The stability check used here is written out separately
from the engine's.
"""

from __future__ import annotations

from itertools import pairwise, product
from typing import Any

import numpy as np
import pytest

import unde
import unde.analytic as an
from unde.engines import engine_for
from unde.engines.e1_protocols import INSTANCES, best_path
from unde.run.config import InitSpec, StopSpec

MODEL = "PM-299"
Path = tuple[int, ...]

#: the solutions printed or drawn in the source (Figs. 1b, 1d, 2b, 3b, 3c, 4b; Sec. III text)
SOLUTIONS: dict[str, list[dict[int, Path]]] = {
    "shortest-1": [{1: (1, 0), 2: (2, 0), 3: (3, 0), 4: (4, 3, 0)}],
    "shortest-2": [{1: (1, 0), 2: (2, 0), 3: (3, 0), 4: (4, 2, 0)}],
    "good-gadget": [{1: (1, 3, 0), 2: (2, 0), 3: (3, 0), 4: (4, 3, 0)}],
    "naughty-gadget": [{1: (1, 3, 0), 2: (2, 0), 3: (3, 0), 4: (4, 3, 0)}],
    "bad-gadget": [],
    "disagree": [{1: (1, 2, 0), 2: (2, 0)}, {1: (1, 0), 2: (2, 1, 0)}],
    "bad-backup": [{1: (1, 3, 0), 2: (2, 0), 3: (3, 0), 4: (4, 0)}],
}


def _stable(permitted: dict[int, tuple[Path, ...]], assignment: dict[int, Path]) -> bool:
    """pi(u) = best(choices(pi, u), u) for every u, written out from Sec. III:
    choices are the permitted paths (u v) pi(v) over the links {u, v}."""
    links = {frozenset(pair) for paths in permitted.values() for p in paths for pair in pairwise(p)}
    full = {0: (0,), **assignment}
    for u, ranked in permitted.items():
        choices = [(u, *full[v]) for v in full if frozenset((u, v)) in links and full[v]
                   and (u, *full[v]) in ranked]
        best = min(choices, key=ranked.index) if choices else ()
        if full[u] != best:
            return False
    return True


def _all_stable(permitted: dict[int, tuple[Path, ...]]) -> list[dict[int, Path]]:
    nodes = sorted(permitted)
    found = []
    for combo in product(*[((), *permitted[u]) for u in nodes]):
        assignment = dict(zip(nodes, combo, strict=True))
        if _stable(permitted, assignment):
            found.append(assignment)
    return found


def _same(a: list[dict[int, Path]], b: list[dict[int, Path]]) -> bool:
    return sorted(sorted(x.items()) for x in a) == sorted(sorted(x.items()) for x in b)


def _run(instance: str, schedule: str, seed: int, steps: int | None = None, **extra: Any) -> tuple[Any, Any, str]:
    spec = unde.models.get(MODEL)
    engine = engine_for("E1", spec.rule)
    compiled = engine.compile(spec, unde.substrates.NoGraph(),
                              spec.resolve_params({"instance": instance, "schedule": schedule, **extra}))
    state = engine.initialise(compiled, InitSpec(), seed)
    why = engine.advance(state, StopSpec(max_steps=steps))
    return engine, state, why


def _assignment(state: Any) -> dict[int, Path]:
    return {u: p for u, p in state.data["rib"].items() if u != 0}


def test_stable_assignments_are_those_of_the_figures() -> None:
    for name, expected in SOLUTIONS.items():
        assert _same(_all_stable(INSTANCES[name]), expected), name
        solutions = an.stable_paths_solutions(name)
        assert solutions is not None and _same(solutions, expected), name
    # the instances as the source relates them (Sec. III)
    good, naughty, bad, backup = (INSTANCES[k] for k in ("good-gadget", "naughty-gadget", "bad-gadget", "bad-backup"))
    assert naughty[3] == ((3, 4, 2, 0), *good[3]) and {k: v for k, v in naughty.items() if k != 3} == {
        k: v for k, v in good.items() if k != 3}                       # one path added at node 3
    assert bad[4] == naughty[4][::-1] and {k: v for k, v in bad.items() if k != 4} == {
        k: v for k, v in naughty.items() if k != 4}                    # node 4's ranking reversed
    assert backup[4] == ((4, 0), *bad[4])                               # (4 0) added on top
    assert INSTANCES["shortest-2"][4] == INSTANCES["shortest-1"][4][::-1]


def test_figure_6_is_a_sequence_of_best_responses() -> None:
    """Fig. 6: ten path assignments of BAD GADGET, each differing from the one
    before in one node, the last equal to the first.  At every step the node
    that changes takes its best path given the paths the others held."""
    e: Path = ()
    figure = [
        [(1, 0), (2, 0), (3, 4, 2, 0), (4, 2, 0)],
        [(1, 0), (2, 1, 0), (3, 4, 2, 0), (4, 2, 0)],
        [(1, 0), (2, 1, 0), (3, 4, 2, 0), e],
        [(1, 0), (2, 1, 0), (3, 0), e],
        [(1, 0), (2, 1, 0), (3, 0), (4, 3, 0)],
        [(1, 3, 0), (2, 1, 0), (3, 0), (4, 3, 0)],
        [(1, 3, 0), (2, 0), (3, 0), (4, 3, 0)],
        [(1, 3, 0), (2, 0), (3, 0), (4, 2, 0)],
        [(1, 3, 0), (2, 0), (3, 4, 2, 0), (4, 2, 0)],
        [(1, 0), (2, 0), (3, 4, 2, 0), (4, 2, 0)],
    ]
    bad = INSTANCES["bad-gadget"]
    peers = {1: (0, 2, 3), 2: (0, 1, 4), 3: (0, 1, 4), 4: (2, 3)}
    assert figure[0] == figure[-1]
    for before, after in pairwise(figure):
        changed = [u for u in range(1, 5) if before[u - 1] != after[u - 1]]
        assert len(changed) == 1
        u = changed[0]
        held = {0: (0,), **{v: before[v - 1] for v in range(1, 5)}}
        assert after[u - 1] == best_path(bad, u, {w: held[w] for w in peers[u]})
        # and no assignment on the way is stable
        assert not _stable(bad, dict(zip(range(1, 5), after, strict=True)))


@pytest.mark.parametrize("instance", ["shortest-1", "shortest-2", "good-gadget", "bad-backup"])
def test_protocol_reaches_the_unique_solution(instance: str) -> None:
    (expected,) = SOLUTIONS[instance]
    for schedule in ("random", "round-robin"):
        for seed in range(30):
            engine, state, why = _run(instance, schedule, seed)
            assert why == "absorbed" and _assignment(state) == expected
            s = engine.scalars(state)
            assert s["converged"] == 1 and s["assignment_is_stable"] == 1 and s["messages_waiting"] == 0
            assert s["n_stable_assignments"] == 1 and s["nodes_with_path"] == 4
    r = unde.simulate(MODEL, params={"instance": instance}, seed=1)
    assert r.stop_reason == "absorbed"
    assert list(r.node["path_rank"][1:]) == [INSTANCES[instance][u].index(expected[u]) + 1 for u in range(1, 5)]
    assert list(r.node["next_hop"]) == [-1] + [expected[u][1] for u in range(1, 5)]
    assert list(r.node["path_length"]) == [0] + [len(expected[u]) - 1 for u in range(1, 5)]


def test_disagree_reaches_either_solution() -> None:
    """DISAGREE has two solutions (Fig. 3).  A run that settles settles in one
    of them, and both occur.  A run in which nodes 1 and 2 each took the
    direct path before hearing of the other's never settles: from then on
    every message between the two makes its receiver change path and send
    one message back, so two messages circulate for ever, whatever the order
    ('SPVP can even diverge when a solution exists', abstract)."""
    seen = []
    cycling = 0
    for seed in range(120):
        engine, state, why = _run("disagree", "random", seed, steps=3000)
        assert engine.scalars(state)["n_stable_assignments"] == 2
        if why == "absorbed":
            assert state.time == 10.0 and _assignment(state) in SOLUTIONS["disagree"]
            seen.append(SOLUTIONS["disagree"].index(_assignment(state)))
        else:
            cycling += 1
            between = len(state.data["queues"][1, 2]) + len(state.data["queues"][2, 1])
            assert why == "step-limit" and between == 2 and engine.scalars(state)["path_changes"] > 1000
    assert len(seen) >= 20 and 5 <= sum(seen) <= len(seen) - 5      # both solutions occur
    assert cycling >= 20


def test_bad_gadget_never_settles() -> None:
    """BAD GADGET has no stable assignment, so SPVP cannot reach a stable state (Sec. IV)."""
    for schedule in ("random", "round-robin"):
        for seed in range(10):
            engine, state, why = _run("bad-gadget", schedule, seed, steps=20000)
            s = engine.scalars(state)
            assert why == "step-limit" and s["converged"] == 0 and s["messages_waiting"] > 0
            assert s["n_stable_assignments"] == 0 and s["path_changes"] > 5000
            assert np.asarray(state.rows)[:, 0].max() < 100       # the queues do not pile up


def _snapshot(state: Any) -> Any:
    d = state.data
    return (tuple(sorted(d["rib"].items())),
            tuple(sorted((u, tuple(sorted(told.items()))) for u, told in d["rib_in"].items())),
            tuple(sorted((link, tuple(q)) for link, q in d["queues"].items())), d["cursor"])


def test_naughty_gadget_settles_only_on_its_solution_and_can_cycle() -> None:
    """NAUGHTY GADGET has one solution, yet 'SPVP can diverge for this problem'
    (Sec. III) and 'can oscillate for an arbitrary amount of time before
    converging' (Sec. IV)."""
    (expected,) = SOLUTIONS["naughty-gadget"]
    changes = []
    for seed in range(40):
        engine, state, why = _run("naughty-gadget", "random", seed)
        assert why == "absorbed" and _assignment(state) == expected
        changes.append(engine.scalars(state)["path_changes"])
    quiet = [_run("good-gadget", "random", seed)[0:2] for seed in range(40)]
    assert np.mean(changes) > 2 * np.mean([e.scalars(s)["path_changes"] for e, s in quiet])
    # the fixed cyclic order is a fair order under which it never settles: the whole
    # state of the network (paths, what was told, queues, position in the order) recurs
    engine, state, why = _run("naughty-gadget", "round-robin", 0, steps=200)
    assert why == "step-limit"
    first = _snapshot(state)
    period = 0
    for k in range(1, 2001):
        assert engine.advance(state, StopSpec(max_steps=200 + k)) == "step-limit"
        if _snapshot(state) == first:
            period = k
            break
    assert period > 0


def _random_instance(rng: np.random.Generator) -> list[float]:
    """Random ranked simple paths to node 0 among 5 nodes, as the flat list of a custom instance."""
    flat: list[float] = []
    for u in range(1, 5):
        others = [v for v in range(1, 5) if v != u]
        paths = {(u, 0)}
        for _ in range(int(rng.integers(1, 4))):
            k = int(rng.integers(0, 3))
            paths.add((u, *[int(v) for v in rng.permutation(others)[:k]], 0))
        ranked = sorted(paths)
        for i in rng.permutation(len(ranked)):
            flat += [float(v) for v in ranked[int(i)]] + [-1.0]
    return flat[:-1]


def test_a_settled_state_is_a_stable_assignment() -> None:
    """Theorem V.6 on random instances: whenever no message is waiting, the
    paths held are a stable assignment."""
    rng = np.random.default_rng(7)
    settled = unsolvable = several = 0
    for trial in range(150):
        flat = _random_instance(rng)
        engine, state, why = _run("custom", "random", trial, steps=3000, paths=flat)
        permitted = state.compiled.data["permitted"]
        solutions = _all_stable(permitted)
        s = engine.scalars(state)
        assert s["n_stable_assignments"] == len(solutions)
        several += len(solutions) > 1
        if why == "absorbed":
            settled += 1
            assert _stable(permitted, _assignment(state)) and _assignment(state) in solutions
            assert s["assignment_is_stable"] == 1
        if not solutions:
            unsolvable += 1
            assert why == "step-limit"
    # (none of these random instances happens to be without a solution; that case is
    # BAD GADGET, in test_bad_gadget_never_settles)
    assert settled > 100 and several > 0 and unsolvable == 0


def test_first_steps_by_hand() -> None:
    """DISAGREE in the fixed cyclic order of the links 1>0, 2>0, 0>1, 2>1, 0>2, 1>2
    (sender > receiver).  At the start every link carries the sender's path:
    (0) from node 0, 'no path' from nodes 1 and 2."""
    e: Path = ()
    paths = []
    waiting = []
    for steps in range(1, 15):
        _, state, _ = _run("disagree", "round-robin", 0, steps=steps)
        paths.append((state.data["rib"][1], state.data["rib"][2]))
        waiting.append(state.data["waiting"])
    assert paths == [
        (e, e), (e, e),                        # node 0 hears 'no path' twice: nothing changes
        ((1, 0), e),                           # 0>1: node 1 learns (0), takes (1 0), tells 0 and 2
        ((1, 0), e),                           # 2>1: 'no path'
        ((1, 0), (2, 0)),                      # 0>2: node 2 learns (0), takes (2 0), tells 0 and 1
        ((1, 0), (2, 0)),                      # 1>2: the old 'no path' comes first
        ((1, 0), (2, 0)), ((1, 0), (2, 0)),    # node 0 hears (1 0) and (2 0)
        ((1, 2, 0), (2, 0)),                   # 2>1: node 1 learns (2 0), prefers (1 2 0)
        ((1, 2, 0), (2, 1, 0)),                # 1>2: node 2 learns (1 0), prefers (2 1 0)
        ((1, 2, 0), (2, 1, 0)), ((1, 2, 0), (2, 1, 0)),
        ((1, 0), (2, 1, 0)),                   # 2>1: node 1 learns (2 1 0); (1 2 1 0) is no path
        ((1, 0), (2, 0)),                      # 1>2: node 2 learns (1 2 0); back to (2 0)
    ]
    assert waiting == [5, 4, 5, 4, 5, 4, 3, 2, 3, 4, 3, 2, 3, 4]


def test_custom_instances_and_refusals() -> None:
    good = [1, 3, 0, -1, 1, 0, -1, 2, 1, 0, -1, 2, 0, -1, 3, 0, -1, 4, 3, 0, -1, 4, 2, 0]
    for seed in range(5):
        _, custom, why = _run("custom", "random", seed, paths=[float(v) for v in good])
        _, named, _ = _run("good-gadget", "random", seed)
        assert why == "absorbed" and custom.compiled.data["permitted"] == INSTANCES["good-gadget"]
        assert _assignment(custom) == _assignment(named) and custom.time == named.time
    spec = unde.models.get(MODEL)
    assert spec.substrates == ("none",)
    # the default list of paths is DISAGREE
    _, state, _ = _run("custom", "random", 0)
    assert state.compiled.data["permitted"] == INSTANCES["disagree"]
    for paths, message in (([1.0, 2.0], "does not lead"), ([1.0, 1.0, 0.0], "twice"),
                           ([1.0, 0.0, -1.0, 1.0, 0.0], "listed twice"), ([2.0, 0.0], "without gaps"),
                           ([1.0, 2.0, 0.0], "no permitted path of its own"), ([1.5, 0.0], "whole node numbers")):
        with pytest.raises(ValueError, match=message):
            unde.simulate(MODEL, params={"instance": "custom", "paths": paths}, seed=1)
    with pytest.raises(ValueError):
        unde.simulate(MODEL, params={"schedule": "sometimes"}, seed=1)
    a = unde.simulate(MODEL, seed=3, max_steps=500)
    b = unde.simulate(MODEL, seed=3, max_steps=500)
    assert a.stop_reason == "step-limit" and a.scalars == b.scalars
    assert np.array_equal(a.series["messages waiting"], b.series["messages waiting"])
