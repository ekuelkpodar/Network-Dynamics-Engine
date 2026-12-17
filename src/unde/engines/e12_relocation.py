"""Engine E12, relocation on a board: two groups on a checkerboard with vacant
squares; an individual that has too few neighbours of its own group moves to
the nearest vacant square where it has enough (Schelling 1971, "Area
Distribution").

Executes :class:`~unde.spec.RelocationRule` specs.  There is no network: the
board has ``rows`` x ``columns`` squares with sides and corners, each square
vacant or holding one individual of one of two groups.

* The neighbourhood of a square is the eight surrounding squares (five along
  an edge, three in a corner).  Vacant squares count for nothing.
* An individual with k neighbours is content if at least ``min_like[k - 1]``
  of them are of its own group; with no neighbours it is content.
* A discontent individual moves to the nearest vacant square at which it
  would be content, counting itself as gone from its old square.  Distance is
  the number of squares traversed horizontally and vertically.  Among several
  such squares at the same distance one is drawn at random.  If no vacant
  square satisfies it, it stays.

One step is one round: the individuals that are discontent at its start are
taken in turn (in the order named by the parameter ``order``); one that has
become content by its turn does not move.  The run ends when a round starts
with nobody discontent, or when nobody moved in a round (those still
discontent have no square to go to, and nothing can change any more).

Work per round is at most (number discontent) x (number of vacant squares) x
9, which the limit on the board size bounds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, RelocationRule
from .base import Compiled
from .rng import randint, seed_state
from .stepped import SteppedEngine, SteppedState, generator

Ints = NDArray[np.int64]
Board = NDArray[np.int8]

VACANT, FIRST, SECOND = 0, 1, 2
ORDERS = ("rows", "centre", "random")
#: largest board (squares)
MAX_SQUARES = 40_000


@njit(cache=True, nogil=True)
def neighbours(board: Board, rows: int, cols: int, square: int, group: int, skip: int) -> tuple[int, int]:
    """(like, opposite) neighbours that an individual of ``group`` has, or would
    have, on ``square``; the square ``skip`` is taken to be vacant."""
    r, c = square // cols, square % cols
    like = 0
    opposite = 0
    for dr in range(-1, 2):
        rr = r + dr
        if rr < 0 or rr >= rows:
            continue
        for dc in range(-1, 2):
            cc = c + dc
            if cc < 0 or cc >= cols or (dr == 0 and dc == 0):
                continue
            other = rr * cols + cc
            if other == skip:
                continue
            if board[other] == group:
                like += 1
            elif board[other] != VACANT:
                opposite += 1
    return like, opposite


@njit(cache=True, nogil=True)
def is_content(like: int, opposite: int, min_like: Ints) -> bool:
    k = like + opposite
    return k == 0 or like >= min_like[k - 1]


@njit(cache=True, nogil=True)
def discontent_squares(board: Board, rows: int, cols: int, min_like: Ints) -> Ints:
    """The occupied squares whose individual is discontent, in row order."""
    out = np.empty(board.size, np.int64)
    k = 0
    for s in range(board.size):
        if board[s] == VACANT:
            continue
        like, opposite = neighbours(board, rows, cols, s, board[s], -1)
        if not is_content(like, opposite, min_like):
            out[k] = s
            k += 1
    return out[:k]


@njit(cache=True, nogil=True)
def play_round(board: Board, rows: int, cols: int, min_like: Ints, queue: Ints, who: Ints,
               rng: NDArray[np.uint64]) -> int:
    """One round, in place: the individuals on the squares in ``queue`` (those
    discontent at the start, in their order of moving) take their turns.
    ``who`` holds the individual on every square (-1 if vacant) and follows the
    moves.  Returns the number of moves."""
    position = np.full(board.size, -1, np.int64)  # where each queued individual is now
    for i in range(queue.size):
        position[who[queue[i]]] = queue[i]
    moves = 0
    for i in range(queue.size):
        person = who[queue[i]]
        here = position[person]
        group = board[here]
        like, opposite = neighbours(board, rows, cols, here, group, -1)
        if is_content(like, opposite, min_like):
            continue
        r, c = here // cols, here % cols
        best = -1
        best_distance = rows + cols
        ties = 0
        for v in range(board.size):
            if board[v] != VACANT:
                continue
            distance = abs(v // cols - r) + abs(v % cols - c)
            if distance > best_distance:
                continue
            like, opposite = neighbours(board, rows, cols, v, group, here)
            if not is_content(like, opposite, min_like):
                continue
            if distance < best_distance:
                best, best_distance, ties = v, distance, 1
            else:
                ties += 1
                if randint(rng, ties) == 0:
                    best = v
        if best < 0:
            continue
        board[best] = group
        board[here] = VACANT
        who[best] = person
        who[here] = -1
        position[person] = best
        moves += 1
    return moves


@njit(cache=True, nogil=True)
def tally(board: Board, rows: int, cols: int, min_like: Ints) -> NDArray[np.int64]:
    """Per group (rows 0 and 1): individuals, like neighbours, opposite
    neighbours, individuals without opposite neighbours, discontent individuals."""
    out = np.zeros((2, 5), np.int64)
    for s in range(board.size):
        if board[s] == VACANT:
            continue
        g = board[s] - 1
        like, opposite = neighbours(board, rows, cols, s, board[s], -1)
        out[g, 0] += 1
        out[g, 1] += like
        out[g, 2] += opposite
        if opposite == 0:
            out[g, 3] += 1
        if not is_content(like, opposite, min_like):
            out[g, 4] += 1
    return out


def moving_order(queue: Ints, rows: int, cols: int, order: str, gen: np.random.Generator) -> Ints:
    """The discontent squares (given in row order) in their order of moving."""
    if order == "random":
        return np.asarray(gen.permutation(queue), np.int64)
    if order == "centre":
        away = (np.abs(queue // cols - (rows - 1) / 2.0) + np.abs(queue % cols - (cols - 1) / 2.0))
        return np.asarray(queue[np.argsort(away, kind="stable")], np.int64)
    return queue


class RelocationEngine(SteppedEngine):
    """Engine E12 for :class:`~unde.spec.RelocationRule` (see the module docstring)."""

    code = "E12"
    default_max_steps = 10_000
    time_label = "Round"
    substrate_kinds = ("none",)

    def _sizes(self, spec: ModelSpec, params: dict[str, Any], rule: RelocationRule) -> tuple[int, int, int, int]:
        """(rows, columns, individuals of the first group, of the second group)."""
        rows, cols = float(params[rule.rows]), float(params[rule.columns])
        if rows != int(rows) or cols != int(cols) or rows < 1 or cols < 1:
            raise ValueError(f"{spec.id}: {rule.rows} and {rule.columns} must be whole numbers of at least 1")
        squares = int(rows) * int(cols)
        if squares > MAX_SQUARES:
            raise ValueError(f"{spec.id}: the board is limited to {MAX_SQUARES} squares")
        vacant, share = float(params[rule.vacant]), float(params[rule.second_share])
        if not 0.0 <= vacant < 1.0 or not 0.0 <= share <= 1.0:
            raise ValueError(f"{spec.id}: {rule.vacant} must lie in [0, 1) and {rule.second_share} in [0, 1]")
        people = round((1.0 - vacant) * squares)
        second = round(share * people)
        return int(rows), int(cols), people - second, second

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, RelocationRule)
        self._sizes(spec, params, rule)
        table = np.asarray(params[rule.min_like], np.float64).ravel()
        if table.size != 8 or np.any(table != np.floor(table)) or np.any(table < 0) \
                or np.any(table > np.arange(1, 9)):
            raise ValueError(f"{spec.id}: {rule.min_like} must be eight whole numbers, entry k (k = 1 to 8) "
                             "between 0 and k: the like neighbours wanted when one has k neighbours")
        if params[rule.order] not in ORDERS:
            raise ValueError(f"{spec.id}: {rule.order} must be one of {ORDERS}")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, RelocationRule)
        rows, cols, first, second = self._sizes(spec, params, rule)
        return {"rows": rows, "cols": cols, "first": first, "second": second,
                "min_like": np.asarray(params[rule.min_like], np.float64).ravel().astype(np.int64),
                "order": str(params[rule.order])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("discontent", "moves in the round", "share of neighbours of own group",
                "share with no neighbour of the other group")

    def _measure(self, state: SteppedState) -> None:
        c, d = state.compiled.data, state.data
        d["tally"] = tally(d["board"], c["rows"], c["cols"], c["min_like"])

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        squares = c["rows"] * c["cols"]
        gen = generator(state.seed)
        if init.mode == "values":
            # an explicit board, row by row: 0 vacant, 1 first group, 2 second group
            given = np.asarray(init.values if init.values is not None else [], np.float64)
            if given.size != squares or not np.all(np.isin(given, (0.0, 1.0, 2.0))):
                raise ValueError(f"{state.compiled.spec.id}: initial values must be {squares} numbers, row "
                                 "by row: 0 for a vacant square, 1 and 2 for the two groups")
            board = given.astype(np.int8)
        else:
            board = np.zeros(squares, np.int8)
            where = gen.permutation(squares)
            board[where[:c["first"]]] = FIRST
            board[where[c["first"]:c["first"] + c["second"]]] = SECOND
        who = np.full(squares, -1, np.int64)
        occupied = np.flatnonzero(board != VACANT)
        who[occupied] = np.arange(occupied.size)
        state.data.update(board=board, initial=board.copy(), who=who, gen=gen,
                          rng=seed_state(np.uint64(gen.integers(0, 2**63))), moves=0, last_moves=0,
                          rounds=0, moved=np.zeros(occupied.size, np.bool_))
        self._measure(state)
        state.data["initial_tally"] = state.data["tally"].copy()
        if int(state.data["tally"][:, 4].sum()) == 0:
            state.stop_reason = "absorbed"

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        t = d["tally"]
        people = max(int(t[:, 0].sum()), 1)
        links = int(t[:, 1].sum() + t[:, 2].sum())
        return [float(t[:, 4].sum()), float(d["last_moves"]),
                float(t[:, 1].sum()) / links if links else float("nan"), float(t[:, 3].sum()) / people]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        board = d["board"]
        queue = discontent_squares(board, c["rows"], c["cols"], c["min_like"])
        queue = moving_order(queue, c["rows"], c["cols"], c["order"], d["gen"])
        before = d["who"].copy()
        moves = int(play_round(board, c["rows"], c["cols"], c["min_like"], queue, d["who"], d["rng"]))
        gone = before[(before >= 0) & (before != d["who"])]
        d["moved"][gone] = True
        d["last_moves"] = moves
        d["moves"] += moves
        state.time = float(state.step + 1)
        if moves:
            d["rounds"] = int(state.time)
            self._measure(state)
        if moves == 0 or int(d["tally"][:, 4].sum()) == 0:
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        out: dict[str, Any] = {"squares": int(d["board"].size), "moves": int(d["moves"]),
                               "rounds_with_moves": int(d["rounds"]),
                               "individuals_that_moved": int(d["moved"].sum())}
        for label, t in (("", d["tally"]), ("initial_", d["initial_tally"])):
            people = int(t[:, 0].sum())
            links = int(t[:, 1].sum() + t[:, 2].sum())
            out[f"{label}discontent"] = int(t[:, 4].sum())
            out[f"{label}like_share"] = float(t[:, 1].sum()) / links if links else float("nan")
            out[f"{label}no_opposite_share"] = float(t[:, 3].sum()) / people if people else float("nan")
            for g, name in enumerate(("first", "second")):
                n_g, own, other = int(t[g, 0]), int(t[g, 1]), int(t[g, 2])
                out[f"{label}like_share_{name}"] = own / (own + other) if own + other else float("nan")
                out[f"{label}neighbours_{name}"] = (own + other) / n_g if n_g else float("nan")
        out["n_first"], out["n_second"] = int(d["tally"][0, 0]), int(d["tally"][1, 0])
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"final_board": state.data["board"].copy(), "initial_board": state.data["initial"].copy()}
