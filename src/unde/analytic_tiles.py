"""Results for the Tile Assembly Model (P. W. K. Rothemund and E. Winfree,
'The program-size complexity of self-assembled squares', Proc. 32nd ACM STOC,
459-468 (2000); PM-523).

A tile is a 4-tuple of binding domains (north, east, south, west); tiles do
not rotate.  Each domain has an integer strength, ``null`` has strength 0;
abutting sides with the same domain a bind with strength g(a), mismatched
sides with 0.  From a seed tile at the origin a tile may be added at an
empty site when the summed strength of its bonds to its neighbours is at
least the temperature tau (Sec. 2).  Sites are (x, y); north is y + 1.

Tile sets built here: the binary counter of Fig. 1 (tau = 2), the N^2 tiles
of Fig. 2a (tau = 1, Theorem 1), the 2N - 1 comb of Fig. 2b (tau = 1) and the
2N tiles of Fig. 4a (tau = 2, Theorem 2).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

__all__ = ["TileSystem", "ta_assemble", "ta_binary_counter", "ta_comb_square", "ta_counter_value",
           "ta_free_energy", "ta_is_square", "ta_square_2n", "ta_square_n2", "ta_terminal"]

NULL = "null"
DIRS = ((0, 1), (1, 0), (0, -1), (-1, 0))  # N, E, S, W; side d faces side (d + 2) % 4 of the neighbour


@dataclass
class TileSystem:
    """Tiles (north, east, south, west), domain strengths, the seed tile's
    index and the temperature."""

    tiles: list[tuple[str, str, str, str]]
    strength: dict[str, int]
    seed: int
    tau: int
    names: list[str] = field(default_factory=list)

    def g(self, a: str, b: str) -> int:
        return self.strength.get(a, 1) if a == b and a != NULL else 0


Grid = dict[tuple[int, int], int]


def ta_binary_counter() -> TileSystem:
    """Fig. 1: a seed S, border tiles R (east column, carry 1 into each row)
    and L (bottom row, bits 0), and four rule tiles that add the carry from
    the east to the bit from the south; at tau = 2 row y reads y in binary."""
    st = {"r": 2, "l": 2, "b0": 1, "b1": 1, "c0": 1, "c1": 1}
    tiles = [("r", NULL, NULL, "l"), ("r", NULL, "r", "c1"), ("b0", "l", NULL, "l")]
    names = ["S", "R", "L"]
    for b in (0, 1):
        for c in (0, 1):
            tiles.append((f"b{b ^ c}", f"c{c}", f"b{b}", f"c{b & c}"))
            names.append(f"rule b{b} c{c}")
    return TileSystem(tiles, st, 0, 2, names)


def ta_square_n2(n: int) -> TileSystem:
    """Fig. 2a: one tile per site of an n x n square, a unique strength-1
    domain between each pair of neighbours; the seed is at the south-west."""
    tiles = []
    for y in range(n):
        for x in range(n):
            tiles.append((f"v{x},{y}" if y < n - 1 else NULL, f"h{x},{y}" if x < n - 1 else NULL,
                          f"v{x},{y - 1}" if y > 0 else NULL, f"h{x - 1},{y}" if x > 0 else NULL))
    return TileSystem(tiles, {}, 0, 1, [f"({i % n},{i // n})" for i in range(n * n)])


def ta_comb_square(n: int) -> TileSystem:
    """Fig. 2b: 2n - 1 tiles at tau = 1, a bottom row of n distinct tiles
    joined east-west, each sending up the same column of n - 1 tiles; the
    columns touch on strength-0 sides, so the square is not full."""
    tiles = []
    for x in range(n):
        tiles.append(("u0" if n > 1 else NULL, f"h{x}" if x < n - 1 else NULL, NULL, f"h{x - 1}" if x > 0 else NULL))
    for y in range(1, n):
        tiles.append((f"u{y}" if y < n - 1 else NULL, NULL, f"u{y - 1}", NULL))
    return TileSystem(tiles, {}, 0, 1, [f"row {x}" for x in range(n)] + [f"column {y}" for y in range(1, n)])


def ta_square_2n(n: int) -> TileSystem:
    """Fig. 4a: 2n tiles at tau = 2.  The seed grows a bottom row and a left
    column of numbered tiles by single strength-2 bonds; one blank tile fills
    the rest by two cooperative strength-1 bonds (from the west and the
    south).  The last numbered tiles end in null sides, so growth stops."""
    if n < 2:
        raise ValueError("n >= 2")
    st = {"blank": 1}
    tiles: list[tuple[str, str, str, str]] = [("y1", "x1", NULL, NULL)]
    names = ["seed"]
    for k in range(1, n):  # bottom row, x = k
        st[f"x{k}"] = 2
        tiles.append(("blank", f"x{k + 1}" if k < n - 1 else NULL, NULL, f"x{k}"))
        names.append(f"row {k}")
    for k in range(1, n):  # left column, y = k
        st[f"y{k}"] = 2
        tiles.append((f"y{k + 1}" if k < n - 1 else NULL, "blank", f"y{k}", NULL))
        names.append(f"column {k}")
    tiles.append(("blank", "blank", "blank", "blank"))
    names.append("blank")
    for k in range(1, n):
        st[f"x{k + 1}"] = st[f"y{k + 1}"] = 2
    return TileSystem(tiles, st, 0, 2, names)


def _bond_sum(ts: TileSystem, grid: Grid, site: tuple[int, int], t: int) -> int:
    x, y = site
    total = 0
    for d, (dx, dy) in enumerate(DIRS):
        nb = grid.get((x + dx, y + dy))
        if nb is not None:
            total += ts.g(ts.tiles[t][d], ts.tiles[nb][(d + 2) % 4])
    return total


def _inside(site: tuple[int, int], window: tuple[int, int, int, int] | None) -> bool:
    if window is None:
        return True
    x0, y0, x1, y1 = window
    return x0 <= site[0] <= x1 and y0 <= site[1] <= y1


def ta_moves(ts: TileSystem, grid: Grid, window: tuple[int, int, int, int] | None = None
             ) -> Iterator[tuple[tuple[int, int], int]]:
    """Every (site, tile) addition allowed now (summed bond strength >= tau)."""
    seen: set[tuple[int, int]] = set()
    for (x, y) in grid:
        for dx, dy in DIRS:
            s = (x + dx, y + dy)
            if s in grid or s in seen or not _inside(s, window):
                continue
            seen.add(s)
            for t in range(len(ts.tiles)):
                if _bond_sum(ts, grid, s, t) >= ts.tau:
                    yield s, t


def ta_assemble(ts: TileSystem, rng: np.random.Generator, window: tuple[int, int, int, int] | None = None,
                max_tiles: int = 100_000) -> Grid:
    """Grow from the seed at (0, 0), one random allowed addition at a time,
    until none is left (or ``max_tiles``)."""
    grid: Grid = {(0, 0): ts.seed}
    while len(grid) < max_tiles:
        moves = list(ta_moves(ts, grid, window))
        if not moves:
            break
        site, t = moves[int(rng.integers(len(moves)))]
        grid[site] = t
    return grid


def ta_terminal(ts: TileSystem, grid: Grid, window: tuple[int, int, int, int] | None = None) -> bool:
    """No tile can be added (within the window)."""
    return next(iter(ta_moves(ts, grid, window)), None) is None


def ta_free_energy(ts: TileSystem, grid: Grid) -> int:
    """G(C): the summed strength of all bonds (each counted once)."""
    total = 0
    for (x, y), t in grid.items():
        for d in (0, 1):
            dx, dy = DIRS[d]
            nb = grid.get((x + dx, y + dy))
            if nb is not None:
                total += ts.g(ts.tiles[t][d], ts.tiles[nb][d + 2])
    return total


def ta_is_square(ts: TileSystem, grid: Grid, n: int, full: bool = False) -> bool:
    """Whether the assembly is an n x n square; ``full``: every pair of
    neighbours binds with non-zero strength."""
    xs = [s[0] for s in grid]
    ys = [s[1] for s in grid]
    x0, y0 = min(xs), min(ys)
    if len(grid) != n * n or max(xs) - x0 != n - 1 or max(ys) - y0 != n - 1:
        return False
    if not full:
        return True
    for (x, y), t in grid.items():
        for d in (0, 1):
            dx, dy = DIRS[d]
            nb = grid.get((x + dx, y + dy))
            if nb is not None and ts.g(ts.tiles[t][d], ts.tiles[nb][d + 2]) == 0:
                return False
    return True


def ta_counter_value(ts: TileSystem, grid: Grid, y: int, width: int) -> int | None:
    """The integer that row y of a binary counter assembly shows in its
    ``width`` rule-tile columns west of the border (bit k at x = -1 - k),
    read from each tile's north side; None if the row is incomplete."""
    v = 0
    for k in range(width):
        t = grid.get((-1 - k, y))
        if t is None or t < 3:
            return None
        v |= int(ts.tiles[t][0] == "b1") << k
    return v
