"""Engine E1, a table of neighbourhoods: deterministic cellular automata on a
line of sites.

Executes :class:`~unde.spec.NeighbourhoodTableRule` specs;
:func:`unde.engines.engine_for` finds this engine from the kind of rule.

Source of the rule: Wolfram, 'Statistical mechanics of cellular automata',
Rev. Mod. Phys. 55, 601 (1983), Sec. II and Fig. 1.  Every site of a line
holds 0 or 1.  In one time step all sites change at the same moment; the new
value of a site is read from a table of eight entries, one for each possible
set of values of the site's left neighbour, the site itself and its right
neighbour at the step before.  The table is given as a number from 0 to 255:
its eight binary digits are the new values for the neighbourhoods 111, 110,
101, 100, 011, 010, 001, 000 in that order.

The line is finite (Sec. II, p. 607, and Sec. IV): either a ring, on which
the first and last sites are neighbours ('periodic boundary conditions'), or
an open chain, on which the sites beyond each end are held at 0 ('null
boundary conditions').  Here the ring is a network in which node i is linked
to nodes i - 1 and i + 1 modulo n, and the chain one in which node i is
linked to i - 1 and i + 1 where they exist; node i - 1 is the left neighbour
of node i.  Any other network is refused: left and right are not defined on
it.

A run starts either from listed sites with value 1 and all others 0 (the
single nonzero site of Fig. 3), or from a 'disordered' configuration in which
every site is 1 with the same probability, independently (Fig. 8).  Nothing
else is random.  A run ends early ('absorbed') at the first step that leaves
the configuration unchanged: it then never changes again.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, NeighbourhoodTableRule
from .base import Compiled, check_nodes
from .stepped import SteppedEngine, SteppedState, generator

#: the configurations of the first steps are kept (for the picture of the run)
#: as long as they hold no more than this many site values in all
MAX_HISTORY_CELLS = 4_000_000

SERIES = ("density", "sites changed")


def table_of(rule_number: int) -> NDArray[np.int8]:
    """New value for each neighbourhood, indexed by 4 * left + 2 * centre + right."""
    return np.array([(int(rule_number) >> k) & 1 for k in range(8)], np.int8)


def step(cells: NDArray[np.int8], table: NDArray[np.int8], periodic: bool) -> NDArray[np.int8]:
    """The configuration one time step after ``cells``.

    ``periodic`` closes the line into a ring; otherwise the sites beyond each
    end count as 0."""
    left = np.empty_like(cells)
    right = np.empty_like(cells)
    left[1:] = cells[:-1]
    right[:-1] = cells[1:]
    left[0] = cells[-1] if periodic else 0
    right[-1] = cells[0] if periodic else 0
    out: NDArray[np.int8] = table[4 * left + 2 * cells + right]
    return out


def line_of(graph: Any) -> bool:
    """Whether ``graph`` is a ring (``True``) or an open chain (``False``) with
    its nodes numbered along the line; ``ValueError`` for any other network."""
    n = int(graph.n_nodes)
    hint = ("the model runs on a line of sites: build the network with ring(n) (first and last "
            "site joined, n at least 3) or path(n) (open ends, n at least 2)")
    if n < 2:
        raise ValueError(hint)
    degree = np.diff(graph.indptr)
    i = np.arange(n)
    if n >= 3 and graph.indices.size == 2 * n and bool(np.all(degree == 2)):
        want = np.sort(np.stack([(i - 1) % n, (i + 1) % n], axis=1), axis=1)
        have = np.sort(np.asarray(graph.indices, np.int64).reshape(n, 2), axis=1)
        if np.array_equal(want, have):
            return True
    if graph.indices.size == 2 * (n - 1) and degree[0] == 1 and degree[-1] == 1 and bool(np.all(degree[1:-1] == 2)):
        src = np.repeat(i, degree)
        if bool(np.all(np.abs(np.asarray(graph.indices, np.int64) - src) == 1)):
            return False
    raise ValueError(hint)


class NeighbourhoodTableEngine(SteppedEngine):
    """Engine E1 for :class:`~unde.spec.NeighbourhoodTableRule` (see the module docstring)."""

    code = "E1"
    #: chosen: most rules never come to rest, so a run needs a finite limit of
    #: its own; one step costs one pass over the sites
    default_max_steps = 1000
    time_label = "Time step"
    init_modes = ("random", "nodes")

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("0", "1")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return SERIES

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, NeighbourhoodTableRule)
        r = float(params[rule.rule_number])
        if r != int(r) or not 0 <= r <= 255:
            raise ValueError(f"{spec.id}: {rule.rule_number} must be a whole number from 0 to 255")
        if not 0.0 <= float(params[rule.density]) <= 1.0:
            raise ValueError(f"{spec.id}: {rule.density} is a probability")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, NeighbourhoodTableRule)
        number = int(float(params[rule.rule_number]))
        return {"periodic": line_of(graph), "number": number, "table": table_of(number),
                "density": float(params[rule.density])}

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled
        n = c.graph.n_nodes
        if init.mode == "nodes":
            cells = np.zeros(n, np.int8)
            cells[check_nodes(init.nodes, n)] = 1
        elif init.mode == "random":
            cells = (generator(state.seed).random(n) < c.data["density"]).astype(np.int8)
        else:
            raise ValueError(f"init mode {init.mode!r} is not available for this model")
        state.codes = cells
        ones = int(cells.sum())
        state.data.update(initial=cells.copy(), changed=0, fixed=False, initial_ones=ones,
                          density_sum=ones / n, history=[cells.copy()])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        old = state.codes
        assert old is not None
        new = step(old, c["table"], c["periodic"])
        d["changed"] = int(np.count_nonzero(new != old))
        state.codes = new
        state.time = float(state.step + 1)
        d["density_sum"] += float(new.sum()) / new.size
        if (len(d["history"]) + 1) * new.size <= MAX_HISTORY_CELLS:
            d["history"].append(new)
        if d["changed"] == 0:
            d["fixed"] = True
            return "absorbed"
        return None

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        return [float(state.codes.sum()) / state.codes.size, float(state.data["changed"])]

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        assert state.codes is not None
        n = state.codes.size
        ones = int(state.codes.sum())
        return {"n_nodes": n, "rule_number": state.compiled.data["number"], "time_steps": state.step,
                "initial_ones": int(d["initial_ones"]), "final_ones": ones, "final_density": ones / n,
                "mean_density": d["density_sum"] / (state.step + 1), "fixed": int(d["fixed"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "initial_state": state.data["initial"].copy()}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"history": np.stack(state.data["history"])}


__all__ = ["MAX_HISTORY_CELLS", "SERIES", "NeighbourhoodTableEngine", "line_of", "step", "table_of"]
