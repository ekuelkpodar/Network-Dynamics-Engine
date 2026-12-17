"""Engine E1, load propagation: load passed down a lattice of layers in random fractions.

Executes :class:`~unde.spec.LoadPropagationRule` specs.  There is no network
(substrate ``none``): the lattice is part of the model.  The state is the load
on every site of one layer.

Every site rests on N sites of the layer below and passes a fraction of its
load to each of them; the N fractions of one site sum to 1 and are drawn anew
for every site and layer.  Every site adds its own weight, 1:

    w(D + 1, j) = 1 + sum over the sites i resting on j of q_ij w(D, i)

(Coppersmith, Liu, Majumdar, Narayan, Witten 1996, Eq. 2.1).  The top layer
(depth 1) carries 1 on every site, so the mean load at depth D is D, and the
total over a layer of L sites is exactly L D.

One step of the engine is one layer; the time axis is the depth.  The run
ends at the depth the model asks for.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import LoadPropagationRule, ModelSpec
from .base import Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState
from .variates import gamma

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

#: how the fractions of a site are drawn, by the code the kernel takes
FRACTIONS = {"uniform": 0, "power": 1, "two-value": 2, "three-piece": 3}
#: most sites a layer may have (the state is two arrays of this many numbers)
MAX_SITES = 4_000_000


def lattice_targets(lattice: str, width: int) -> Ints:
    """``targets[i, k]``: the k-th site of the layer below on which site i rests.

    ``chain``: a ring of ``width`` sites, site i rests on i and i + 1.
    ``fcc``: ``width`` x ``width`` sites with both directions periodic, site
    (x, y), numbered x + width * y, rests on (x, y), (x + 1, y) and (x, y + 1).
    Every site also carries the same number of sites.
    """
    if lattice == "chain":
        i = np.arange(width, dtype=np.int64)
        return np.stack([i, (i + 1) % width], axis=1)
    if lattice == "fcc":
        y, x = np.divmod(np.arange(width * width, dtype=np.int64), width)
        return np.stack([x + width * y, (x + 1) % width + width * y, x + width * ((y + 1) % width)], axis=1)
    raise ValueError(f"unknown lattice {lattice!r}")


@njit(cache=True, nogil=True)
def draw_fractions(q: Floats, mode: int, exponent: float, small: float, point: float, line: float,
                   rng: NDArray[np.uint64]) -> None:
    """Fill ``q`` with the fractions of one site (they sum to 1); see
    :class:`~unde.spec.LoadPropagationRule` for the four modes."""
    n = q.size
    if mode == 3:
        u = uniform(rng)
        if u < point:
            for k in range(n):
                q[k] = 0.0
            q[randint(rng, n)] = 1.0
            return
        if u < point + line:
            empty = randint(rng, n)
            share = uniform(rng)
            first = True
            for k in range(n):
                if k == empty:
                    q[k] = 0.0
                elif first:
                    q[k] = share
                    first = False
                else:
                    q[k] = 1.0 - share
            return
        mode = 0
    if mode == 2:
        for k in range(n):
            q[k] = small
        q[randint(rng, n)] = 1.0 - (n - 1) * small
        return
    total = 0.0
    for k in range(n):
        # uniform on the simplex: exponential variates divided by their sum
        q[k] = -math.log(1.0 - uniform(rng)) if mode == 0 else gamma(rng, exponent)
        total += q[k]
    for k in range(n):
        q[k] /= total


@njit(cache=True, nogil=True)
def propagate(w: Floats, out: Floats, targets: Ints, mode: int, exponent: float, small: float,
              point: float, line: float, rng: NDArray[np.uint64]) -> None:
    """One layer down: ``out`` becomes the load on the layer below ``w``.

    The last site below receives what the others did not, so that the load a
    site passes on is exactly the load it carries.
    """
    n, fan = targets.shape
    q = np.empty(fan, np.float64)
    for j in range(n):
        out[j] = 1.0
    for i in range(n):
        draw_fractions(q, mode, exponent, small, point, line, rng)
        rest = w[i]
        for k in range(fan - 1):
            part = q[k] * w[i]
            if part > rest:
                part = rest
            out[targets[i, k]] += part
            rest -= part
        out[targets[i, fan - 1]] += rest


class LoadPropagationEngine(SteppedEngine):
    """Engine E1 for load propagation (see the module docstring)."""

    code = "E1"
    #: enough for any depth the parameter check allows
    default_max_steps = 1_000_000
    time_label = "Depth"
    threaded = True
    substrate_kinds = ("none",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, LoadPropagationRule)
        lattice, mode = str(params[rule.lattice]), str(params[rule.fractions])
        fan = 2 if lattice == "chain" else 3
        for name in (rule.width, rule.depth):
            v = float(params[name])
            if v != int(v):
                raise ValueError(f"{spec.id}: {name} must be a whole number")
        width = int(float(params[rule.width]))
        sites = width if lattice == "chain" else width * width
        if sites > MAX_SITES:
            raise ValueError(f"{spec.id}: a layer of {sites} sites is too large (at most {MAX_SITES})")
        if int(float(params[rule.depth])) - 1 > self.default_max_steps:
            raise ValueError(f"{spec.id}: {rule.depth} must be at most {self.default_max_steps + 1}")
        if mode == "power" and not float(params[rule.exponent]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.exponent} must be greater than 0")
        if mode == "two-value" and float(params[rule.small]) > 1.0 / (fan - 1):
            raise ValueError(f"{spec.id}: {rule.small} must be at most {1.0 / (fan - 1):.3g} on the {lattice} "
                             "lattice, or the last fraction would be negative")
        if mode == "three-piece":
            if lattice != "fcc":
                raise ValueError(f"{spec.id}: the three-piece fractions are defined for three sites below "
                                 "(the fcc lattice)")
            if float(params[rule.point]) + float(params[rule.line]) > 1.0:
                raise ValueError(f"{spec.id}: {rule.point} + {rule.line} must be at most 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, LoadPropagationRule)
        lattice = str(params[rule.lattice])
        targets = lattice_targets(lattice, int(float(params[rule.width])))
        return {"targets": targets, "depth": int(float(params[rule.depth])),
                "mode": FRACTIONS[str(params[rule.fractions])], "exponent": float(params[rule.exponent]),
                "small": float(params[rule.small]), "point": float(params[rule.point]),
                "line": float(params[rule.line])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("variance of load / mean load", "largest load / mean load",
                "share of sites above twice the mean load", "share of sites below half the mean load")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.data["targets"].shape[0]
        state.data.update(w=np.ones(n, np.float64), spare=np.empty(n, np.float64), depth=1,
                          rng=seed_state(np.uint64(state.seed)))
        state.time = 1.0

    def _row(self, state: SteppedState) -> list[float]:
        v = state.data["w"] / state.data["depth"]
        return [float(v.var()), float(v.max()), float(np.count_nonzero(v > 2.0) / v.size),
                float(np.count_nonzero(v < 0.5) / v.size)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        propagate(d["w"], d["spare"], c["targets"], c["mode"], c["exponent"], c["small"], c["point"],
                  c["line"], d["rng"])
        d["w"], d["spare"] = d["spare"], d["w"]
        d["depth"] += 1
        state.time = float(d["depth"])
        return "absorbed" if d["depth"] >= c["depth"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        w = d["w"]
        v = w / d["depth"]
        centred = v - v.mean()
        var = float(v.var())
        return {"n_sites": int(w.size), "sites_below": int(state.compiled.data["targets"].shape[1]),
                "depth": int(d["depth"]), "total_load": float(w.sum()),
                "mean_load": float(w.mean()), "largest_load": float(w.max()), "smallest_load": float(w.min()),
                "variance": var,
                "skewness": float((centred ** 3).mean() / var ** 1.5) if var > 0 else 0.0,
                "largest_over_mean": float(v.max()),
                "share_above_twice_mean": float(np.count_nonzero(v > 2.0) / v.size),
                "share_above_three_times_mean": float(np.count_nonzero(v > 3.0) / v.size),
                "share_below_half_mean": float(np.count_nonzero(v < 0.5) / v.size)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"load": d["w"].copy(), "load_over_mean": d["w"] / d["depth"]}
