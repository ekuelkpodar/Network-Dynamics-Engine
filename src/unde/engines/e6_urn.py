"""Engine E6, the urn model with triggering (Tria, Loreto, Servedio and
Strogatz, Sci. Rep. 4 (2014) 5890).

Executes :class:`~unde.spec.UrnTriggeringRule`.  The urn is kept as a flat
array of ball copies (one entry per copy, holding the element it is a copy
of), so a uniform draw from the urn is a uniform index into the array.
Each draw records the element, appends rho copies of it and, if the element
had never been drawn, appends nu + 1 brand-new elements (one copy each).

In the semantic version every element carries a label.  The next draw gives
weight 1 to the copies of the favoured elements (those with the label of
the last element drawn, the element that brought that label into the urn,
and the elements the last element itself brought in) and weight eta to the
rest.  The favoured set holds at most 2(nu + 1) + 1 elements, so the draw
first picks favoured or not by weighted mass, then a favoured copy directly
or an unfavoured one by rejection from the whole urn.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, UrnTriggeringRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("rho", "nu", "eta", "initial", "draws", "steps")


class Urn:
    """The state of one urn with triggering (plain or semantic)."""

    def __init__(self, rho: int, nu: int, eta: float, initial: int, semantic: bool,
                 rng: np.random.Generator, capacity: int) -> None:
        self.rho, self.nu, self.eta, self.semantic, self.rng = rho, nu, eta, semantic, rng
        self.balls = np.empty(max(capacity, 2 * initial + 16), np.int64)
        self.balls[:initial] = np.arange(initial)
        self.size = initial                       # copies in the urn
        self.elements = initial                   # distinct elements in the urn
        self.copies = [1] * initial               # copies of each element
        self.drawn = [0] * initial                # times each element was drawn
        # labels: initial elements in groups of nu + 1
        self.label = [i // (nu + 1) for i in range(initial)]
        self.groups: list[list[int]] = [list(range(g * (nu + 1), min(initial, (g + 1) * (nu + 1))))
                                        for g in range(-(-initial // (nu + 1)))]
        self.trigger: list[int] = [-1] * len(self.groups)   # element that brought each label in
        self.child: list[int] = [-1] * initial              # label an element brought in
        self.last = -1
        self.sequence: list[int] = []
        self.distinct = 0

    def _grow(self, extra: int) -> None:
        if self.size + extra > self.balls.size:
            self.balls = np.concatenate([self.balls, np.empty(max(extra, self.balls.size), np.int64)])

    def favoured(self) -> list[int]:
        """Elements with weight 1 for the next draw (semantic version)."""
        s = self.last
        lab = self.label[s]
        out = list(self.groups[lab])
        if self.trigger[lab] >= 0:
            out.append(self.trigger[lab])
        if self.child[s] >= 0:
            out.extend(self.groups[self.child[s]])
        return out

    def pick(self) -> int:
        rng = self.rng
        if not self.semantic or self.last < 0 or self.eta == 1.0:
            return int(self.balls[rng.integers(self.size)])
        fav = self.favoured()
        mass = np.array([self.copies[e] for e in fav], dtype=np.float64)
        inside = float(mass.sum())
        outside = self.eta * (self.size - inside)
        if rng.random() * (inside + outside) < inside:
            return fav[int(np.searchsorted(np.cumsum(mass), rng.random() * inside, side="right"))]
        fset = set(fav)
        while True:
            e = int(self.balls[rng.integers(self.size)])
            if e not in fset:
                return e

    def draw(self) -> bool:
        """One draw; True if the element drawn was new."""
        e = self.pick()
        self.sequence.append(e)
        new = self.drawn[e] == 0
        self.drawn[e] += 1
        self._grow(self.rho + self.nu + 1)
        self.balls[self.size:self.size + self.rho] = e
        self.size += self.rho
        self.copies[e] += self.rho
        if new:
            self.distinct += 1
            k = self.nu + 1
            ids = list(range(self.elements, self.elements + k))
            self.balls[self.size:self.size + k] = ids
            self.size += k
            self.elements += k
            lab = len(self.groups)
            self.groups.append(ids)
            self.trigger.append(e)
            self.child[e] = lab
            self.copies.extend([1] * k)
            self.drawn.extend([0] * k)
            self.label.extend([lab] * k)
            self.child.extend([-1] * k)
        self.last = e
        return new


def heaps_slope(t: NDArray[np.float64], d: NDArray[np.float64], tail: float = 0.5) -> float:
    """Least-squares slope of log D against log N over the last ``tail`` of the log range."""
    keep = (t > 0) & (d > 0)
    x, y = np.log(t[keep]), np.log(d[keep])
    sel = x >= x[0] + (1 - tail) * (x[-1] - x[0])
    return float(np.polyfit(x[sel], y[sel], 1)[0])


class UrnTriggeringEngine(SteppedEngine):
    """Engine E6 for the urn model with triggering (see the module docstring)."""

    code = "E6"
    default_max_steps = 100_000
    time_label = "Draws"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: UrnTriggeringRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, UrnTriggeringRule)
        v = self._values(params, rule)
        for name in ("rho", "nu", "initial", "draws", "steps"):
            if v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number")
        if not 0.0 < v["eta"] <= 1.0:
            raise ValueError(f"{spec.id}: eta must lie in (0, 1]")
        if v["initial"] < 1:
            raise ValueError(f"{spec.id}: the urn must start with at least one ball")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return {**self._values(params, rule), "semantic": rule.semantic}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("distinct elements drawn", "elements in the urn", "share of draws that were new")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        draws = int(c["draws"])
        marks = np.unique(np.round(np.geomspace(1, draws, int(c["steps"]))).astype(int))
        cap = int(c["initial"]) + draws * int(c["rho"]) + 1024
        urn = Urn(int(c["rho"]), int(c["nu"]), float(c["eta"]), int(c["initial"]),
                  bool(c["semantic"]), generator(state.seed), cap)
        state.data.update(urn=urn, marks=marks, done=0, new=0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        urn: Urn = d["urn"]
        return [float(urn.distinct), float(urn.elements), d["new"] / max(d["done"], 1)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        urn: Urn = d["urn"]
        target = int(d["marks"][state.step])
        while d["done"] < target:
            d["new"] += urn.draw()
            d["done"] += 1
        state.time = float(d["done"])
        return "absorbed" if state.step + 1 >= d["marks"].size else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        urn: Urn = state.data["urn"]
        t = np.asarray(state.times, dtype=np.float64)
        dist = np.asarray([r[0] for r in state.rows], dtype=np.float64)
        slope = heaps_slope(t, dist) if t.size >= 4 else float("nan")
        return {"draws": state.data["done"], "distinct": urn.distinct,
                "urn_elements": urn.elements, "heaps_exponent_fit": slope}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        urn: Urn = state.data["urn"]
        seq = np.asarray(urn.sequence, dtype=np.int64)
        return {"sequence": seq, "labels": np.asarray(urn.label, dtype=np.int64)[seq]}
