"""B2 reliability structures (an extension near E10).

A *structure* is a Boolean function of named component states (True = working). Shared
components are shared by name: a gate used by two branches is one random variable, sampled
once per run, never two. Static connectivity alone says whether the system works *now*;
lifetime reliability needs component lifetime distributions, which :func:`lifetime_mc` adds.

* :func:`exact_reliability` enumerates all 2^n component states (n <= ``MAX_EXACT``), so it
  is exact for any structure, with or without shared components.
* :func:`series` / :func:`parallel` / :func:`k_of_n` build structures from sub-structures.
* :func:`consecutive_ring` is the circular consecutive-k-out-of-n:F system: it fails when at
  least k *adjacent* components on a ring fail, wrap-around included.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

MAX_EXACT = 22
State = Mapping[str, bool]


@dataclass(frozen=True)
class Structure:
    components: tuple[str, ...]
    works: Callable[[State], bool]
    label: str = ""

    def __call__(self, s: State) -> bool:
        return self.works(s)


def component(name: str) -> Structure:
    return Structure((name,), lambda s: bool(s[name]), name)


def _union(parts: Sequence[Structure]) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for p in parts:
        for c in p.components:
            seen.setdefault(c, None)
    return tuple(seen)


def series(*parts: Structure) -> Structure:
    return Structure(_union(parts), lambda s: all(p(s) for p in parts), "series(" + ",".join(p.label for p in parts) + ")")


def parallel(*parts: Structure) -> Structure:
    return Structure(_union(parts), lambda s: any(p(s) for p in parts), "parallel(" + ",".join(p.label for p in parts) + ")")


def k_of_n(k: int, *parts: Structure) -> Structure:
    if not 1 <= k <= len(parts):
        raise ValueError("need 1 <= k <= number of parts")
    return Structure(_union(parts), lambda s: sum(p(s) for p in parts) >= k, f"{k}-of-{len(parts)}")


def consecutive_ring(names: Sequence[str], k: int) -> Structure:
    """Fails when >= k adjacent components on the ring (wrap-around) have failed."""
    n = len(names)
    if not 1 <= k <= n:
        raise ValueError("need 1 <= k <= n")
    names = tuple(names)

    def works(s: State) -> bool:
        down = [not s[c] for c in names]
        return not any(all(down[(i + j) % n] for j in range(k)) for i in range(n))

    return Structure(names, works, f"ring-{k}-of-{n}:F")


def exact_reliability(st: Structure, p: Mapping[str, float]) -> float:
    """P(system works) with independent components working with probabilities ``p``."""
    comps = st.components
    if len(comps) > MAX_EXACT:
        raise ValueError(f"exact enumeration is limited to {MAX_EXACT} components")
    for c in comps:
        if c not in p or not 0.0 <= p[c] <= 1.0:
            raise ValueError(f"component {c!r} needs a probability in [0, 1]")
    total = 0.0
    for bits in itertools.product((True, False), repeat=len(comps)):
        s = dict(zip(comps, bits, strict=True))
        if st(s):
            w = 1.0
            for c, b in s.items():
                w *= p[c] if b else 1.0 - p[c]
            total += w
    return total


def failure_patterns(st: Structure) -> list[frozenset[str]]:
    """Minimal sets of failed components that make the system fail (minimal cut sets)."""
    comps = st.components
    cuts: list[frozenset[str]] = []
    for r in range(1, len(comps) + 1):
        for down in itertools.combinations(comps, r):
            ds = frozenset(down)
            if any(c <= ds for c in cuts):
                continue
            if not st({c: c not in ds for c in comps}):
                cuts.append(ds)
    return cuts


def lifetime_mc(st: Structure, samplers: Mapping[str, Callable[[np.random.Generator, int], NDArray[np.float64]]],
                n_runs: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """System lifetimes: each component's lifetime is drawn once per run (so a shared
    component fails at one time for every branch using it); the system lifetime is the first
    component failure time at which the structure stops working."""
    comps = st.components
    life = np.column_stack([samplers[c](rng, n_runs) for c in comps])
    out = np.empty(n_runs)
    for r in range(n_runs):
        order = np.argsort(life[r])
        state = dict.fromkeys(comps, True)
        out[r] = np.inf
        for j in order:
            state[comps[j]] = False
            if not st(state):
                out[r] = life[r, j]
                break
    return out


def exponential(rate: float) -> Callable[[np.random.Generator, int], NDArray[np.float64]]:
    if rate <= 0:
        raise ValueError("rate must be > 0")
    return lambda g, n: g.exponential(1.0 / rate, size=n)


def weibull(shape: float, scale: float) -> Callable[[np.random.Generator, int], NDArray[np.float64]]:
    if shape <= 0 or scale <= 0:
        raise ValueError("shape and scale must be > 0")
    return lambda g, n: scale * g.weibull(shape, size=n)
