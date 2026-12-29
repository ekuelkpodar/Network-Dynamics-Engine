"""Engine E9, the frog model on Z^d (O.S.M. Alves, F.P. Machado and S.Yu.
Popov, 'The shape theorem for the frog model', Ann. Appl. Probab. 12 (2002)
533-546; built from the arXiv text math/0102182v1, Section 1).

Executes :class:`~unde.spec.FrogRule`.  Discrete time.  At time zero every
site of Z^d holds sleeping particles (frogs): exactly ``frogs`` of them
(the constant configuration of Theorems 1.1 and 1.2), or a random number eta
drawn independently per site (``distribution="heavy"``: eta = (2d)^K with
P[K >= k] = k^-delta for k >= 1, so that P[eta >= (2d)^n] = n^-delta, the
condition (1.3) of Theorem 1.3).  The frogs at the origin are awake.  At each
step every awake frog makes one step of a simple random walk, independently
of the others; there is no exclusion.  When an awake frog lands on a site
whose frogs are still asleep, they all wake up and start walking from the
next step (Z_y(n) = S^y_{n - T(0,y)}).

The state is kept as counts per site: the awake frogs on a site are split
among the 2d neighbours by a multinomial draw.  After n steps no frog can be
farther than n from the origin in the l1 norm, so a box of half-width n
holds the whole run.  Counts above 2^62 are capped (the heavy-tailed
configuration can ask for more frogs than fit in a machine integer; the cap
only matters for sites holding more than 4.6e18 frogs).

Each step records the number of sites whose frogs are awake, the number of
awake frogs, and the front along an axis (the largest x with x e_1 awake),
along the diagonal (the largest l1 norm of an awake site on the line
x_1 = x_2) and overall (the largest l1 norm of an awake site), each divided
by the time: Theorem 1.1 says the rescaled set converges to a convex shape A
inside the diamond D = {|x|_1 <= 1}.
"""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import FrogRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("dim", "frogs", "delta", "horizon", "report")
CAP = 2**62
MAX_SITES = 8_000_000


@numba.njit(cache=True)
def _seed(s: int) -> None:
    np.random.seed(s)  # noqa: NPY002 - numba kernels use the legacy global state


@numba.njit(cache=True)
def frog_steps(t0: int, t1: int, dim: int, w: int, sleep: NDArray[np.int64],
               active: NDArray[np.int64], new: NDArray[np.int64],
               woke: NDArray[np.int64], seed: int) -> None:
    """Advance from time t0 to t1.  Sites are indexed x_1 + side * x_2 + side^2 * x_3 with
    coordinates shifted by w; at time t only sites with |x|_1 <= t can hold awake frogs."""
    _seed(seed)
    side = 2 * w + 1
    stride = np.ones(3, np.int64)
    for k in range(1, 3):
        stride[k] = stride[k - 1] * side
    n_sites = active.size
    nd = 2 * dim
    for t in range(t0, t1):
        r = min(t, w - 1)
        lo = np.zeros(3, np.int64)
        hi = np.zeros(3, np.int64)
        for k in range(dim):
            lo[k] = w - r
            hi[k] = w + r
        for c in range(lo[2], hi[2] + 1):
            for b in range(lo[1], hi[1] + 1):
                for a in range(lo[0], hi[0] + 1):
                    i = a + b * stride[1] + c * stride[2]
                    m = active[i]
                    if m == 0:
                        continue
                    active[i] = 0
                    left = m
                    for j in range(nd):
                        if left == 0:
                            break
                        if j == nd - 1:
                            q = left
                        else:
                            q = np.random.binomial(left, 1.0 / (nd - j))  # noqa: NPY002
                        left -= q
                        if q == 0:
                            continue
                        k = j // 2
                        step = stride[k] if j % 2 == 0 else -stride[k]
                        nb = i + step
                        if 0 <= nb < n_sites:
                            new[nb] = min(new[nb] + q, CAP)
        # moved frogs land; they wake the sleepers on the sites they reach
        for c in range(lo[2] - (1 if dim > 2 else 0), hi[2] + (2 if dim > 2 else 1)):
            for b in range(lo[1] - (1 if dim > 1 else 0), hi[1] + (2 if dim > 1 else 1)):
                for a in range(lo[0] - 1, hi[0] + 2):
                    i = a + b * stride[1] + c * stride[2]
                    if i < 0 or i >= n_sites or new[i] == 0:
                        continue
                    m = new[i]
                    new[i] = 0
                    if sleep[i] > 0:
                        m = min(m + sleep[i], CAP)
                        sleep[i] = 0
                        woke[i] = t + 1
                    active[i] = min(active[i] + m, CAP)


def coords(dim: int, w: int) -> NDArray[np.int64]:
    """Coordinates (n_sites x 3) of the box sites, zero beyond ``dim``."""
    side = 2 * w + 1
    n = side**dim
    idx = np.arange(n)
    out = np.zeros((n, 3), np.int64)
    for k in range(dim):
        out[:, k] = (idx // side**k) % side - w
    return out


class FrogEngine(SteppedEngine):
    """Engine E9 for the frog model (see the module docstring)."""

    code = "E9"
    default_max_steps = 1_000_000
    time_label = "Steps"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: FrogRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, FrogRule)
        c = self._values(params, rule)
        if c["dim"] not in (1.0, 2.0, 3.0):
            raise ValueError(f"{spec.id}: the dimension must be 1, 2 or 3")
        if c["frogs"] != int(c["frogs"]) or not 1 <= c["frogs"] <= 1_000_000:
            raise ValueError(f"{spec.id}: frogs per site must be a whole number in "
                             "1..1,000,000")
        if not 0 < c["delta"] <= 10:
            raise ValueError(f"{spec.id}: the tail exponent delta must lie in (0, 10]")
        for k in ("horizon", "report"):
            if c[k] != int(c[k]) or c[k] < 1:
                raise ValueError(f"{spec.id}: {k} must be a positive whole number of steps")
        if (2 * c["horizon"] + 3) ** c["dim"] > MAX_SITES:
            raise ValueError(f"{spec.id}: the box of half-width horizon + 1 would hold more "
                             f"than {MAX_SITES:,} sites; shorten the run")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        c: dict[str, Any] = self._values(params, rule)
        dim, w = int(c["dim"]), int(c["horizon"]) + 1
        xyz = coords(dim, w)
        l1 = np.abs(xyz).sum(axis=1)
        axis = np.nonzero((xyz[:, 0] > 0) & (np.abs(xyz[:, 1:]).sum(axis=1) == 0))[0]
        diag = (np.nonzero((xyz[:, 0] > 0) & (xyz[:, 0] == xyz[:, 1])
                           & (np.abs(xyz[:, 2]) == 0))[0] if dim > 1 else axis)
        c.update(dim=dim, w=w, l1=l1, axis=axis, diag=diag, origin=int(np.nonzero(l1 == 0)[0][0]))
        return c

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("awake sites", "awake frogs", "axis front / t", "diagonal front / t",
                "farthest awake (l1) / t")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        n = c["l1"].size
        if state.compiled.rule.distribution == "constant":
            sleep = np.full(n, int(c["frogs"]), np.int64)
        else:  # eta = (2d)^K, P[K >= k] = k^-delta
            u = 1.0 - rng.random(n)
            kk = np.floor(u ** (-1.0 / c["delta"]))
            expo = kk * np.log(2 * c["dim"])
            sleep = np.where(expo < np.log(CAP), np.exp(np.minimum(expo, 43.0)), CAP)
            sleep = np.round(sleep).astype(np.int64)
        active = np.zeros(n, np.int64)
        o = c["origin"]
        active[o], sleep[o] = sleep[o], 0
        woke = np.full(n, -1, np.int64)
        woke[o] = 0
        state.data.update(t=0, sleep=sleep, active=active, new=np.zeros(n, np.int64),
                          woke=woke, rng=rng, eta_total_capped=int((sleep >= CAP).sum()))

    def _fronts(self, state: SteppedState) -> tuple[float, float, float]:
        c, d = state.compiled.data, state.data
        awake = d["woke"] >= 0
        l1 = c["l1"]
        ax = l1[c["axis"]][awake[c["axis"]]]
        dg = l1[c["diag"]][awake[c["diag"]]]
        return (float(ax.max()) if ax.size else 0.0, float(dg.max()) if dg.size else 0.0,
                float(l1[awake].max()))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        t = max(d["t"], 1)
        a, g, m = self._fronts(state)
        return [float((d["woke"] >= 0).sum()), float(d["active"].astype(float).sum()), a / t, g / t, m / t]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        t0 = d["t"]
        t1 = min(t0 + int(c["report"]), int(c["horizon"]))
        frog_steps(t0, t1, c["dim"], c["w"], d["sleep"], d["active"], d["new"], d["woke"],
                   int(d["rng"].integers(0, 2**31 - 1)))
        d["t"] = t1
        state.time = float(t1)
        return "absorbed" if t1 >= c["horizon"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        t = d["t"]
        awake = d["woke"] >= 0
        a, g, m = self._fronts(state)
        l1 = c["l1"]
        diamond = int((l1 <= t).sum())
        return {
            "steps": int(t),
            "awake_sites": int(awake.sum()),
            "awake_frogs": float(d["active"].astype(float).sum()),
            "axis_speed": a / t if t else float("nan"),
            "diagonal_speed": g / t if t else float("nan"),
            "max_speed": m / t if t else float("nan"),
            "outside_diamond": int((awake & (l1 > t)).sum()),
            "woken_before_distance": int((awake & (d["woke"] < l1)).sum()),
            "diamond_share": float(awake.sum() / diamond) if diamond else float("nan"),
            "capped_sites": d["eta_total_capped"],
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
