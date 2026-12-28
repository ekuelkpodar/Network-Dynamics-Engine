"""Engine E13, the vertex model of an epithelium (R. Farhadifar, J.-C. Röper,
B. Aigouy, S. Eaton and F. Jülicher, 'The influence of cell mechanics,
cell-cell interactions, and proliferation on epithelial packing', Curr. Biol.
17 (2007) 2095-2104, Box 1 and Supplemental Experimental Procedures).

Executes :class:`~unde.spec.VertexModelRule`.  The apical surface of a
sheet of cells is a network of polygons in a periodic box.  The network
sits at a local minimum of

    E = sum_cells K/2 (A_a - A0_a)^2 + sum_bonds Lambda l_ij + sum_cells Gamma/2 L_a^2,

area elasticity, line tension of the cell-cell junctions and contractility
of each cell's perimeter (Box 1).  With one line tension for every bond the
middle sum is Lambda/2 times the sum of the cell perimeters.  Units are set
by K = 1 and A0 = 1, so Lambda and Gamma are the source's normalised
parameters Lambda/(K A0^(3/2)) and Gamma/(K A0).

Relaxation: the vertex positions (as fractions of the box) and the two box
sides are varied together (the source relaxes the box too) by L-BFGS, a
quasi-Newton relative of the source's conjugate gradients, until the energy
stops changing.  After each relaxation every bond shorter than
``t1_length`` is replaced by a perpendicular one (T1 process, Fig. S1A) and
every triangular cell smaller than ``t2_area`` is removed by merging its
three vertices (T2 process, Fig. S1B); the network is then relaxed again.

Proliferation (Results): a cell is picked at random, its preferred area is
doubled in ``growth_steps`` equal steps with relaxation after each, it is
cut through the mean of its vertices along a random direction, both
daughters return to the preferred area A0 = 1, and the network is relaxed.
One engine step is one division.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray
from scipy.optimize import minimize

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, VertexModelRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("tension", "contractility", "start_side", "divisions", "growth_steps", "t1_length",
         "t2_area", "tolerance")

#: perimeter of a regular hexagon of unit area, sqrt(8 sqrt 3)
HEX_PERIMETER = math.sqrt(8 * math.sqrt(3))
#: length of the bond a T1 process creates, as a multiple of the T1 threshold
T1_NEW_LENGTH = 1.5


@njit(cache=True)
def _energy_grad(z: NDArray[np.float64], flat: NDArray[np.int64], start: NDArray[np.int64],
                 a0: NDArray[np.float64], lam: float, gam: float
                 ) -> tuple[float, NDArray[np.float64]]:
    nv = (z.size - 2) // 2
    lx, ly = z[-2], z[-1]
    grad = np.zeros_like(z)
    energy = 0.0
    ncell = start.size - 1
    for c in range(ncell):
        lo, hi = start[c], start[c + 1]
        m = hi - lo
        ux = np.empty(m)
        uy = np.empty(m)
        v0 = flat[lo]
        ux[0], uy[0] = z[2 * v0], z[2 * v0 + 1]
        for k in range(1, m):
            v, w = flat[lo + k], flat[lo + k - 1]
            dx = z[2 * v] - z[2 * w]
            dy = z[2 * v + 1] - z[2 * w + 1]
            dx -= np.round(dx)
            dy -= np.round(dy)
            ux[k], uy[k] = ux[k - 1] + dx, uy[k - 1] + dy
        x = ux * lx
        y = uy * ly
        area = 0.0
        per = 0.0
        for k in range(m):
            k1 = (k + 1) % m
            area += x[k] * y[k1] - x[k1] * y[k]
            per += math.hypot(x[k1] - x[k], y[k1] - y[k])
        area *= 0.5
        da = area - a0[c]
        energy += 0.5 * da * da + 0.5 * gam * per * per + 0.5 * lam * per
        dper = gam * per + 0.5 * lam
        for k in range(m):
            kp, kn = (k - 1) % m, (k + 1) % m
            gx = da * 0.5 * (y[kn] - y[kp])
            gy = da * 0.5 * (x[kp] - x[kn])
            lp = math.hypot(x[k] - x[kp], y[k] - y[kp])
            ln = math.hypot(x[kn] - x[k], y[kn] - y[k])
            if lp > 0:
                gx += dper * (x[k] - x[kp]) / lp
                gy += dper * (y[k] - y[kp]) / lp
            if ln > 0:
                gx -= dper * (x[kn] - x[k]) / ln
                gy -= dper * (y[kn] - y[k]) / ln
            v = flat[lo + k]
            grad[2 * v] += gx * lx
            grad[2 * v + 1] += gy * ly
            grad[2 * nv] += gx * ux[k]
            grad[2 * nv + 1] += gy * uy[k]
    return energy, grad


class Network:
    """A periodic polygon network: fractional vertex positions, box sides, cells as CCW vertex lists."""

    def __init__(self, s: NDArray[np.float64], box: NDArray[np.float64], cells: list[list[int]],
                 a0: list[float]) -> None:
        self.s, self.box, self.cells, self.a0 = s, box, cells, a0
        self.t1 = 0
        self.t2 = 0

    # ---- geometry ---------------------------------------------------------
    def polygon(self, c: int) -> NDArray[np.float64]:
        """Unwrapped coordinates of cell c's vertices (first vertex in the box)."""
        idx = self.cells[c]
        u = self.s[idx].copy()
        d = np.diff(u, axis=0)
        d -= np.round(d)
        u[1:] = u[0] + np.cumsum(d, axis=0)
        return np.asarray(u * self.box, dtype=np.float64)

    def areas(self) -> NDArray[np.float64]:
        out = np.empty(len(self.cells))
        for c in range(len(self.cells)):
            p = self.polygon(c)
            out[c] = 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
        return out

    def perimeters(self) -> NDArray[np.float64]:
        out = np.empty(len(self.cells))
        for c in range(len(self.cells)):
            p = self.polygon(c)
            out[c] = float(np.sum(np.hypot(*(np.roll(p, -1, axis=0) - p).T)))
        return out

    def sides(self) -> NDArray[np.int64]:
        return np.array([len(c) for c in self.cells], dtype=np.int64)

    def flat(self) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        start = np.zeros(len(self.cells) + 1, np.int64)
        start[1:] = np.cumsum([len(c) for c in self.cells])
        return np.concatenate([np.asarray(c, np.int64) for c in self.cells]), start

    def energy(self, lam: float, gam: float) -> float:
        flat, start = self.flat()
        z = np.concatenate([self.s.ravel(), self.box])
        return float(_energy_grad(z, flat, start, np.asarray(self.a0), lam, gam)[0])

    # ---- relaxation -------------------------------------------------------
    def relax(self, lam: float, gam: float, tol: float) -> None:
        flat, start = self.flat()
        a0 = np.asarray(self.a0, dtype=np.float64)
        z0 = np.concatenate([self.s.ravel(), self.box])
        bounds = [(None, None)] * (z0.size - 2) + [(1e-3, None), (1e-3, None)]
        res = minimize(_energy_grad, z0, args=(flat, start, a0, lam, gam), jac=True,
                       method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 20000, "ftol": tol, "gtol": 1e-10})
        z = res.x
        self.s = np.mod(z[:-2].reshape(-1, 2), 1.0)
        self.box = z[-2:].copy()

    def _edges(self) -> dict[tuple[int, int], int]:
        """Directed edge (i, j) -> the cell that runs i then j."""
        out: dict[tuple[int, int], int] = {}
        for c, vs in enumerate(self.cells):
            for k in range(len(vs)):
                out[(vs[k], vs[(k + 1) % len(vs)])] = c
        return out

    def _length(self, i: int, j: int) -> float:
        d = self.s[j] - self.s[i]
        d -= np.round(d)
        return float(np.hypot(*(d * self.box)))

    def t1_pass(self, lmin: float) -> int:
        """Replace every bond shorter than lmin by a perpendicular one; returns how many."""
        done = 0
        edges = self._edges()
        for (i, j), a in list(edges.items()):
            if (j, i) not in edges or i > j:
                continue
            edges = self._edges()
            if (i, j) not in edges or (j, i) not in edges:
                continue
            if self._length(i, j) >= lmin:
                continue
            a, b = edges[(i, j)], edges[(j, i)]
            ca, cb = self.cells[a], self.cells[b]
            if len(ca) <= 3 or len(cb) <= 3:
                continue
            ka = ca.index(i)
            p, r = ca[ka - 1], ca[(ka + 2) % len(ca)]
            kb = cb.index(j)
            s_, q = cb[kb - 1], cb[(kb + 2) % len(cb)]
            c_ = edges.get((q, i))
            d_ = edges.get((r, j))
            if c_ is None or d_ is None or c_ in (a, b) or d_ in (a, b) or c_ == d_:
                continue
            cc, cd = self.cells[c_], self.cells[d_]
            # A loses j, B loses i, C gets j between q and i, D gets i between r and j
            ca.remove(j)
            cb.remove(i)
            cc.insert(cc.index(i), j)
            cd.insert(cd.index(j), i)
            # new perpendicular bond, i on A's side
            d = self.s[j] - self.s[i]
            d -= np.round(d)
            mid = self.s[i] + d / 2
            vec = d * self.box
            perp = np.array([-vec[1], vec[0]])
            perp /= max(np.hypot(*perp), 1e-12)
            pa = self.polygon(a).mean(axis=0) / self.box
            toward = pa - mid
            toward -= np.round(toward)
            if np.dot(toward * self.box, perp) < 0:
                perp = -perp
            half = T1_NEW_LENGTH * lmin / 2 * perp / self.box
            self.s[i] = np.mod(mid + half, 1.0)
            self.s[j] = np.mod(mid - half, 1.0)
            del p, s_
            done += 1
        self.t1 += done
        return done

    def t2_pass(self, amin: float) -> int:
        """Remove every triangular cell smaller than amin by merging its vertices."""
        done = 0
        while True:
            areas = self.areas()
            tri = [c for c, vs in enumerate(self.cells) if len(vs) == 3 and areas[c] < amin]
            if not tri:
                break
            c = tri[0]
            v1, v2, v3 = self.cells[c]
            centre = self.polygon(c).mean(axis=0) / self.box
            self.s[v1] = np.mod(centre, 1.0)
            del self.cells[c], self.a0[c]
            for vs in self.cells:
                new = [v1 if v in (v2, v3) else v for v in vs]
                out = [v for k, v in enumerate(new) if v != new[k - 1]]
                vs[:] = out if out else new[:1]
            # a neighbour that shared two sides with the triangle can fall below three corners;
            # such a sliver has no area, so it goes too and its two neighbours share the bond
            for k in range(len(self.cells) - 1, -1, -1):
                if len(self.cells[k]) < 3:
                    del self.cells[k], self.a0[k]
            done += 1
        self.t2 += done
        if done:
            self._compact()
        return done

    def _compact(self) -> None:
        used = sorted({v for vs in self.cells for v in vs})
        remap = {v: k for k, v in enumerate(used)}
        self.s = self.s[used]
        self.cells = [[remap[v] for v in vs] for vs in self.cells]

    def settle(self, lam: float, gam: float, tol: float, lmin: float, amin: float) -> None:
        """Relax, then apply T1 and T2 processes and relax again until none is needed."""
        for _ in range(50):
            self.relax(lam, gam, tol)
            if self.t1_pass(lmin) + self.t2_pass(amin) == 0:
                return
        # in the soft region T1 processes can flip a bond back and forth; end on a relaxed state
        self.relax(lam, gam, tol)

    # ---- division ---------------------------------------------------------
    def divide(self, c: int, angle: float) -> None:
        """Cut cell c through the mean of its vertices along direction ``angle``."""
        vs = self.cells[c]
        p = self.polygon(c)
        centre = p.mean(axis=0)
        n = np.array([-math.sin(angle), math.cos(angle)])
        side = (p - centre) @ n
        m = len(vs)
        cuts = []
        for k in range(m):
            k1 = (k + 1) % m
            if (side[k] >= 0) != (side[k1] >= 0):
                t = side[k] / (side[k] - side[k1])
                cuts.append((k, p[k] + t * (p[k1] - p[k])))
        if len(cuts) != 2:
            return
        edges = self._edges()
        new_ids = []
        for k, point in cuts:
            i, j = vs[k], vs[(k + 1) % m]
            nid = self.s.shape[0]
            self.s = np.vstack([self.s, np.mod(point / self.box, 1.0)])
            new_ids.append(nid)
            other = edges.get((j, i))
            if other is not None:
                ov = self.cells[other]
                ov.insert(ov.index(i), nid)
        (k1, _), (k2, _) = cuts
        a_, b_ = new_ids
        first = [a_] + [vs[(k1 + 1 + t) % m] for t in range((k2 - k1) % m)] + [b_]
        second = [b_] + [vs[(k2 + 1 + t) % m] for t in range((k1 - k2) % m)] + [a_]
        self.cells[c] = first
        self.cells.append(second)
        self.a0[c] = 1.0
        self.a0.append(1.0)


def hexagonal_network(side: int) -> Network:
    """A regular honeycomb of side x side cells of unit area in a periodic box (side even)."""
    a = math.sqrt(2 / (3 * math.sqrt(3)))          # hexagon edge for unit area
    w, h = math.sqrt(3) * a, 1.5 * a                # column and row spacing
    lx, ly = side * w, side * h
    verts: dict[tuple[int, int], int] = {}
    pos: list[tuple[float, float]] = []

    def vid(x: float, y: float) -> int:
        fx, fy = (x / lx) % 1.0, (y / ly) % 1.0
        key = (round(fx * 1e6) % 1_000_000, round(fy * 1e6) % 1_000_000)
        if key not in verts:
            verts[key] = len(pos)
            pos.append((fx, fy))
        return verts[key]

    cells: list[list[int]] = []
    for r in range(side):
        for q in range(side):
            cx = (q + 0.5 * (r % 2)) * w
            cy = r * h
            ring = [vid(cx + a * math.cos(math.pi / 6 + k * math.pi / 3),
                        cy + a * math.sin(math.pi / 6 + k * math.pi / 3)) for k in range(6)]
            cells.append(ring)
    return Network(np.array(pos), np.array([lx, ly]), cells, [1.0] * len(cells))


class VertexModelEngine(SteppedEngine):
    """Engine E13 for the epithelial vertex model (see the module docstring)."""

    code = "E13"
    default_max_steps = 1_000_000
    time_label = "Divisions"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: VertexModelRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, VertexModelRule)
        v = self._values(params, rule)
        for name in ("start_side", "divisions", "growth_steps"):
            if v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number")
        if v["start_side"] < 2 or int(v["start_side"]) % 2:
            raise ValueError(f"{spec.id}: the starting honeycomb needs an even side of at least 2")
        if v["contractility"] < 0:
            raise ValueError(f"{spec.id}: contractility must be non-negative")
        if v["t1_length"] <= 0 or v["t2_area"] <= 0 or v["tolerance"] <= 0:
            raise ValueError(f"{spec.id}: thresholds and tolerance must be positive")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return self._values(params, rule)

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("cells", "energy per cell", "share of hexagons", "T1 processes", "T2 processes")

    def _settle(self, state: SteppedState) -> None:
        c = state.compiled.data
        state.data["net"].settle(c["tension"], c["contractility"], c["tolerance"], c["t1_length"],
                                 c["t2_area"])

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        net = hexagonal_network(int(c["start_side"]))
        state.data.update(net=net, rng=generator(state.seed), done=0)
        self._settle(state)

    def _row(self, state: SteppedState) -> list[float]:
        c = state.compiled.data
        net: Network = state.data["net"]
        n = net.sides()
        return [float(len(net.cells)), net.energy(c["tension"], c["contractility"]) / len(net.cells),
                float(np.mean(n == 6)), float(net.t1), float(net.t2)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if d["done"] >= int(c["divisions"]):
            return "absorbed"
        net: Network = d["net"]
        rng: np.random.Generator = d["rng"]
        cell = int(rng.integers(len(net.cells)))
        steps = int(c["growth_steps"])
        for k in range(1, steps + 1):
            net.a0[cell] = 1.0 + k / steps
            net.relax(c["tension"], c["contractility"], c["tolerance"])
        net.divide(cell, float(rng.uniform(0, math.pi)))
        self._settle(state)
        d["done"] += 1
        state.time = float(d["done"])
        return "absorbed" if d["done"] >= int(c["divisions"]) else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c = state.compiled.data
        net: Network = state.data["net"]
        n = net.sides()
        areas = net.areas()
        out: dict[str, Any] = {"cells": len(net.cells), "divisions": state.data["done"],
                               "mean_sides": float(n.mean()),
                               "energy_per_cell": net.energy(c["tension"], c["contractility"]) / len(net.cells),
                               "t1": net.t1, "t2": net.t2, "mean_area": float(areas.mean()),
                               "box_area": float(net.box.prod())}
        for k in range(3, 10):
            out[f"share_{k}"] = float(np.mean(n == k)) if k < 9 else float(np.mean(n >= 9))
        # share_9 counts cells with 9 or more sides
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        net: Network = state.data["net"]
        return {"sides": net.sides(), "area": net.areas(), "perimeter": net.perimeters()}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        net: Network = state.data["net"]
        return {"vertices": net.s * net.box, "box": net.box.copy()}
