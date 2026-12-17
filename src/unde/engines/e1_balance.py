"""Engine E1, social balance: signed links that flip to remove imbalanced
triangles (Antal, Krapivsky, Redner 2005).

Executes :class:`~unde.spec.TriadBalanceRule` on an undirected, unweighted
:class:`~unde.substrates.static.StaticGraph`.  Links carry +1 (friendly) or
-1 (hostile); a triangle with k hostile links is of type k, and types 1 and
3 are imbalanced.

* local triad dynamics (LTD): an event picks a triangle at random; type 1
  goes to type 0 with probability p (its hostile link turns friendly) and to
  type 2 otherwise (one of its friendly links, picked at random, turns
  hostile); type 3 goes to type 2 (one of its links, picked at random, turns
  friendly);
* constrained triad dynamics (CTD): an event picks a link at random and
  flips it if that lowers the number of imbalanced triangles, with
  probability 1/2 if the number is unchanged, never if it rises.

One engine step is one unit of time, L events.  The run ends when no
imbalanced triangle is left, or in CTD when a state is jammed (imbalanced
triangles remain but every flip would add more).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, TriadBalanceRule
from .base import BatchOutput, Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState


def triangles(graph: Any) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64],
                                   NDArray[np.int64], NDArray[np.int64]]:
    """Links (pairs u < v), the triangles as triples of link indices, and for
    every link the triangles that contain it (CSR: pointer, triangle ids)."""
    n = int(graph.n_nodes)
    indptr, indices = np.asarray(graph.indptr), np.asarray(graph.indices)
    nbrs = [set(indices[indptr[u]:indptr[u + 1]].tolist()) - {u} for u in range(n)]
    links = sorted({(min(u, v), max(u, v)) for u in range(n) for v in nbrs[u]})
    index = {e: i for i, e in enumerate(links)}
    tri: list[tuple[int, int, int]] = []
    for (u, v), _ in index.items():
        for w in nbrs[u] & nbrs[v]:
            if w > v:
                tri.append((index[(u, v)], index[(u, w)], index[(v, w)]))
    tri_arr = np.array(tri, np.int64).reshape(-1, 3)
    count = np.zeros(len(links) + 1, np.int64)
    for t in tri_arr:
        for e in t:
            count[e + 1] += 1
    ptr = np.cumsum(count)
    fill = ptr[:-1].copy()
    member = np.zeros(int(ptr[-1]), np.int64)
    for k, t in enumerate(tri_arr):
        for e in t:
            member[fill[e]] = k
            fill[e] += 1
    return np.array(links, np.int64).reshape(-1, 2), tri_arr, ptr, member, np.asarray(count[1:])


@njit(cache=True)
def _init_counts(sign, tri, tri_neg, nk):  # type: ignore[no-untyped-def]
    nk[:] = 0
    for k in range(tri.shape[0]):
        c = 0
        for j in range(3):
            if sign[tri[k, j]] < 0:
                c += 1
        tri_neg[k] = c
        nk[c] += 1


@njit(cache=True)
def _flip(e, sign, ptr, member, tri_neg, nk):  # type: ignore[no-untyped-def]
    d = 1 if sign[e] > 0 else -1  # change of each triangle's hostile count
    sign[e] = -sign[e]
    for j in range(ptr[e], ptr[e + 1]):
        k = member[j]
        nk[tri_neg[k]] -= 1
        tri_neg[k] += d
        nk[tri_neg[k]] += 1


@njit(cache=True)
def _delta(e, ptr, member, tri_neg):  # type: ignore[no-untyped-def]
    """Change of the number of imbalanced triangles if link e flipped."""
    s = 0
    for j in range(ptr[e], ptr[e + 1]):
        if tri_neg[member[j]] % 2 == 1:
            s -= 1
        else:
            s += 1
    return s


@njit(cache=True)
def _jammed(n_links, ptr, member, tri_neg):  # type: ignore[no-untyped-def]
    for e in range(n_links):
        if _delta(e, ptr, member, tri_neg) <= 0:
            return False
    return True


@njit(cache=True)
def run_events(n_events, local, p, sign, tri, ptr, member, tri_neg, nk, rng):  # type: ignore[no-untyped-def]
    """Do up to ``n_events`` events.  Returns (events done, ended); ended is 1
    when balance is reached and 2 when a constrained run is jammed."""
    n_links = sign.shape[0]
    n_tri = tri.shape[0]
    if nk[1] + nk[3] == 0:
        return 0, 1
    for done in range(n_events):
        if local:
            k = randint(rng, n_tri)
            c = tri_neg[k]
            if c == 1:
                if uniform(rng) < p:
                    for j in range(3):
                        if sign[tri[k, j]] < 0:
                            _flip(tri[k, j], sign, ptr, member, tri_neg, nk)
                            break
                else:
                    pick = randint(rng, 2)
                    for j in range(3):
                        if sign[tri[k, j]] > 0:
                            if pick == 0:
                                _flip(tri[k, j], sign, ptr, member, tri_neg, nk)
                                break
                            pick -= 1
            elif c == 3:
                _flip(tri[k, randint(rng, 3)], sign, ptr, member, tri_neg, nk)
        else:
            e = randint(rng, n_links)
            d = _delta(e, ptr, member, tri_neg)
            if d < 0 or (d == 0 and uniform(rng) < 0.5):
                _flip(e, sign, ptr, member, tri_neg, nk)
        if nk[1] + nk[3] == 0:
            return done + 1, 1
    if not local and _jammed(n_links, ptr, member, tri_neg):
        return n_events, 2
    return n_events, 0


@njit(cache=True)
def _start(sign, rho0, rng):  # type: ignore[no-untyped-def]
    for e in range(sign.shape[0]):
        sign[e] = 1 if uniform(rng) < rho0 else -1


@njit(cache=True, parallel=True)
def _batch(seeds, limit, local, p, rho0, n_links, tri, ptr, member):  # type: ignore[no-untyped-def]
    n_real = seeds.shape[0]
    rho = np.zeros(n_real)
    time = np.zeros(n_real)
    left = np.zeros(n_real, np.int64)
    ended = np.zeros(n_real, np.int64)
    for r in prange(n_real):
        rng = seed_state(seeds[r])
        sign = np.zeros(n_links, np.int8)
        _start(sign, rho0, rng)
        tri_neg = np.zeros(tri.shape[0], np.int64)
        nk = np.zeros(4, np.int64)
        _init_counts(sign, tri, tri_neg, nk)
        events = 0
        how = 0
        for _ in range(limit):
            done, how = run_events(n_links, local, p, sign, tri, ptr, member, tri_neg, nk, rng)
            events += done
            if how != 0:
                break
        pos = 0
        for e in range(n_links):
            if sign[e] > 0:
                pos += 1
        rho[r] = pos / n_links
        time[r] = events / n_links
        left[r] = nk[1] + nk[3]
        ended[r] = how
    return rho, time, left, ended


class TriadBalanceEngine(SteppedEngine):
    """Engine E1 for social balance (see the module docstring)."""

    code = "E1"
    default_max_steps = 1_000
    time_label = "Time"
    substrate_kinds = ("static",)
    init_modes = ()

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TriadBalanceRule)
        for name in (rule.friendly_param, rule.initial_param):
            if not 0.0 <= float(params[name]) <= 1.0:
                raise ValueError(f"{spec.id}: {name} must be a probability")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, TriadBalanceRule)
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights")
        links, tri, ptr, member, _ = triangles(graph)
        if tri.shape[0] == 0:
            raise ValueError(f"{spec.id}: the network has no triangles, so there is no triad to balance")
        return {"local": rule.dynamics == "local", "p": float(params[rule.friendly_param]),
                "rho0": float(params[rule.initial_param]), "links": links, "tri": tri, "ptr": ptr,
                "member": member}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("friendly link density", "type 0 triangles", "type 1 triangles", "type 2 triangles",
                "type 3 triangles", "imbalanced triangles")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = seed_state(np.uint64(state.seed))
        sign = np.zeros(c["links"].shape[0], np.int8)
        _start(sign, c["rho0"], rng)
        tri_neg = np.zeros(c["tri"].shape[0], np.int64)
        nk = np.zeros(4, np.int64)
        _init_counts(sign, c["tri"], tri_neg, nk)
        state.data.update(rng=rng, sign=sign, initial=sign.copy(), tri_neg=tri_neg, nk=nk, events=0,
                          ended=0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        nk = d["nk"]
        total = float(nk.sum())
        return [float(np.mean(d["sign"] > 0)), *(float(x) / total for x in nk), float(nk[1] + nk[3])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        n_links = d["sign"].shape[0]
        done, how = run_events(n_links, c["local"], c["p"], d["sign"], c["tri"], c["ptr"], c["member"],
                               d["tri_neg"], d["nk"], d["rng"])
        d["events"] += int(done)
        d["ended"] = int(how)
        state.time = d["events"] / n_links
        return "absorbed" if how != 0 else None

    def _balanced_groups(self, state: SteppedState) -> NDArray[np.int64]:
        """Node groups of a balanced state: nodes joined by friendly links are
        in one group (-1 where the state is not balanced)."""
        import scipy.sparse as sp
        import scipy.sparse.csgraph as csgraph

        c, d = state.compiled.data, state.data
        n = state.compiled.graph.n_nodes
        if d["nk"][1] + d["nk"][3] != 0:
            return np.full(n, -1, np.int64)
        friendly = c["links"][d["sign"] > 0]
        m = sp.coo_matrix((np.ones(len(friendly)), (friendly[:, 0], friendly[:, 1])), shape=(n, n))
        _, labels = csgraph.connected_components(m, directed=False)
        return np.asarray(labels, np.int64)

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        n_links = d["sign"].shape[0]
        return {"links": int(n_links), "triangles": int(state.compiled.data["tri"].shape[0]),
                "final_friendly_density": float(np.mean(d["sign"] > 0)),
                "imbalanced_left": int(d["nk"][1] + d["nk"][3]),
                "paradise": int(bool(np.all(d["sign"] > 0))),
                "jammed": int(d["ended"] == 2), "time": float(state.time)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"friendly_group": self._balanced_groups(state)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        return {"link_u": c["links"][:, 0].copy(), "link_v": c["links"][:, 1].copy(),
                "initial_sign": d["initial"].astype(np.int64), "final_sign": d["sign"].astype(np.int64)}

    def run_batch(self, compiled: Compiled, init: InitSpec, seeds: NDArray[np.uint64], stop: StopSpec,
                  *, n_grid: int = 0, keep_series: bool = False,
                  keep_node_times: bool = False) -> BatchOutput:
        if keep_series or keep_node_times:
            raise ValueError(f"engine {self.code} ensembles return scalars only; "
                             "run single realisations for series and node data")
        c = compiled.data
        limit = self.default_max_steps if stop.max_steps is None else int(stop.max_steps)
        if stop.max_time is not None:
            limit = min(limit, int(np.ceil(stop.max_time)))
        n_links = int(c["links"].shape[0])
        rho, time, left, ended = _batch(np.asarray(seeds, np.uint64), limit, c["local"], c["p"],
                                        c["rho0"], n_links, c["tri"], c["ptr"], c["member"])
        cut = 1 if stop.max_time is not None and limit < (
            self.default_max_steps if stop.max_steps is None else int(stop.max_steps)) else 2
        reason = np.where(ended != 0, 0, cut).astype(np.int64)
        return BatchOutput(
            scalars={"links": np.full(rho.size, n_links, np.int64), "final_friendly_density": rho,
                     "imbalanced_left": left, "paradise": (rho == 1.0).astype(np.int64),
                     "jammed": (ended == 2).astype(np.int64), "time": time},
            stop_reason=reason)
