"""Engine E9, hot-potato (deflection) routing with handover-number learning
(P. Baran, 'On distributed communications networks', RAND P-2626, 1962,
pp. 27-37; the same text as IEEE Trans. Commun. Syst. 12 (1964) 1-9).

Executes :class:`~unde.spec.DeflectionRoutingRule`.  The network is Baran's
distributed array: ``size`` x ``size`` stations on a square grid, joined to
their horizontal and vertical neighbours (redundancy level 2), plus one
diagonal (level 3, the network of Fig. 12) or both diagonals (level 4, the
eight links of the handover table of Fig. 11).  Every link carries one
message block per time slot in each direction.

Each message block carries its "to" and "from" stations and a handover
number, set to zero when it enters the network and raised by one every time
it is passed on (p. 30).  Every station keeps a handover table with a row
for each station and a column for each of its links (p. 31, Fig. 11).  When
a block from station s arrives over link l with handover number h, the entry
(s, l) is updated: under perfect learning it becomes min(entry, h) (p. 33);
under learning with forgetting the entry moves a fraction ``k_up`` of the way
to h when h is larger and a fraction ``k_down`` when h is smaller (p. 36,
the two "learning constants").  All tables start blank (p. 34, the
worst-case start), and a blank entry counts as larger than any number.

To send a block to station d a station reads row d and picks the free link
with the lowest entry; if the preferred link is busy it does not wait but
takes the next best free link (p. 33): the station holds no transit storage
and tosses every block on at once (the hot potato, p. 29).  Links with equal
entries, including the all-blank row of a station not yet learned, are
broken by the tie rule: at random, or always the first in a fixed order
(east, west, north, south, then the diagonals).  Blocks waiting at one
station are served in random order.  Because a station has as many outgoing
links as incoming ones, transit blocks always find a link; new local traffic
enters only through a link left free, and otherwise waits in the user's
input store, so busy spots restrain local input (p. 34, the "choking" of
input).  Every station generates new blocks as a Poisson stream addressed
to a station chosen uniformly from the others.

``load`` is the offered load as a fraction of link capacity: the rate per
station is load x (mean links per station) / (mean shortest path), so that
shortest-path routing would keep the links busy that fraction of the time
(p. 34 speaks of "network loadings on the order of 50 per cent of link
capacity").  A fraction ``cut`` of the links can be destroyed at slot
``cut_at`` (p. 35), and at slot ``move_at`` the stations in two opposite
corners trade places, the user moving to a new location of p. 37 and Fig.
12: perfect learning never forgets the old place, forgetting re-learns the
new one from ordinary traffic.  Blocks whose handover
number reaches ``max_hops`` (zero means no limit) are discarded and counted
as lost.

Each step runs ``report`` slots and records the blocks delivered in that
window, their mean path length, the mean shortest path length of the same
blocks, the link utilisation and the blocks waiting at the inputs.
"""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import DeflectionRoutingRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("size", "redundancy", "load", "k_up", "k_down", "cut", "cut_at", "move_at",
         "max_hops", "slots", "warmup", "report")
# link directions: E, W, N, S, NE, SW, NW, SE
DX = np.array([1, -1, 0, 0, 1, -1, -1, 1], np.int64)
DY = np.array([0, 0, 1, -1, 1, -1, 1, -1], np.int64)
REV = np.array([1, 0, 3, 2, 5, 4, 7, 6], np.int64)
SLOT_SECONDS = 1024 / 1.5e6
QCAP = 4096  # blocks waiting at one station's input
# accumulator slots
DELIVERED, HOPS, SHORT, DELAY, INJECTED, WAIT, USES, LOST, GENERATED = range(9)


def grid(size: int, redundancy: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Neighbour table (N x 8, -1 where there is no link) and the shortest-path distances."""
    n = size * size
    ndir = {2: 4, 3: 6, 4: 8}[redundancy]
    nbr = np.full((n, 8), -1, np.int64)
    for v in range(n):
        x, y = v % size, v // size
        for k in range(ndir):
            xx, yy = x + DX[k], y + DY[k]
            if 0 <= xx < size and 0 <= yy < size:
                nbr[v, k] = yy * size + xx
    return nbr, bfs_all(nbr)


@numba.njit(cache=True)
def bfs_all(nbr: NDArray[np.int64]) -> NDArray[np.int64]:
    """Hop distances between all pairs (-1 if unreachable)."""
    n = nbr.shape[0]
    dist = np.full((n, n), -1, np.int64)
    q = np.empty(n, np.int64)
    for s in range(n):
        dist[s, s] = 0
        q[0] = s
        h, t = 0, 1
        while h < t:
            u = q[h]
            h += 1
            for k in range(8):
                w = nbr[u, k]
                if w >= 0 and dist[s, w] < 0:
                    dist[s, w] = dist[s, u] + 1
                    q[t] = w
                    t += 1
    return dist


@numba.njit(cache=True)
def _choose(table: NDArray[np.float64], v: int, d: int, free: NDArray[np.bool_],
            random_ties: bool) -> int:
    best = np.inf
    nb = 0
    pick = -1
    for k in range(8):
        if not free[k]:
            continue
        e = table[v, d, k]
        if pick < 0 or e < best:
            best = e
            pick = k
            nb = 1
        elif e == best and random_ties:
            nb += 1
            if np.random.random() * nb < 1.0:  # noqa: NPY002 - reservoir pick among ties
                pick = k
    return pick


@numba.njit(cache=True)
def advance(t0: int, t1: int, nbr: NDArray[np.int64], alive: NDArray[np.bool_],
            dist: NDArray[np.int64], addr_at: NDArray[np.int64], pos_of: NDArray[np.int64],
            table: NDArray[np.float64], perfect: bool,
            k_up: float, k_down: float, random_ties: bool, rate: float, max_hops: int,
            warmup: int, inbox: NDArray[np.int64], qdst: NDArray[np.int64],
            qborn: NDArray[np.int64], qhead: NDArray[np.int64], qtail: NDArray[np.int64],
            acc: NDArray[np.float64], seed: int) -> bool:
    """Run slots t0..t1-1.  ``inbox`` is (2, N, 8, 4): blocks (src, dst, hops, born) arriving
    at each place over each link, for this slot and the next; src = -1 marks an empty
    place.  Blocks and handover-table rows carry station addresses; ``addr_at`` gives the
    station at each place and ``pos_of`` the place of each station.  Returns True if an
    input store overflowed."""
    np.random.seed(seed)  # noqa: NPY002 - numba kernels use the legacy global state
    n = nbr.shape[0]
    free = np.zeros(8, np.bool_)
    tsrc = np.empty(8, np.int64)
    tdst = np.empty(8, np.int64)
    thop = np.empty(8, np.int64)
    tborn = np.empty(8, np.int64)
    for t in range(t0, t1):
        cur = t % 2
        nxt = 1 - cur
        counting = t >= warmup
        # new traffic from the users
        if rate > 0:
            for v in range(n):
                m = np.random.poisson(rate)  # noqa: NPY002
                for _ in range(m):
                    if qtail[v] - qhead[v] >= QCAP:
                        return True
                    d = np.random.randint(0, n - 1)  # noqa: NPY002
                    if d >= addr_at[v]:
                        d += 1
                    qdst[v, qtail[v] % QCAP] = d
                    qborn[v, qtail[v] % QCAP] = t
                    qtail[v] += 1
                    if counting:
                        acc[GENERATED] += 1.0
        for v in range(n):
            nt = 0
            for k in range(8):
                if inbox[cur, v, k, 0] < 0:
                    continue
                s = inbox[cur, v, k, 0]
                d = inbox[cur, v, k, 1]
                h = inbox[cur, v, k, 2]
                b = inbox[cur, v, k, 3]
                inbox[cur, v, k, 0] = -1
                # learn from the handover number of the block that came in over link k
                e = table[v, s, k]
                if perfect or e == np.inf:
                    if h < e:
                        table[v, s, k] = h
                else:
                    diff = h - e
                    table[v, s, k] = e + (k_up if diff > 0 else k_down) * diff
                if d == addr_at[v]:
                    if counting and b >= warmup:
                        acc[DELIVERED] += 1.0
                        acc[HOPS] += h
                        acc[SHORT] += dist[pos_of[s], v]
                        acc[DELAY] += t - b
                    continue
                if max_hops > 0 and h >= max_hops:
                    if counting:
                        acc[LOST] += 1.0
                    continue
                tsrc[nt] = s
                tdst[nt] = d
                thop[nt] = h
                tborn[nt] = b
                nt += 1
            nfree = 0
            for k in range(8):
                free[k] = nbr[v, k] >= 0 and alive[v, k]
                if free[k]:
                    nfree += 1
            # transit blocks in random order, each on the best free link
            for i in range(nt - 1, 0, -1):
                j = np.random.randint(0, i + 1)  # noqa: NPY002
                tsrc[i], tsrc[j] = tsrc[j], tsrc[i]
                tdst[i], tdst[j] = tdst[j], tdst[i]
                thop[i], thop[j] = thop[j], thop[i]
                tborn[i], tborn[j] = tborn[j], tborn[i]
            for i in range(nt):
                k = _choose(table, v, tdst[i], free, random_ties)
                if k < 0:  # cannot happen: as many links out as in
                    if counting:
                        acc[LOST] += 1.0
                    continue
                free[k] = False
                nfree -= 1
                w = nbr[v, k]
                r = (k // 2) * 2 + (1 - k % 2)
                inbox[nxt, w, r, 0] = tsrc[i]
                inbox[nxt, w, r, 1] = tdst[i]
                inbox[nxt, w, r, 2] = thop[i] + 1
                inbox[nxt, w, r, 3] = tborn[i]
                if counting:
                    acc[USES] += 1.0
            # local input enters only through links left free
            while nfree > 0 and qtail[v] > qhead[v]:
                p = qhead[v] % QCAP
                d = qdst[v, p]
                b = qborn[v, p]
                qhead[v] += 1
                k = _choose(table, v, d, free, random_ties)
                free[k] = False
                nfree -= 1
                w = nbr[v, k]
                r = (k // 2) * 2 + (1 - k % 2)
                inbox[nxt, w, r, 0] = addr_at[v]
                inbox[nxt, w, r, 1] = d
                inbox[nxt, w, r, 2] = 1
                inbox[nxt, w, r, 3] = b
                if counting:
                    acc[USES] += 1.0
                    acc[INJECTED] += 1.0
                    acc[WAIT] += t - b
    return False


class DeflectionRoutingEngine(SteppedEngine):
    """Engine E9 for hot-potato routing (see the module docstring)."""

    code = "E9"
    default_max_steps = 1_000_000
    time_label = "Slots"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: DeflectionRoutingRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, DeflectionRoutingRule)
        c = self._values(params, rule)
        if c["size"] != int(c["size"]) or not 2 <= c["size"] <= 30:
            raise ValueError(f"{spec.id}: the array side must be a whole number in 2..30")
        if c["redundancy"] not in (2.0, 3.0, 4.0):
            raise ValueError(f"{spec.id}: redundancy level must be 2, 3 or 4")
        if not 0 <= c["load"] <= 3:
            raise ValueError(f"{spec.id}: offered load must lie in [0, 3]")
        if not (0 < c["k_up"] <= 1 and 0 < c["k_down"] <= 1):
            raise ValueError(f"{spec.id}: learning constants must lie in (0, 1]")
        if not 0 <= c["cut"] < 1 or c["cut_at"] < 0:
            raise ValueError(f"{spec.id}: the cut share must lie in [0, 1) and its slot be "
                             "non-negative")
        if c["max_hops"] < 0 or c["max_hops"] != int(c["max_hops"]):
            raise ValueError(f"{spec.id}: the hop limit must be a non-negative whole number")
        if c["move_at"] < 0:
            raise ValueError(f"{spec.id}: the move slot must be non-negative")
        for k in ("slots", "warmup", "report", "cut_at", "move_at"):
            if c[k] != int(c[k]):
                raise ValueError(f"{spec.id}: {k} must be a whole number of slots")
        if not 1 <= c["slots"] <= 1_000_000 or c["report"] < 1 or not 0 <= c["warmup"] < c["slots"]:
            raise ValueError(f"{spec.id}: need 1 <= slots <= 1,000,000, a report interval of "
                             "at least one slot and 0 <= warm-up < slots")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        c: dict[str, Any] = self._values(params, rule)
        size, red = int(c["size"]), int(c["redundancy"])
        nbr, dist = grid(size, red)
        n = size * size
        deg = float((nbr >= 0).sum()) / n
        mean_dist = float(dist.sum()) / (n * (n - 1))
        c.update(nbr=nbr, dist=dist, n=n, mean_degree=deg, mean_dist=mean_dist,
                 rate=c["load"] * deg / mean_dist)
        return c

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("delivered per slot", "mean path length", "mean shortest path", "stretch",
                "link utilisation", "blocks waiting at inputs", "mean input wait",
                "lost per slot")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        n = c["n"]
        alive = c["nbr"] >= 0
        state.data.update(
            t=0, alive=alive.copy(), dist_now=c["dist"],
            table=np.full((n, n, 8), np.inf), inbox=np.full((2, n, 8, 4), -1, np.int64),
            qdst=np.zeros((n, QCAP), np.int64), qborn=np.zeros((n, QCAP), np.int64),
            qhead=np.zeros(n, np.int64), qtail=np.zeros(n, np.int64),
            acc=np.zeros(9), win=np.zeros(9), cut_done=False, move_done=False,
            addr_at=np.arange(n, dtype=np.int64), pos_of=np.arange(n, dtype=np.int64),
            rng=rng, overflow=False, windows=[])

    def _move(self, state: SteppedState) -> None:
        """Station 0 (one corner) and the station in the opposite corner trade places."""
        c, d = state.compiled.data, state.data
        a, b = 0, c["n"] - 1
        d["addr_at"][a], d["addr_at"][b] = b, a
        d["pos_of"][a], d["pos_of"][b] = b, a
        d["move_done"] = True

    def _cut(self, state: SteppedState) -> None:
        c, d = state.compiled.data, state.data
        nbr, alive = c["nbr"], d["alive"]
        links = [(v, k) for v in range(c["n"]) for k in (0, 2, 4, 6) if nbr[v, k] >= 0]
        m = round(c["cut"] * len(links))
        for i in d["rng"].choice(len(links), size=m, replace=False):
            v, k = links[i]
            alive[v, k] = False
            alive[nbr[v, k], REV[k]] = False
        d["dist_now"] = bfs_all(np.where(alive, nbr, -1))
        d["cut_done"] = True

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        w = d["win"]
        span = max(float(d.get("span", c["report"])), 1.0)
        dl = w[DELIVERED]
        q = float((d["qtail"] - d["qhead"]).sum())
        links = float(d["alive"].sum())
        return [dl / span, w[HOPS] / dl if dl else float("nan"),
                w[SHORT] / dl if dl else float("nan"),
                w[HOPS] / w[SHORT] if w[SHORT] else float("nan"),
                w[USES] / (span * links) if links else 0.0, q,
                w[WAIT] / w[INJECTED] if w[INJECTED] else float("nan"), w[LOST] / span]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        rule = state.compiled.rule
        t0 = d["t"]
        t1 = min(t0 + int(c["report"]), int(c["slots"]))
        for ev, at, flag, act in (("cut", "cut_at", "cut_done", self._cut),
                                  ("move_at", "move_at", "move_done", self._move)):
            if c[ev] > 0 and not d[flag] and t0 <= c[at] < t1:
                if c[at] > t0:
                    t1 = int(c[at])
                else:
                    act(state)
        acc = d["acc"]
        tmp = np.zeros(9)  # this window, warm-up included (the totals leave it out)
        over = advance(t0, t1, c["nbr"], d["alive"], d["dist_now"], d["addr_at"],
                       d["pos_of"], d["table"],
                       rule.learning == "perfect", c["k_up"], c["k_down"],
                       rule.tie_break == "random", c["rate"], int(c["max_hops"]), 0,
                       d["inbox"], d["qdst"], d["qborn"], d["qhead"], d["qtail"], tmp,
                       int(d["rng"].integers(0, 2**31 - 1)))
        d["win"] = tmp
        d["span"] = t1 - t0
        if t0 >= c["warmup"]:
            acc += tmp
        elif t1 > c["warmup"]:
            acc += tmp * (t1 - c["warmup"]) / (t1 - t0)
        d["t"] = t1
        state.time = float(t1)
        d["windows"].append((t1, tmp[HOPS] / tmp[SHORT] if tmp[SHORT] else np.inf))
        if over:
            d["overflow"] = True
            return "size-limit"
        return "absorbed" if t1 >= c["slots"] else None

    def table_accuracy(self, state: SteppedState) -> dict[str, float]:
        """Checks of the handover tables against the true distances: the share of entries
        known, the share of known entries equal to the shortest path from the row's station
        to the neighbour plus one, the share below that bound (none can be), and the share
        of (station, destination) pairs whose lowest entry points along a shortest path
        (p. 33: "This is the shortest path to C")."""
        c, d = state.compiled.data, state.data
        nbr, table, dist = c["nbr"], d["table"], d["dist_now"]
        alive = d["alive"] & (nbr >= 0)
        n = c["n"]
        ds = dist[d["pos_of"]]  # ds[s, w]: distance from the place of station s to place w
        want = np.full((n, n, 8), np.inf)  # want[v, s, k] = ds[s, nbr[v, k]] + 1
        for k in range(8):
            vs = np.nonzero(alive[:, k])[0]
            want[vs, :, k] = ds[:, nbr[vs, k]].T + 1.0
        own = np.zeros((n, n), bool)
        own[np.arange(n), d["addr_at"]] = True
        mask = alive[:, None, :] & ~own[:, :, None]
        kn = mask & np.isfinite(table)
        total, known = int(mask.sum()), int(kn.sum())
        with np.errstate(invalid="ignore"):
            gap = np.where(kn, table - want, np.inf)
        exact = int((np.abs(gap) < 1e-9).sum())
        below = int((gap < -1e-9).sum())
        tb = np.where(alive[:, None, :], table, np.inf)
        best = tb.argmin(axis=2)
        has = np.isfinite(tb.min(axis=2)) & ~own
        good = np.take_along_axis(want, best[:, :, None], axis=2)[:, :, 0] == \
            want.min(axis=2)
        return {"known": known / total if total else float("nan"),
                "exact": exact / known if known else float("nan"),
                "below": below / known if known else float("nan"),
                "best": float((good & has).sum() / has.sum()) if has.any() else float("nan")}

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        a = d["acc"]
        span = max(d["t"] - c["warmup"], 0)
        links = float(d["alive"].sum())
        acc_t = self.table_accuracy(state)
        dl = a[DELIVERED]
        settled = float(a[HOPS] / a[SHORT]) if a[SHORT] else float("nan")
        learned = next((float(t) for t, x in d["windows"] if x <= 1.05 * settled),
                       float("nan"))
        return {
            "slots": int(d["t"]), "stations": int(c["n"]),
            "links": int(links // 2), "mean_degree": c["mean_degree"],
            "mean_shortest_path_all_pairs": c["mean_dist"],
            "rate_per_station": c["rate"],
            "offered_load": c["load"],
            "generated": int(a[GENERATED]), "accepted": int(a[INJECTED]),
            "delivered": int(dl), "lost": int(a[LOST]),
            "acceptance_ratio": float(a[INJECTED] / a[GENERATED]) if a[GENERATED] else float("nan"),
            "mean_path_length": float(a[HOPS] / dl) if dl else float("nan"),
            "mean_shortest_path": float(a[SHORT] / dl) if dl else float("nan"),
            "stretch": float(a[HOPS] / a[SHORT]) if a[SHORT] else float("nan"),
            "mean_delay": float(a[DELAY] / dl) if dl else float("nan"),
            "mean_input_wait": float(a[WAIT] / a[INJECTED]) if a[INJECTED] else float("nan"),
            "link_utilisation": float(a[USES] / (span * links)) if span and links else float("nan"),
            "throughput_per_station": float(dl / (span * c["n"])) if span else float("nan"),
            "waiting_at_inputs": int((d["qtail"] - d["qhead"]).sum()),
            "in_flight": int((d["inbox"][:, :, :, 0] >= 0).sum()),
            "table_known_share": acc_t["known"], "table_exact_share": acc_t["exact"],
            "table_below_bound_share": acc_t["below"],
            "best_link_shortest_share": acc_t["best"],
            "learned_at": learned,
            # one slot is one 1024-bit block at 1.5 million bits per second (pp. 25-26)
            "learned_at_seconds": learned * SLOT_SECONDS,
            "unstable": bool(d["overflow"]),
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
