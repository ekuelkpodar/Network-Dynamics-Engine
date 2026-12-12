"""Engine E12, two models of evolving populations that build their own structure.

``CatalyticNetworkEngine`` executes :class:`~unde.spec.CatalyticNetworkRule`
(Jain and Krishna 1998): a directed graph of catalytic links between species
in which, at every step, one of the least fit species is replaced by a new
one with new random links.  The fitness of a species is its share of the
population in the attractor of the population dynamics on the current graph,
found here exactly (:func:`attractor`).

``TangledNatureEngine`` executes :class:`~unde.spec.TangledNatureRule`
(Christensen, di Collobiano, Hall and Jensen 2002): individuals with a genome
of L two-valued genes reproduce with a probability set by fixed random
couplings between genomes, mutate and die (:func:`tangled_steps`).

Neither model takes a network: the first grows its own, the second has none.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ..run.config import InitSpec, StopSpec
from ..spec import CatalyticNetworkRule, ModelSpec, TangledNatureRule
from .base import Compiled
from .rng import next_u64, randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState, generator

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

#: two growth rates closer than this (relative to 1 + their size) count as equal
RATE_TOLERANCE = 1e-9
#: relative shares closer than this to the smallest count as smallest
SHARE_TOLERANCE = 1e-9


# ===================================================== catalytic network
def _perron(block: Floats) -> tuple[float, Floats, Floats]:
    """Largest eigenvalue of an irreducible non-negative matrix with its right
    and left eigenvectors (both positive, sum 1)."""
    n = block.shape[0]
    if n == 1:
        one = np.ones(1)
        return float(block[0, 0]), one, one
    values, right = np.linalg.eig(block)
    k = int(np.argmax(values.real))
    rho = float(values[k].real)
    u = np.abs(right[:, k].real)
    values_l, left = np.linalg.eig(block.T)
    w = np.abs(left[:, int(np.argmax(values_l.real))].real)
    return rho, u / u.sum(), w / w.sum()


def attractor(c: NDArray[Any], start: Floats | None = None) -> tuple[float, Floats, Ints]:
    """The attractor of the relative populations on a fixed catalytic graph.

    ``c[i, j]`` is non-zero if species j catalyses species i.  The populations
    follow dy/dt = C y from ``start`` (all species equal when not given; every
    entry must be positive) and the relative populations x = y / sum(y) tend to
    a limit X.  Returns the largest eigenvalue λ1 of C, the limit X, and for
    every species the power k of t in its asymptotic growth t^k e^(λ1 t)
    (-1 for a species that grows more slowly than e^(λ1 t)).

    The limit is the leading coefficient of e^(Ct) ``start`` for large t.  It
    is found from the strongly connected parts of the graph taken in an order
    in which every part comes after the parts that feed it.  Each part has its
    own largest eigenvalue ρ; the parts with ρ = λ1 are the ones that set the
    pace.  A pace-setting part that is fed by no other grows as e^(λ1 t) with
    its own eigenvector, scaled by the projection of the start on its left
    eigenvector (extended to the species upstream).  A part fed at the rate
    t^q e^(λ1 t) follows at the same rate if its own ρ is smaller, and gains
    one power of t if it is itself pace-setting.  X is the coefficient
    vector of the species with the highest power, normalised to sum 1; all
    other species have X = 0.  When the graph has no cycle, λ1 = 0 and the
    power of a species is the length of the longest path that ends at it.
    """
    a = (np.asarray(c) != 0).astype(np.float64)
    n = a.shape[0]
    y0 = np.ones(n) if start is None else np.asarray(start, np.float64)
    if y0.shape != (n,) or not np.all(y0 > 0.0):
        raise ValueError("the starting populations must be positive, one per species")
    # a[i, j] != 0 is a link j -> i; scipy reads entry [j, i] as a link j -> i
    n_parts, label = connected_components(csr_matrix(a.T), directed=True, connection="strong")
    members = np.split(np.argsort(label, kind="stable"), np.cumsum(np.bincount(label, minlength=n_parts))[:-1])
    # order the parts so that feeders come first (Kahn's algorithm on the condensed graph)
    feeds = [set() for _ in range(n_parts)]  # type: list[set[int]]
    waiting = np.zeros(n_parts, np.int64)
    targets, sources = np.nonzero(a)
    for i, j in zip(targets.tolist(), sources.tolist(), strict=True):
        p, q = int(label[j]), int(label[i])
        if p != q and q not in feeds[p]:
            feeds[p].add(q)
            waiting[q] += 1
    ready = [k for k in range(n_parts) if waiting[k] == 0]
    order: list[int] = []
    while ready:
        k = ready.pop()
        order.append(k)
        for q in feeds[k]:
            waiting[q] -= 1
            if waiting[q] == 0:
                ready.append(q)
    perron = {}
    lam = 0.0
    for k in range(n_parts):
        m = members[k]
        if m.size > 1:
            perron[k] = _perron(a[np.ix_(m, m)])
            lam = max(lam, perron[k][0])
    power = np.full(n, -1, np.int64)
    coef = np.zeros(n)
    slow: list[int] = []  # species met so far that grow more slowly than e^(lam t)
    acyclic = not perron
    catalysts: list[list[int]] = [[] for _ in range(n)]
    for i, j in zip(targets.tolist(), sources.tolist(), strict=True):
        catalysts[i].append(j)
    for k in order:
        m = members[k]
        if m.size == 1:
            # a species on no cycle: its own growth rate is 0
            i = int(m[0])
            q = -1
            b = 0.0
            for j in catalysts[i]:
                pj = int(power[j])
                if pj > q:
                    q, b = pj, float(coef[j])
                elif pj == q and pj >= 0:
                    b += float(coef[j])
            if acyclic:  # every species sets the pace: one more power of t than its feeders
                power[i] = q + 1
                coef[i] = float(y0[i]) if q < 0 else b / (q + 1)
            elif q >= 0:
                power[i] = q
                coef[i] = b / lam
            else:
                slow.append(i)
            continue
        rho, u, w = perron[k]
        pace = abs(rho - lam) <= RATE_TOLERANCE * (1.0 + lam)
        inputs = a[m]  # rows of the part: who feeds each member
        fed_by = np.flatnonzero(inputs.any(axis=0) & (power >= 0))
        q = int(power[fed_by].max()) if fed_by.size else -1
        if q >= 0:
            top = fed_by[power[fed_by] == q]
            rate = inputs[:, top] @ coef[top]
        if pace and q < 0:
            # scale: projection of the start on the left eigenvector, extended upstream
            scale = float(w @ y0[m])
            if slow:
                up = np.asarray(slow, np.int64)
                rhs = a[np.ix_(m, up)].T @ w
                if rhs.any():
                    w_up = np.linalg.solve((lam * np.eye(up.size) - a[np.ix_(up, up)]).T, rhs)
                    scale += float(w_up @ y0[up])
            power[m] = 0
            coef[m] = u * scale / float(w @ u)
        elif pace:
            power[m] = q + 1
            coef[m] = u * float(w @ rate) / ((q + 1) * float(w @ u))
        elif q >= 0:
            power[m] = q
            coef[m] = np.linalg.solve(lam * np.eye(m.size) - a[np.ix_(m, m)], rate)
        else:
            slow.extend(m.tolist())
    lead = power == power.max()
    x = np.where(lead, coef, 0.0)
    return lam, x / x.sum(), power


def least_fit(x: Floats) -> Ints:
    """The species whose relative population in the attractor is smallest."""
    low = float(x.min())
    return np.flatnonzero(x <= low + SHARE_TOLERANCE * float(x.max()))


class CatalyticNetworkEngine(SteppedEngine):
    """Engine E12 for :class:`~unde.spec.CatalyticNetworkRule`.

    One step is one graph update: one species, picked at random among the
    least fit (or among all species when selection is off), loses all its
    links and gets new ones, each present with the catalytic probability.
    """

    code = "E12"
    #: the runs of the source's Figs. 1-3 last 7000 updates
    default_max_steps = 7000
    time_label = "Graph update"
    substrate_kinds = ("none",)
    #: the eigenvalue work of one step grows as the cube of the number of species
    most_species = 2000

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, CatalyticNetworkRule)
        s = float(params[rule.species])
        if s != int(s) or not 2 <= s <= self.most_species:
            raise ValueError(f"{spec.id}: {rule.species} must be a whole number between 2 and "
                             f"{self.most_species}")
        m = float(params[rule.links_per_node])
        if not 0.0 <= m <= s - 1:
            raise ValueError(f"{spec.id}: {rule.links_per_node} is the mean number of links into a "
                             f"species, between 0 and {rule.species} - 1")
        if params[rule.selection] not in ("least-fit", "random"):
            raise ValueError(f"{spec.id}: {rule.selection} must be 'least-fit' or 'random'")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, CatalyticNetworkRule)
        s = int(params[rule.species])
        return {"s": s, "p": float(params[rule.links_per_node]) / (s - 1),
                "select": params[rule.selection] == "least-fit"}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("links", "largest eigenvalue of the graph", "species with a non-zero share",
                "least fit species")

    def _measure(self, state: SteppedState) -> None:
        d = state.data
        lam, x, _ = attractor(d["c"])
        d.update(lam=lam, x=x, low=least_fit(x))

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        k = state.compiled.data
        rng = generator(state.seed)
        c = rng.random((k["s"], k["s"])) < k["p"]
        np.fill_diagonal(c, False)
        state.data.update(rng=rng, c=c, first_cycle=-1, first_spanning=-1, replaced=-1)
        self._measure(state)
        self._note(state, 0)

    @staticmethod
    def _note(state: SteppedState, update: int) -> None:
        """Record when a cycle first exists and when every species first has a share
        (``update`` is the number of graph updates made so far)."""
        d = state.data
        if d["first_cycle"] < 0 and d["lam"] > 0.5:
            d["first_cycle"] = update
        if d["first_spanning"] < 0 and d["lam"] > 0.5 and np.all(d["x"] > 0.0):
            d["first_spanning"] = update

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["c"].sum()), float(d["lam"]), float(np.count_nonzero(d["x"])),
                float(d["low"].size)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        k, d = state.compiled.data, state.data
        rng: np.random.Generator = d["rng"]
        s = k["s"]
        i = int(d["low"][rng.integers(d["low"].size)]) if k["select"] else int(rng.integers(s))
        c = d["c"]
        c[i, :] = rng.random(s) < k["p"]  # who catalyses the new species
        c[:, i] = rng.random(s) < k["p"]  # whom it catalyses
        c[i, i] = False
        d["replaced"] = i
        self._measure(state)
        self._note(state, state.step + 1)  # the graph after this update
        state.time = float(state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        links = np.asarray(state.rows, np.float64)[:, 0]
        late = links[links.size // 2:]
        return {"species": int(d["c"].shape[0]), "updates": int(state.step),
                "links": int(d["c"].sum()), "largest_eigenvalue": float(d["lam"]),
                "species_with_share": int(np.count_nonzero(d["x"])),
                "late_mean_links": float(late.mean()),
                "update_of_first_cycle": int(d["first_cycle"]),
                "update_when_all_species_have_share": int(d["first_spanning"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"relative_population": d["x"].copy(),
                "links_in": d["c"].sum(axis=1).astype(np.int64),
                "links_out": d["c"].sum(axis=0).astype(np.int64)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        target, source = np.nonzero(state.data["c"])
        return {"link_from": source.astype(np.int64), "link_to": target.astype(np.int64)}


# ======================================================== tangled nature
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_ODD = np.uint64(0x2545F4914F6CDD1D)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)
_INV53 = 1.0 / 9007199254740992.0

#: entries of the integer counters of a run
_N, _TOP, _OCCUPIED, _STEPS, _BIRTHS, _DEATHS, _ATTEMPTS = 0, 1, 2, 3, 4, 5, 6
#: entries of the float counters: time in generations, sum of the reproduction probabilities used
_T, _POFF = 0, 1
#: what stopped a call of :func:`tangled_steps`
DONE, MORE_POSITIONS, MORE_ROOM, EXTINCT = 0, 1, 2, 3
#: most individuals and most occupied positions a run may hold (engineering limits)
MOST_INDIVIDUALS = 2_000_000
MOST_POSITIONS = 8192
#: most time steps one engine step (one generation, population / p_kill time steps) may take
MOST_STEPS_PER_GENERATION = 50_000_000


@njit(cache=True, nogil=True)
def _mix(z):  # type: ignore[no-untyped-def]
    """The output function of splitmix64: a well-mixed 64-bit function of ``z``."""
    z = (z ^ (z >> _S30)) * _M1
    z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


@njit(cache=True, nogil=True)
def coupling(a, b, n_genes, c, theta, key):  # type: ignore[no-untyped-def]
    """The effect of genome ``b`` on an individual of genome ``a``:
    sum over genes i of J_i(a, b) S_i^a S_i^b.

    Genomes are integers whose bit i is gene i (bit set: -1).  The pair
    {a, b} is coupled with probability ``theta``; if it is, the ``n_genes``
    components of J(a, b) are independent and uniform on [-c, c], and those
    of J(b, a) are drawn separately.  The numbers are a fixed function of
    (``key``, a, b), computed when needed, which stands for a table over all
    pairs of genomes drawn once at the start.  J(a, a) = 0.
    """
    if a == b:
        return 0.0
    lo = np.uint64(min(a, b))
    hi = np.uint64(max(a, b))
    pair = _mix(_mix(key ^ lo) + hi * _ODD + _GOLDEN)
    if float(pair >> _S11) * _INV53 >= theta:
        return 0.0
    stream = _mix(_mix((key + _GOLDEN) ^ np.uint64(a)) + np.uint64(b) * _ODD + _GOLDEN)
    differ = a ^ b
    total = 0.0
    for i in range(n_genes):
        stream += _GOLDEN
        j = (2.0 * (float(_mix(stream) >> _S11) * _INV53) - 1.0) * c
        if (differ >> i) & 1:
            total -= j  # the two genes differ: S_i^a S_i^b = -1
        else:
            total += j
    return total


@njit(cache=True, nogil=True)
def tangled_steps(max_steps, until, n_genes, mu, p_kill, p_mut, c, theta, key, rng,  # type: ignore[no-untyped-def]
                  table, genome, count, slot_of, counters, clock):
    """Time steps of the asexual Tangled Nature model until ``max_steps`` more
    have been made or the time in generations reaches ``until``.

    One time step: (1) one individual picked at random is removed with
    probability ``p_kill``; (2) one individual picked at random is replaced,
    with probability p_off = 1 / (1 + exp(-H)), by two copies of itself, in
    each of which every gene flips with probability ``p_mut``.
    H = (1 / N) sum over genomes b of n(b) K(a, b) - mu N for an individual of
    genome a, N being the population at that moment.  The time grows by
    ``p_kill`` / N per step, so that one unit is one generation.

    ``genome[q]`` and ``count[q]`` describe position slot q (count 0: free),
    ``table[q, r]`` is K(genome[q], genome[r]) for occupied slots, and
    ``slot_of[k]`` is the slot of individual k.  Returns why it stopped
    (``DONE``, ``MORE_POSITIONS`` or ``MORE_ROOM`` when an array is full and
    must be enlarged before the next step, ``EXTINCT``).
    """
    slots = count.size
    room = slot_of.size
    done = 0
    while done < max_steps and clock[_T] < until:
        n = counters[_N]
        if n == 0:
            return EXTINCT
        if slots - counters[_OCCUPIED] < 2:
            return MORE_POSITIONS
        if n + 2 > room:
            return MORE_ROOM
        done += 1
        counters[_STEPS] += 1
        clock[_T] += p_kill / n
        # (1) annihilation attempt
        if uniform(rng) < p_kill:
            k = randint(rng, n)
            q = slot_of[k]
            slot_of[k] = slot_of[n - 1]
            n -= 1
            count[q] -= 1
            if count[q] == 0:
                counters[_OCCUPIED] -= 1
            counters[_DEATHS] += 1
            counters[_N] = n
            if n == 0:
                return EXTINCT
        # (2) reproduction attempt
        k = randint(rng, n)
        q = slot_of[k]
        field = 0.0
        for r in range(counters[_TOP]):
            if count[r] > 0:
                field += count[r] * table[q, r]
        h = field / n - mu * n
        p_off = 1.0 / (1.0 + math.exp(-h))
        clock[_POFF] += p_off
        counters[_ATTEMPTS] += 1
        if uniform(rng) < p_off:
            parent = genome[q]
            slot_of[k] = slot_of[n - 1]
            n -= 1
            count[q] -= 1
            if count[q] == 0:
                counters[_OCCUPIED] -= 1
            for _ in range(2):
                g = parent
                for i in range(n_genes):
                    if uniform(rng) < p_mut:
                        g ^= np.int64(1) << i
                at = -1
                if g == parent:
                    at = q
                else:
                    for r in range(counters[_TOP]):
                        if count[r] > 0 and genome[r] == g:
                            at = r
                            break
                if at < 0:
                    for r in range(slots):
                        if count[r] == 0 and r != q:
                            at = r
                            break
                    genome[at] = g
                    if at >= counters[_TOP]:
                        counters[_TOP] = at + 1
                    for r in range(counters[_TOP]):
                        if count[r] > 0 or r == q:
                            table[at, r] = coupling(g, genome[r], n_genes, c, theta, key)
                            table[r, at] = coupling(genome[r], g, n_genes, c, theta, key)
                    table[at, at] = 0.0
                if count[at] == 0:
                    counters[_OCCUPIED] += 1
                count[at] += 1
                slot_of[n] = at
                n += 1
            counters[_BIRTHS] += 1
            counters[_N] = n
    return DONE


class TangledNatureEngine(SteppedEngine):
    """Engine E12 for :class:`~unde.spec.TangledNatureRule` (asexual reproduction).

    One step of the engine is one generation: the time steps of
    :func:`tangled_steps` until the generation clock has advanced by 1.
    """

    code = "E12"
    default_max_steps = 2000
    time_label = "Generation"
    substrate_kinds = ("none",)
    threaded = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TangledNatureRule)
        for name, low, high in ((rule.genes, 1, 60), (rule.initial_population, 1, MOST_INDIVIDUALS // 2)):
            v = float(params[name])
            if v != int(v) or not low <= v <= high:
                raise ValueError(f"{spec.id}: {name} must be a whole number between {low} and {high}")
        for name in (rule.kill, rule.mutation, rule.coupled_share):
            if not 0.0 <= float(params[name]) <= 1.0:
                raise ValueError(f"{spec.id}: {name} is a probability, between 0 and 1")
        if not float(params[rule.kill]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.kill} must be above 0 (it sets the length of a generation)")
        if not float(params[rule.crowding]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.crowding} must be above 0 (it is what limits the population)")
        if float(params[rule.coupling_range]) < 0.0:
            raise ValueError(f"{spec.id}: {rule.coupling_range} must not be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, TangledNatureRule)
        return {"genes": int(params[rule.genes]), "mu": float(params[rule.crowding]),
                "p_kill": float(params[rule.kill]), "p_mut": float(params[rule.mutation]),
                "c": float(params[rule.coupling_range]), "theta": float(params[rule.coupled_share]),
                "n0": int(params[rule.initial_population])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("population", "occupied positions in genome space",
                "share of the population at the most occupied position")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        k = state.compiled.data
        rng = seed_state(np.uint64(state.seed))
        key = np.uint64(next_u64(rng))  # which table of couplings this run has
        first = np.int64(int(next_u64(rng)) >> (64 - k["genes"]))  # the starting position
        slots = 256
        genome = np.zeros(slots, np.int64)
        count = np.zeros(slots, np.int64)
        genome[0], count[0] = first, k["n0"]
        counters = np.zeros(7, np.int64)
        counters[_N], counters[_TOP], counters[_OCCUPIED] = k["n0"], 1, 1
        state.data.update(rng=rng, key=key, table=np.zeros((slots, slots)), genome=genome, count=count,
                          slot_of=np.zeros(max(1024, 2 * k["n0"] + 2), np.int64), counters=counters,
                          clock=np.zeros(2), extinct=False)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        n = int(d["counters"][_N])
        return [float(n), float(d["counters"][_OCCUPIED]), float(d["count"].max() / n) if n else 0.0]

    def run_steps(self, state: SteppedState, max_steps: int, until: float) -> str | None:
        """Call the kernel, enlarging its arrays when it asks; returns a stop reason or ``None``."""
        k, d = state.compiled.data, state.data
        target = d["counters"][_STEPS] + max_steps
        while True:
            left = int(target - d["counters"][_STEPS])
            why = tangled_steps(left, until, k["genes"], k["mu"], k["p_kill"], k["p_mut"], k["c"],
                                k["theta"], d["key"], d["rng"], d["table"], d["genome"], d["count"],
                                d["slot_of"], d["counters"], d["clock"])
            if why == EXTINCT:
                d["extinct"] = True
                return "absorbed"
            if why == DONE:
                return None
            if why == MORE_POSITIONS:
                slots = 2 * d["count"].size
                if slots > MOST_POSITIONS:
                    return "size-limit"
                table = np.zeros((slots, slots))
                old = d["count"].size
                table[:old, :old] = d["table"]
                d["table"] = table
                for name in ("genome", "count"):
                    wider = np.zeros(slots, np.int64)
                    wider[:old] = d[name]
                    d[name] = wider
            else:
                room = 2 * d["slot_of"].size
                if room > 2 * MOST_INDIVIDUALS:
                    return "size-limit"
                wider = np.zeros(room, np.int64)
                wider[: d["slot_of"].size] = d["slot_of"]
                d["slot_of"] = wider

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        target = float(state.step + 1)
        why = self.run_steps(state, MOST_STEPS_PER_GENERATION, target)
        state.time = float(d["clock"][_T])
        if why is None and d["clock"][_T] < target:
            return "size-limit"  # the generation is longer than one engine step may be
        return why

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        k = d["counters"]
        history = np.asarray(state.rows, np.float64)[:, 0]
        late = history[history.size // 2:]
        return {"population": int(k[_N]), "occupied_positions": int(k[_OCCUPIED]),
                "generations": float(d["clock"][_T]), "time_steps": int(k[_STEPS]),
                "births": int(k[_BIRTHS]), "deaths": int(k[_DEATHS]),
                "mean_reproduction_probability": float(d["clock"][_POFF] / max(1, k[_ATTEMPTS])),
                "late_mean_population": float(late.mean()),
                "late_relative_fluctuation": float(late.std() / late.mean()) if late.mean() > 0 else 0.0,
                "largest_population": float(history.max()), "extinct": int(d["extinct"])}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        held = np.flatnonzero(d["count"] > 0)
        order = held[np.argsort(-d["count"][held], kind="stable")]
        return {"position_genome": d["genome"][order].copy(), "position_occupancy": d["count"][order].copy()}
