"""Three more agent models of engine E12, registered in
:data:`unde.engines.e12_agent.MODELS` when this module is imported:

* ``information-cascade``  individuals decide one after another whether to
  adopt; each has a private binary signal about the value of adopting and sees
  what everyone before decided.  Once the decisions seen outweigh any single
  signal, everyone follows them (Bikhchandani, Hirshleifer, Welch 1992,
  Sec. II.A).
* ``civil-violence``  agents and cops move on a square lattice.  An agent is
  openly rebellious while its grievance exceeds its perceived risk of arrest,
  which grows with the ratio of cops to rebels it sees; cops jail rebels they
  see (Epstein 2002, Model I).
* ``meme-competition``  agents on a follower network post new memes, repost
  what they see on their screen or post again from their own memory; screen
  and memory forget after a fixed time (Weng, Flammini, Vespignani, Menczer
  2012).

One step of the engine is one individual's decision (information cascade),
one period in which every agent and cop is activated once (civil violence), or
one unit of time made of as many agent selections as there are agents (meme
competition).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e12_agent import MODELS, AgentModel, Params
from .rng import randint, seed_state, uniform
from .stepped import SteppedState, generator

# ======================================================== information cascade
#: prior probability that adopting is worth 1 rather than 0, and the cost of adopting
#: (Bikhchandani, Hirshleifer, Welch 1992, Sec. II.A: both 1/2)
CASCADE_PRIOR = 0.5
CASCADE_COST = 0.5
#: two expected values closer than this (relative) count as equal: the individual is indifferent
_TIE = 1e-9


def cascade_adoption_probability(w1: float, w0: float, p_signal_1: float, p_signal_0: float) -> float:
    """Probability that an individual adopts, given the public weights and its signal.

    ``w1`` and ``w0`` are proportional to the probabilities of everything
    observed so far when the value is 1 and when it is 0 (prior included);
    ``p_signal_1`` and ``p_signal_0`` are the probabilities of the individual's
    own signal in the two cases.  The expected value of adopting is the
    posterior probability y = a / (a + b) of the value 1, with a = w1 *
    p_signal_1 and b = w0 * p_signal_0.  The individual adopts when y exceeds
    the cost C, rejects when it is below, and tosses a fair coin when they are
    equal (the source's tie-breaking convention).  y > C is a (1 - C) > b C.
    """
    gain = w1 * p_signal_1 * (1.0 - CASCADE_COST)
    loss = w0 * p_signal_0 * CASCADE_COST
    if abs(gain - loss) <= _TIE * max(gain, loss):
        return 0.5
    return 1.0 if gain > loss else 0.0


def _cascade_rule(w1: float, w0: float, p: float) -> tuple[float, float]:
    """Adoption probabilities of the next individual after a high and after a low signal."""
    return (cascade_adoption_probability(w1, w0, p, 1.0 - p),
            cascade_adoption_probability(w1, w0, 1.0 - p, p))


def _cascade_state(w1: float, w0: float, p: float) -> int:
    """1 if the next individual adopts whatever its signal (UP cascade), -1 if
    it rejects whatever its signal (DOWN cascade), 0 if its signal matters."""
    high, low = _cascade_rule(w1, w0, p)
    if high == low == 1.0:
        return 1
    if high == low == 0.0:
        return -1
    return 0


def _cascade_check(spec: ModelSpec, p: Params) -> None:
    if not 0.5 < float(p["p"]) < 1.0:
        raise ValueError(f"{spec.id}: the signal accuracy p must lie strictly between 0.5 and 1 "
                         "(at 0.5 a signal says nothing; at 1 a single signal settles the matter)")


def _cascade_begin(state: SteppedState, init: InitSpec) -> None:
    if init.mode != "random":
        raise ValueError("this model starts from a number of individuals in a queue: "
                         "use init mode 'random' with a count")
    n = int(init.count)
    p = float(state.compiled.params["p"])
    rng = generator(state.seed)
    value = int(rng.random() < CASCADE_PRIOR)
    # a high signal has probability p when the value is 1 and 1 - p when it is 0 (Table 1)
    high = rng.random(n) < (p if value == 1 else 1.0 - p)
    state.data.update(n=n, value=value, high=high, coin=rng.random(n),
                      w1=CASCADE_PRIOR, w0=1.0 - CASCADE_PRIOR,
                      action=np.zeros(n, np.int64), followed=np.zeros(n, np.int64),
                      adopters=0, start=0, kind=0)


def _cascade_step(state: SteppedState) -> str | None:
    d = state.data
    i, p = state.step, float(state.compiled.params["p"])
    if i >= d["n"]:
        return "absorbed"
    w1, w0 = d["w1"], d["w0"]
    a_high, a_low = _cascade_rule(w1, w0, p)
    if a_high == a_low and a_high != 0.5:
        # in a cascade: the action does not depend on the signal and tells nobody anything
        adopt = a_high == 1.0
        d["followed"][i] = 1
        if d["start"] == 0:
            d["start"] = i + 1
            d["kind"] = 1 if adopt else -1
    else:
        chance = a_high if d["high"][i] else a_low
        adopt = bool(d["coin"][i] < chance)
        # what the action says: its probability when the value is 1 and when it is 0
        say_high, say_low = (a_high, a_low) if adopt else (1.0 - a_high, 1.0 - a_low)
        w1 *= p * say_high + (1.0 - p) * say_low
        w0 *= (1.0 - p) * say_high + p * say_low
        total = w1 + w0
        d["w1"], d["w0"] = w1 / total, w0 / total
    d["action"][i] = int(adopt)
    d["adopters"] += int(adopt)
    state.time = float(i + 1)
    return "absorbed" if i + 1 >= d["n"] else None


def _cascade_row(state: SteppedState) -> list[float]:
    d = state.data
    p = float(state.compiled.params["p"])
    return [float(d["adopters"]), float(d["w1"] / (d["w1"] + d["w0"])),
            float(_cascade_state(d["w1"], d["w0"], p))]


def _cascade_scalars(state: SteppedState) -> dict[str, Any]:
    d = state.data
    decided = min(state.step, d["n"])
    after = _cascade_state(d["w1"], d["w0"], float(state.compiled.params["p"]))
    return {"n_individuals": int(d["n"]), "decided": int(decided), "true_value": int(d["value"]),
            "adopters": int(d["adopters"]),
            "cascade": int(after), "up_cascade": int(after == 1), "down_cascade": int(after == -1),
            "no_cascade": int(after == 0),
            "correct_cascade": int(after != 0 and (after == 1) == (d["value"] == 1)),
            "wrong_cascade": int(after != 0 and (after == 1) != (d["value"] == 1)),
            "first_follower": int(d["start"]),
            "public_belief": float(d["w1"] / (d["w1"] + d["w0"]))}


def _cascade_node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    return {"signal_high": d["high"].astype(np.int64), "adopted": d["action"].copy(),
            "in_cascade": d["followed"].copy()}


# ============================================================= civil violence
# states of an agent
QUIET, ACTIVE, JAILED = 0, 1, 2
# entries of the counters shared with the kernel
_CV_ARRESTS = 0


def vision_offsets(vision: float) -> NDArray[np.int64]:
    """Lattice offsets (dx, dy) of the sites within ``vision``: the source's
    'number of lattice positions (north, south, east, and west of the agent's
    current position) that the agent is able to inspect', read as the
    floor(vision) nearest sites in each of the four directions."""
    reach = math.floor(vision)
    out = [(sx * r, sy * r) for r in range(1, reach + 1) for sx, sy in ((0, 1), (0, -1), (1, 0), (-1, 0))]
    return np.asarray(out, np.int64).reshape(-1, 2)


def arrest_probability(cops: int, actives: int, k: float) -> float:
    """P = 1 - exp(-k C/A): an agent's estimate of the probability of arrest
    from the cops C and the actives A it sees, itself counted (Epstein 2002)."""
    return 1.0 - math.exp(-k * cops / actives)


@njit(cache=True, nogil=True)
def _cv_move(who: int, vision: NDArray[np.int64], size: int, grid: NDArray[np.int64],
             x: NDArray[np.int64], y: NDArray[np.int64], rng: NDArray[np.uint64]) -> None:
    """Rule M: move ``who`` to one of the empty sites within its vision, each
    equally likely; stay if there is none."""
    free = 0
    for q in range(vision.shape[0]):
        if grid[(x[who] + vision[q, 0]) % size, (y[who] + vision[q, 1]) % size] < 0:
            free += 1
    if free == 0:
        return
    pick = randint(rng, free)
    for q in range(vision.shape[0]):
        nx = (x[who] + vision[q, 0]) % size
        ny = (y[who] + vision[q, 1]) % size
        if grid[nx, ny] < 0:
            if pick == 0:
                grid[x[who], y[who]] = -1
                grid[nx, ny] = who
                x[who] = nx
                y[who] = ny
                return
            pick -= 1


@njit(cache=True, nogil=True)
def _cv_period(period: int, order: NDArray[np.int64], n_agents: int, size: int,
               grid: NDArray[np.int64], x: NDArray[np.int64], y: NDArray[np.int64],
               status: NDArray[np.int64], release: NDArray[np.float64],
               grievance: NDArray[np.float64], risk_aversion: NDArray[np.float64],
               agent_vision: NDArray[np.int64], cop_vision: NDArray[np.int64],
               threshold: float, k: float, max_jail: float, move: bool,
               rng: NDArray[np.uint64], c: NDArray[np.int64]) -> None:
    """One period: jail terms that have run out end, then every agent and cop
    is activated once in the given order.

    Occupants ``0 .. n_agents - 1`` are agents, the rest cops; ``grid`` holds
    the occupant of each site or -1.  An activated agent or cop first moves
    (rule M), then acts.  An agent (rule A) counts the cops C and the active
    agents A within its vision, itself counted as active, and is active if
    grievance - risk_aversion * (1 - exp(-k C/A)) exceeds ``threshold``, quiet
    otherwise.  A cop (rule C) jails one of the active agents within its
    vision, each equally likely, for a term uniform on (0, ``max_jail``).  A
    jailed agent keeps its site, does nothing and is not counted as active; it
    is quiet again from the first period that starts after its term has run
    out (``release`` holds the time at which it does).
    """
    for i in range(n_agents):
        if status[i] == JAILED and release[i] <= period:
            status[i] = QUIET
    for who in order:
        if who < n_agents:
            if status[who] == JAILED:
                continue
            if move:
                _cv_move(who, agent_vision, size, grid, x, y, rng)
            cops = 0
            actives = 1
            for q in range(agent_vision.shape[0]):
                other = grid[(x[who] + agent_vision[q, 0]) % size, (y[who] + agent_vision[q, 1]) % size]
                if other >= n_agents:
                    cops += 1
                elif other >= 0 and status[other] == ACTIVE:
                    actives += 1
            net_risk = risk_aversion[who] * (1.0 - math.exp(-k * cops / actives))
            status[who] = ACTIVE if grievance[who] - net_risk > threshold else QUIET
        else:
            if move:
                _cv_move(who, cop_vision, size, grid, x, y, rng)
            seen = 0
            for q in range(cop_vision.shape[0]):
                other = grid[(x[who] + cop_vision[q, 0]) % size, (y[who] + cop_vision[q, 1]) % size]
                if 0 <= other < n_agents and status[other] == ACTIVE:
                    seen += 1
            if seen == 0:
                continue
            pick = randint(rng, seen)
            for q in range(cop_vision.shape[0]):
                other = grid[(x[who] + cop_vision[q, 0]) % size, (y[who] + cop_vision[q, 1]) % size]
                if 0 <= other < n_agents and status[other] == ACTIVE:
                    if pick == 0:
                        status[other] = JAILED
                        release[other] = period + max_jail * uniform(rng)
                        c[_CV_ARRESTS] += 1
                        break
                    pick -= 1


def _cv_numbers(p: Params) -> tuple[int, int, int]:
    """Lattice side, number of agents and number of cops."""
    size = int(float(p["size"]))
    sites = size * size
    return size, round(float(p["population_density"]) * sites), round(float(p["cop_density"]) * sites)


def _cv_check(spec: ModelSpec, p: Params) -> None:
    side = float(p["size"])
    if side != int(side) or side < 3:
        raise ValueError(f"{spec.id}: the lattice side must be a whole number of at least 3")
    size, agents, cops = _cv_numbers(p)
    if agents < 1:
        raise ValueError(f"{spec.id}: the population density leaves no agent on the lattice")
    if agents + cops > size * size:
        raise ValueError(f"{spec.id}: population density plus cop density must be at most 1 "
                         "(a site holds one agent or one cop)")
    for name in ("vision", "cop_vision"):
        if 2 * math.floor(float(p[name])) + 1 > size:
            raise ValueError(f"{spec.id}: {name} must be less than half the lattice side, so that "
                             "nobody sees the same site twice round the torus")


def _cv_begin(state: SteppedState, init: InitSpec) -> None:
    p = state.compiled.params
    size, agents, cops = _cv_numbers(p)
    rng = generator(state.seed)
    sites = rng.permutation(size * size)[:agents + cops]
    x, y = (sites // size).astype(np.int64), (sites % size).astype(np.int64)
    grid = np.full((size, size), -1, np.int64)
    grid[x, y] = np.arange(agents + cops)
    hardship = rng.random(agents)
    risk_aversion = rng.random(agents)
    state.data.update(
        rng=rng, kernel_rng=seed_state(np.uint64(rng.integers(0, 2**63))), size=size, n_agents=agents,
        n_cops=cops, grid=grid, x=x, y=y, status=np.zeros(agents, np.int64),
        release=np.zeros(agents, np.float64), hardship=hardship, risk_aversion=risk_aversion,
        agent_vision=vision_offsets(float(p["vision"])), cop_vision=vision_offsets(float(p["cop_vision"])),
        c=np.zeros(1, np.int64), peak=0)


def _cv_step(state: SteppedState) -> str | None:
    d, p = state.data, state.compiled.params
    order = d["rng"].permutation(d["n_agents"] + d["n_cops"]).astype(np.int64)
    grievance = d["hardship"] * (1.0 - float(p["L"]))
    _cv_period(state.step, order, d["n_agents"], d["size"], d["grid"], d["x"], d["y"], d["status"],
               d["release"], grievance, d["risk_aversion"], d["agent_vision"], d["cop_vision"],
               float(p["T"]), float(p["k"]), float(p["J_max"]), p["movement"] == "random site in vision",
               d["kernel_rng"], d["c"])
    d["peak"] = max(d["peak"], int(np.count_nonzero(d["status"] == ACTIVE)))
    state.time = float(state.step + 1)
    return None


def _cv_row(state: SteppedState) -> list[float]:
    status = state.data["status"]
    active = int(np.count_nonzero(status == ACTIVE))
    jailed = int(np.count_nonzero(status == JAILED))
    return [float(active), float(jailed), float(status.size - active - jailed)]


def _cv_scalars(state: SteppedState) -> dict[str, Any]:
    d = state.data
    rows = np.asarray(state.rows, np.float64)
    return {"n_agents": int(d["n_agents"]), "n_cops": int(d["n_cops"]),
            "actives": int(rows[-1, 0]), "jailed": int(rows[-1, 1]), "quiet": int(rows[-1, 2]),
            "peak_actives": int(d["peak"]), "mean_actives": float(rows[:, 0].mean()),
            "mean_jailed": float(rows[:, 1].mean()), "arrests": int(d["c"][_CV_ARRESTS]),
            "periods": int(state.step)}


def _cv_node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    n = d["n_agents"]
    legitimacy = float(state.compiled.params["L"])
    return {"x": d["x"][:n].copy(), "y": d["y"][:n].copy(), "state": d["status"].copy(),
            "grievance": d["hardship"] * (1.0 - legitimacy), "risk_aversion": d["risk_aversion"].copy()}


# =========================================================== meme competition
#: a run stops with "size-limit" when more than this many posts per agent are on record at
#: once (reposting then feeds on itself and the number of posts grows without bound)
MEME_MAX_POSTS_PER_AGENT = 200
# entries of the counters shared with the kernel
_ME_POSTS, _ME_MEMES, _ME_FULL = range(3)


@njit(cache=True, nogil=True)
def _meme_selections(first: int, count: int, in_indptr: NDArray[np.int64], in_indices: NDArray[np.int32],
                     p_new: float, p_read: float, p_memory: float, window: int,
                     post_meme: NDArray[np.int64], post_time: NDArray[np.int64],
                     post_prev: NDArray[np.int64], post_author: NDArray[np.int64],
                     last_post: NDArray[np.int64], rng: NDArray[np.uint64], c: NDArray[np.int64]) -> int:
    """Selections ``first``, ``first + 1``, ... (at most ``count`` of them); returns how many were done.

    Posts are kept in one log in the order they were made: ``post_meme``,
    ``post_time`` (the number of the selection in which the post was made),
    ``post_author`` and ``post_prev`` (the same author's previous post, or
    -1); ``last_post[i]`` is agent i's latest post.  A post is on the screen
    of the author's followers, and in the author's memory, for ``window``
    selections after the one in which it was made.

    In a selection one agent, each equally likely, is picked.  With
    probability ``p_new`` it posts a new meme.  Otherwise it goes through its
    screen (the posts made by those it follows, one of them after the other,
    each one's posts from the latest back); every post catches its attention
    with probability ``p_read``, and then with probability ``p_memory`` it
    posts the meme of one of the posts in its own memory, each post equally
    likely (nothing if the memory is empty), and otherwise reposts the meme
    of the post it read.  Its own posts enter its memory at once.

    The function stops before a selection that the log has no room for and
    returns; the caller makes room and calls again.  ``c[_ME_FULL]`` is then 1
    and the selection that did not fit is undone, the generator included.
    """
    n = last_post.size
    capacity = post_meme.size
    saved = np.empty(4, np.uint64)
    c[_ME_FULL] = 0
    for done in range(count):
        now = first + done
        for q in range(4):
            saved[q] = rng[q]
        posts_before = c[_ME_POSTS]
        memes_before = c[_ME_MEMES]
        i = randint(rng, n)
        last_before = last_post[i]
        full = False
        if uniform(rng) < p_new:
            if c[_ME_POSTS] == capacity:
                full = True
            else:
                at = c[_ME_POSTS]
                post_meme[at] = c[_ME_MEMES]
                post_time[at] = now
                post_author[at] = i
                post_prev[at] = last_post[i]
                last_post[i] = at
                c[_ME_POSTS] += 1
                c[_ME_MEMES] += 1
        else:
            for e in range(in_indptr[i], in_indptr[i + 1]):
                seen = last_post[in_indices[e]]
                while seen >= 0 and now - post_time[seen] <= window and not full:
                    if now - post_time[seen] >= 1 and uniform(rng) < p_read:
                        meme = post_meme[seen]
                        if uniform(rng) < p_memory:
                            held = 0
                            own = last_post[i]
                            while own >= 0 and now - post_time[own] <= window:
                                held += 1
                                own = post_prev[own]
                            if held == 0:
                                meme = -1
                            else:
                                pick = randint(rng, held)
                                own = last_post[i]
                                for _ in range(pick):
                                    own = post_prev[own]
                                meme = post_meme[own]
                        if meme >= 0:
                            if c[_ME_POSTS] == capacity:
                                full = True
                            else:
                                at = c[_ME_POSTS]
                                post_meme[at] = meme
                                post_time[at] = now
                                post_author[at] = i
                                post_prev[at] = last_post[i]
                                last_post[i] = at
                                c[_ME_POSTS] += 1
                    seen = post_prev[seen]
                if full:
                    break
        if full:
            for q in range(4):
                rng[q] = saved[q]
            c[_ME_POSTS] = posts_before
            c[_ME_MEMES] = memes_before
            last_post[i] = last_before
            c[_ME_FULL] = 1
            return done
    return count


def _meme_check(spec: ModelSpec, p: Params) -> None:
    if float(p["t_w"]) <= 0:
        raise ValueError(f"{spec.id}: the time window t_w must be positive")


def _meme_prepare(spec: ModelSpec, graph: Any, p: Params) -> dict[str, Any]:
    window = math.floor(float(p["t_w"]) * graph.n_nodes)
    if window < 1:
        raise ValueError(f"{spec.id}: the time window t_w is shorter than one agent selection "
                         f"(1/{graph.n_nodes} of a time unit), so nothing would ever be seen")
    return {"window": window}


def _meme_begin(state: SteppedState, init: InitSpec) -> None:
    n = state.compiled.graph.n_nodes
    rng = generator(state.seed)
    room = max(1024, 4 * n)
    state.data.update(
        kernel_rng=seed_state(np.uint64(rng.integers(0, 2**63))),
        post_meme=np.empty(room, np.int64), post_time=np.empty(room, np.int64),
        post_prev=np.empty(room, np.int64), post_author=np.empty(room, np.int64),
        last_post=np.full(n, -1, np.int64), c=np.zeros(3, np.int64),
        dropped=0, counted=0, posts=0, new_posts=0,
        agent_posts=np.zeros(n, np.int64),
        meme_posts=np.zeros(1024, np.int64), meme_last=np.full(1024, -2, np.int64),
        meme_run=np.zeros(1024, np.int64), meme_life=np.zeros(1024, np.int64),
        row=[0.0, float("nan"), 0.0, 0.0])


def _meme_make_room(d: dict[str, Any], now: int, window: int) -> None:
    """Drop the posts nobody can see any more from the front of the log; double
    the log if that leaves it more than a quarter full."""
    c = d["c"]
    used = int(c[_ME_POSTS])
    keep_from = int(np.searchsorted(d["post_time"][:used], now - window, side="left"))
    keep_from = min(keep_from, d["counted"])  # posts not yet counted in the statistics stay
    if keep_from > 0:
        for name in ("post_meme", "post_time", "post_author"):
            d[name][:used - keep_from] = d[name][keep_from:used]
        prev = d["post_prev"][keep_from:used] - keep_from
        d["post_prev"][:used - keep_from] = np.where(prev < 0, -1, prev)
        last = d["last_post"] - keep_from
        d["last_post"][:] = np.where(last < 0, -1, last)
        c[_ME_POSTS] = used - keep_from
        d["counted"] -= keep_from
        d["dropped"] += keep_from
    if c[_ME_POSTS] > d["post_meme"].size // 4:
        for name in ("post_meme", "post_time", "post_prev", "post_author"):
            d[name] = np.concatenate([d[name], np.empty_like(d[name])])


def _meme_count(d: dict[str, Any], unit: int, n: int) -> None:
    """Add the posts made in time unit ``unit`` to the statistics."""
    c = d["c"]
    used, memes = int(c[_ME_POSTS]), int(c[_ME_MEMES])
    new = slice(d["counted"], used)
    made = used - d["counted"]
    while d["meme_posts"].size < memes:
        for name, fill in (("meme_posts", 0), ("meme_last", -2), ("meme_run", 0), ("meme_life", 0)):
            d[name] = np.concatenate([d[name], np.full(d[name].size, fill, np.int64)])
    which, counts = np.unique(d["post_meme"][new], return_counts=True)
    d["meme_posts"][which] += counts
    # lifetime: the longest run of consecutive time units with a post about the meme
    run = np.where(d["meme_last"][which] == unit - 1, d["meme_run"][which] + 1, 1)
    d["meme_run"][which] = run
    d["meme_life"][which] = np.maximum(d["meme_life"][which], run)
    d["meme_last"][which] = unit
    d["agent_posts"] += np.bincount(d["post_author"][new], minlength=n)
    born = memes - d["new_posts"]  # every new meme is one post
    d["posts"] += made
    d["new_posts"] = memes
    d["counted"] = used
    d["row"] = [made / n, born / made if made else float("nan"), float(which.size), 0.0]


def _meme_step(state: SteppedState) -> str | None:
    d, p, graph = state.data, state.compiled.params, state.compiled.graph
    n, window = graph.n_nodes, int(state.compiled.data["window"])
    c = d["c"]
    first, left = state.step * n + 1, n
    while left > 0:
        done = _meme_selections(first, left, graph.in_indptr, graph.in_indices, float(p["p_n"]),
                                float(p["p_r"]), float(p["p_m"]), window, d["post_meme"], d["post_time"],
                                d["post_prev"], d["post_author"], d["last_post"], d["kernel_rng"], c)
        first += done
        left -= done
        if c[_ME_FULL]:
            _meme_make_room(d, first, window)
            if c[_ME_POSTS] > MEME_MAX_POSTS_PER_AGENT * n:
                break
    _meme_count(d, state.step, n)
    now = (state.step + 1) * n
    used = int(c[_ME_POSTS])
    seen_from = int(np.searchsorted(d["post_time"][:used], now + 1 - window, side="left"))
    d["row"][3] = float(np.unique(d["post_meme"][seen_from:used]).size)
    state.time = float(state.step + 1)
    return "size-limit" if left > 0 else None


def _meme_row(state: SteppedState) -> list[float]:
    return list(state.data["row"])


def _meme_scalars(state: SteppedState) -> dict[str, Any]:
    d = state.data
    n, units = d["agent_posts"].size, state.step
    memes = int(d["new_posts"])
    posts, life = d["meme_posts"][:memes], d["meme_life"][:memes]
    nan = float("nan")
    return {"n_agents": int(n), "time_units": int(units), "posts": int(d["posts"]), "memes": memes,
            "posts_per_agent_per_unit": d["posts"] / (n * units) if units else nan,
            "share_of_new_memes": memes / d["posts"] if d["posts"] else nan,
            "mean_posts_per_meme": float(posts.mean()) if memes else nan,
            "largest_meme_posts": int(posts.max()) if memes else 0,
            "share_of_memes_posted_once": float(np.count_nonzero(posts == 1) / memes) if memes else nan,
            "mean_meme_lifetime": float(life.mean()) if memes else nan,
            "longest_meme_lifetime": int(life.max()) if memes else 0,
            "most_active_agent_posts": int(d["agent_posts"].max())}


def _meme_node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    units = max(state.step, 1)
    return {"posts": d["agent_posts"].copy(), "posts_per_unit": d["agent_posts"] / units}


def meme_statistics(state: SteppedState) -> dict[str, NDArray[np.int64]]:
    """Posts and lifetime (longest run of consecutive time units with a post) of every meme so far."""
    d = state.data
    memes = int(d["new_posts"])
    return {"posts": d["meme_posts"][:memes].copy(), "lifetime": d["meme_life"][:memes].copy()}


MODELS.update({
    "information-cascade": AgentModel(
        series=("adopters", "public belief that the value is high", "cascade (1 up, -1 down)"),
        check=_cascade_check, begin=_cascade_begin, step=_cascade_step, row=_cascade_row,
        scalars=_cascade_scalars, node=_cascade_node),
    "civil-violence": AgentModel(
        series=("active agents", "jailed agents", "quiet agents"),
        check=_cv_check, begin=_cv_begin, step=_cv_step, row=_cv_row,
        scalars=_cv_scalars, node=_cv_node, init_modes=()),
    "meme-competition": AgentModel(
        series=("posts per agent", "share of posts about new memes", "memes posted about",
                "memes in circulation"),
        check=_meme_check, begin=_meme_begin, step=_meme_step, row=_meme_row,
        scalars=_meme_scalars, node=_meme_node, substrates=("static",), prepare=_meme_prepare,
        directed=True, init_modes=()),
})
