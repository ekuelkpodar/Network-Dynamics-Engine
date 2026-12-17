"""Agent model of engine E12 in which agents with bounded confidence also
work on one common product.

One rule set, registered in :data:`unde.engines.e12_agent.MODELS` when this
module is imported:

* ``shared-medium``  N agents hold opinions x_i in [0, 1]; a common product
  (the medium) holds one opinion A in [0, 1].  Two kinds of interaction
  (Török, Iñiguez, Yasseri, San Miguel, Kaski, Kertész 2013):

  - agent with agent: the pair meeting of the Deffuant-Weisbuch rule set
    (:func:`unde.engines.e12_pairwise._dw_meetings`): if the two opinions
    differ by less than the tolerance, each moves a fraction of the difference
    towards the other;
  - agent with medium: an agent further than the medium's tolerance from A
    changes the medium, A -> A + mu_A (x_i - A); an agent within the tolerance
    (|x_i - A| <= eps_A) moves itself, x_i -> x_i + mu_A (A - x_i).

One step of the engine is one time step of the source: N times one random
pair of agents followed by one random agent meeting the medium.  With agent
replacement every agent is first, with probability p_new, replaced by a new
one with an opinion drawn uniformly from [0, 1].

The run ends (``absorbed``) at consensus, when every agent is within the
medium's tolerance; nobody can then move the medium again, and no agent can
leave the tolerance interval (every later move of an agent is towards the
medium or towards another agent inside the interval).  With replacement
consensus is not an end state and the run goes on to its step limit.

The start is not the source's (see the spec): three groups of agents at given
opinions, or an explicit list of opinions (init mode ``values``).  The medium
starts at an opinion drawn uniformly from [0, 1].
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e12_agent import MODELS, AgentModel, Params
from .e12_pairwise import _dw_meetings
from .rng import randint, seed_state, uniform
from .stepped import SteppedState, generator

Floats = NDArray[np.float64]

# entries of the array shared with the kernel
_A, _S, _REPLACED = range(3)


@njit(cache=True, nogil=True)
def medium_meeting(x: Floats, c: Floats, i: int, eps_a: float, mu_a: float) -> float:
    """Agent ``i`` meets the medium, whose opinion is ``c[0]``.  An agent
    further than ``eps_a`` from the medium moves the medium the fraction
    ``mu_a`` of the way towards itself; otherwise the agent moves that fraction
    of the way towards the medium.  Returns the distance the medium moved."""
    diff = x[i] - c[_A]
    if abs(diff) > eps_a:
        moved = mu_a * diff
        c[_A] += moved
        return float(abs(moved))
    x[i] -= mu_a * diff
    return 0.0


@njit(cache=True, nogil=True)
def time_step(x: Floats, c: Floats, rng: NDArray[np.uint64], eps_t: float, mu_t: float,
              eps_a: float, mu_a: float, p_new: float) -> float:
    """One time step: replacement of agents (if ``p_new`` > 0), then N times a
    random pair of agents followed by a random agent meeting the medium.
    ``c`` holds the medium's opinion, the summed changes of the medium and the
    number of agents replaced.  Returns the summed changes of this step."""
    n = x.size
    if p_new > 0.0:
        for i in range(n):
            if uniform(rng) < p_new:
                x[i] = uniform(rng)
                c[_REPLACED] += 1.0
    first = np.empty(1, np.int64)
    second = np.empty(1, np.int64)
    moved = 0.0
    for _ in range(n):
        i = randint(rng, n)
        j = randint(rng, n - 1)
        if j >= i:
            j += 1
        first[0] = i
        second[0] = j
        _dw_meetings(x, first, second, eps_t, mu_t)
        moved += medium_meeting(x, c, randint(rng, n), eps_a, mu_a)
    c[_S] += moved
    return moved


def outside_tolerance(x: Floats, medium: float, eps_a: float) -> int:
    """Number of agents further than ``eps_a`` from the medium."""
    return int(np.count_nonzero(np.abs(x - medium) > eps_a))


def three_groups(n: int, share_low: float, share_high: float, low: float, middle: float,
                 high: float) -> Floats:
    """Opinions of ``n`` agents in three groups: round(share_low n) agents at
    ``low``, round(share_high n) at ``high`` and the rest at ``middle``."""
    k_low, k_high = round(share_low * n), round(share_high * n)
    if k_low + k_high > n:
        raise ValueError("the two outer groups together have more agents than there are")
    x = np.full(n, middle, np.float64)
    x[:k_low] = low
    x[k_low:k_low + k_high] = high
    return x


def _check(spec: ModelSpec, p: Params) -> None:
    if not 0.0 < float(p["eps_T"]):
        raise ValueError(f"{spec.id}: the tolerance between agents eps_T must be positive")
    if not 0.0 < float(p["mu_T"]) <= 0.5:
        raise ValueError(f"{spec.id}: the convergence parameter between agents mu_T must be above 0 "
                         "and at most 0.5")
    for name in ("eps_A", "mu_A", "p_new", "share_low", "share_high", "position_low",
                 "position_mainstream", "position_high"):
        if not 0.0 <= float(p[name]) <= 1.0:
            raise ValueError(f"{spec.id}: {name} must lie between 0 and 1")
    if float(p["share_low"]) + float(p["share_high"]) > 1.0:
        raise ValueError(f"{spec.id}: share_low and share_high together must not exceed 1")
    if not float(p["position_low"]) <= float(p["position_mainstream"]) <= float(p["position_high"]):
        raise ValueError(f"{spec.id}: the three positions must be in ascending order "
                         "(position_low, position_mainstream, position_high)")


def _begin(state: SteppedState, init: InitSpec) -> None:
    p = state.compiled.params
    rng = generator(state.seed)
    if init.mode == "values":
        x = np.asarray(init.values, np.float64)
        if x.ndim != 1 or x.size == 0 or not np.all((x >= 0.0) & (x <= 1.0)):
            raise ValueError("initial opinions must be a non-empty list of numbers between 0 and 1")
        x = x.copy()
    elif init.mode == "random":
        x = three_groups(int(init.count), float(p["share_low"]), float(p["share_high"]),
                         float(p["position_low"]), float(p["position_mainstream"]),
                         float(p["position_high"]))
    else:
        raise ValueError("this model starts from a number of agents placed in three groups (init mode "
                         "'random' with the number of agents) or from a list of opinions ('values')")
    if x.size < 2:
        raise ValueError("needs at least two agents")
    medium = float(rng.random())
    c = np.array([medium, 0.0, 0.0])
    fixed = float(p["p_new"]) == 0.0
    agreed = outside_tolerance(x, medium, float(p["eps_A"])) == 0
    state.data.update(x=x, x0=x.copy(), c=c, medium0=medium, fixed=fixed,
                      rng=seed_state(np.uint64(rng.integers(0, 2**63))),
                      consensus_at=0 if agreed else -1, conflict_steps=0, conflict_periods=0,
                      in_conflict=False)


def _step(state: SteppedState) -> str | None:
    d, p = state.data, state.compiled.params
    if d["fixed"] and d["consensus_at"] >= 0:
        return "absorbed"
    eps_a = float(p["eps_A"])
    moved = time_step(d["x"], d["c"], d["rng"], float(p["eps_T"]), float(p["mu_T"]), eps_a,
                      float(p["mu_A"]), float(p["p_new"]))
    state.time = float(state.step + 1)
    if moved > 0.0:
        d["conflict_steps"] += 1
        if not d["in_conflict"]:
            d["conflict_periods"] += 1
    d["in_conflict"] = moved > 0.0
    if d["consensus_at"] < 0 and outside_tolerance(d["x"], float(d["c"][_A]), eps_a) == 0:
        d["consensus_at"] = state.step + 1  # the first consensus (with replacement it need not last)
    return "absorbed" if d["fixed"] and d["consensus_at"] >= 0 else None


def _row(state: SteppedState) -> list[float]:
    d = state.data
    x, medium = d["x"], float(d["c"][_A])
    return [medium, float(d["c"][_S]),
            outside_tolerance(x, medium, float(state.compiled.params["eps_A"])) / x.size,
            float(np.median(x))]


def _scalars(state: SteppedState) -> dict[str, Any]:
    d = state.data
    x, medium = d["x"], float(d["c"][_A])
    out = outside_tolerance(x, medium, float(state.compiled.params["eps_A"]))
    reached = int(d["consensus_at"]) >= 0
    return {"n_agents": int(x.size), "consensus": int(out == 0), "consensus_reached": int(reached),
            "relaxation_time": float(d["consensus_at"]) if reached else float("nan"),
            "medium": medium, "initial_medium": float(d["medium0"]),
            "cumulative_conflict": float(d["c"][_S]), "agents_outside_tolerance": out,
            "median_opinion": float(np.median(x)), "agents_replaced": int(d["c"][_REPLACED]),
            "conflict_steps": int(d["conflict_steps"]), "conflict_periods": int(d["conflict_periods"]),
            "steps": int(state.step)}


def _node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    return {"initial_opinion": d["x0"].copy(), "final_opinion": d["x"].copy()}


MODELS["shared-medium"] = AgentModel(
    series=("opinion of the medium", "cumulative conflict S", "share of agents outside the medium's tolerance",
            "median opinion of the agents"),
    check=_check, begin=_begin, step=_step, row=_row, scalars=_scalars, node=_node)
