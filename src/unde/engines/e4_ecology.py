"""Three systems of differential equations, registered in
:data:`unde.engines.e4_ode.SYSTEMS` when this module is imported.

``language-competition``  the share x of a mixed population that speaks
language X, the rest speaking Y (Abrams and Strogatz 2003, Eq. 1 with the
transition functions the source fits):

    dx/dt = (1 - x) c x^a s - x c (1 - x)^a (1 - s)

``siwr``  the SIR model with a water compartment in its scaled form (Tien and
Earn 2010, Eq. 2): shares s, i, r of a mixed population and the scaled
pathogen concentration w of the water,

    ds/dt = mu - beta_W w s - beta_I s i - mu s
    di/dt = beta_W w s + beta_I s i - gamma i - mu i
    dw/dt = xi (i - w)
    dr/dt = gamma i - mu r

``mutualistic-network``  the abundances of plant and animal species on a
two-sided network of mutualistic links (Bastolla et al. 2009, Eq. 7 of the
Methods; Eq. 1 of the Supplementary Information).  For plant i

    dN_i/dt = N_i [ alpha_i - sum_{j in P} beta_ij N_j
                    + sum_{k in A} gamma_ik N_k / (1 + h_P sum_{l in A} gamma_il N_l) ]

and the same for animals with the two groups exchanged.  The competition
matrices are of the source's mean-field type, beta_ij = beta0 (rho + (1 - rho)
delta_ij) (Supplementary Section 2), and every link of the network has the
same strength, gamma_ik = gamma0 (the source's 'soft mean field', Supplementary
Section 3.4), times the weight of the link when the network has weights.  As
in the source's own simulation (Supplementary Fig. 1), the growth rates, the
competition coefficients and the strengths can each be drawn from a uniform
distribution around these values; they are then drawn afresh for every
realisation, in this order: the growth rates of the plants and of the animals;
the competition matrix of the plants and that of the animals (diagonal, then
the pairs i < j, each pair once: the matrices are symmetric, as the source
requires); the strengths gamma_ik of the benefit to plants, link by link, then
those of the benefit to animals; last, the initial abundances.

The community relaxes to a fixed point over times much longer than its fastest
rates, so this system is integrated with LSODA (which changes to an implicit
method when the equations become stiff) at the engine's tolerances.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeSystem, Vec
from .stepped import generator

#: a species counts as present while its abundance is above this (a convention
#: of this library: in the equations an abundance never reaches zero)
PRESENT = 1e-6
#: most species (nodes) of a community: the integrator and the drawn competition
#: coefficients both need memory that grows with the square of the number
MAX_SPECIES = 2000
#: a run ends with the reason ``size-limit`` when an abundance reaches this:
#: with a handling time of 0 the benefit of mutualism is not limited, and strong
#: mutualism then makes the abundances infinite in a finite time
DIVERGED = 1e9


# ------------------------------------------------- language competition
def _language_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    c = {name: float(p[name]) for name in ("status", "exponent", "rate", "share_0")}
    if not c["exponent"] > 0:
        raise ValueError(f"{spec.id}: exponent must be greater than 0")
    return c


def _language_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    if init.mode == "random":  # the mode of a run that says nothing about its start
        x0 = shared["share_0"]
    elif init.mode == "values":
        if init.values is None or len(init.values) != 1 or not 0.0 <= init.values[0] <= 1.0:
            raise ValueError("initial values: one number between 0 and 1, the share that speaks X")
        x0 = float(init.values[0])
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return shared, np.array([x0])


def _language(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """Eq. 1 of the source with P_yx = c x^a s and P_xy = c (1 - x)^a (1 - s)."""
    # the solver's trial points may leave [0, 1] by a rounding error
    x = min(max(float(y[0]), 0.0), 1.0)
    a, s = c["exponent"], c["status"]
    return np.array([c["rate"] * ((1.0 - x) * x ** a * s - x * (1.0 - x) ** a * (1.0 - s))])


def _language_series(y: Vec, c: dict[str, Any]) -> list[float]:
    x = float(y[0])
    return [x, 1.0 - x]


def _language_summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    from ..analytic_ecology import language_tipping_point
    out: dict[str, Any] = {"start_share_x": float(arr[0, 0])}
    if c["exponent"] != 1.0 and 0.0 < c["status"] < 1.0:
        out["tipping_point"] = language_tipping_point(c["status"], c["exponent"])
    return out


SYSTEMS["language-competition"] = OdeSystem(
    "none", _language, ("share_x", "share_y"), _language_series, _language_begin, _language_prepare,
    summary=_language_summary)


# ---------------------------------------------------------------- SIWR
_SIWR_RATES = ("person_rate", "water_rate", "recovery_rate", "decay_rate", "birth_rate")
_SIWR_START = ("infected_0", "water_0", "recovered_0")


def _siwr_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    c = {name: float(p[name]) for name in (*_SIWR_RATES, *_SIWR_START)}
    if c["infected_0"] + c["recovered_0"] > 1.0:
        raise ValueError(f"{spec.id}: infected_0 + recovered_0 must not exceed 1 (they are shares of "
                         "the population; the rest is susceptible)")
    if not c["recovery_rate"] + c["birth_rate"] > 0:
        raise ValueError(f"{spec.id}: recovery_rate + birth_rate must be greater than 0")
    return c


def _siwr_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """The state is (s, i, w, r)."""
    if init.mode == "random":  # the mode of a run that says nothing about its start
        i0, w0, r0 = (shared[name] for name in _SIWR_START)
        y = np.array([1.0 - i0 - r0, i0, w0, r0])
    elif init.mode == "values":
        v = init.values
        if v is None or len(v) != 4 or min(v) < 0 or abs(v[0] + v[1] + v[3] - 1.0) > 1e-9:
            raise ValueError("initial values: the susceptible share, the infected share, the level of "
                             "the water and the recovered share, none negative, the three shares "
                             "adding up to 1")
        y = np.asarray(v, np.float64)
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return {**shared, "start": y.copy()}, y


def _siwr(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """Eq. 2 of the source."""
    s, i, w, r = y
    mu, gamma = c["birth_rate"], c["recovery_rate"]
    new = c["water_rate"] * w * s + c["person_rate"] * s * i
    return np.array([mu - new - mu * s, new - gamma * i - mu * i, c["decay_rate"] * (i - w),
                     gamma * i - mu * r])


def _siwr_series(y: Vec, c: dict[str, Any]) -> list[float]:
    return [float(x) for x in y]


def _siwr_summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    from ..analytic_ecology import siwr_final_size, siwr_growth_rate, siwr_r0
    rates = [c[name] for name in _SIWR_RATES]
    r0 = siwr_r0(rates[0], rates[1], rates[2], rates[4])
    k = int(np.argmax(arr[:, 1]))
    out: dict[str, Any] = {"r0": r0, "growth_rate": siwr_growth_rate(*rates),
                           "peak_infected": float(arr[k, 1]), "peak_time": float(times[k])}
    s0, _i0, w0, rec0 = c["start"]
    if c["birth_rate"] == 0 and c["decay_rate"] > 0 and s0 > 0:
        out["final_size_predicted"] = siwr_final_size(r0, s0, rec0, c["water_rate"] * w0 / c["decay_rate"])
    return out


SYSTEMS["siwr"] = OdeSystem("none", _siwr, ("susceptible", "infected", "water", "recovered"),
                            _siwr_series, _siwr_begin, _siwr_prepare, summary=_siwr_summary)


# ----------------------------------------------- mutualistic community
_GROUPS = ("plants", "animals")
_PER_GROUP = ("growth", "competition", "rho", "mutualism", "handling")
_SPREADS = ("growth_spread", "competition_spread", "mutualism_spread")


def _mutual_check(spec: ModelSpec, p: dict[str, Any]) -> None:
    plants = float(p["n_plants"])
    if plants != int(plants):
        raise ValueError(f"{spec.id}: n_plants must be a whole number (0: the two groups are found "
                         "from the network)")
    for group in _GROUPS:
        if float(p[f"mutualism_{group}"]) - float(p["mutualism_spread"]) < 0:
            raise ValueError(f"{spec.id}: mutualism_spread must not exceed mutualism_{group} (a "
                             "strength cannot be negative)")
        strength, rho = float(p[f"competition_{group}"]), float(p[f"rho_{group}"])
        if strength - float(p["competition_spread"]) <= 0 or rho * strength - float(p["competition_spread"]) < 0:
            raise ValueError(f"{spec.id}: competition_spread must be smaller than competition_{group} "
                             f"and not exceed rho_{group} times competition_{group} (the source "
                             "requires competition coefficients that are not negative)")


def two_groups(graph: Any, n_plants: int) -> NDArray[np.bool_]:
    """Which nodes are plants.  With ``n_plants`` above 0 the first that many
    nodes are; with 0 the groups are found from the links: in every connected
    part of the network the node with the lowest number is a plant, its
    partners are animals, their partners plants, and so on.  Raises
    ``ValueError`` when a link joins two species of the same group."""
    n = graph.n_nodes
    adjacency = graph.to_scipy().tocsr()
    if n_plants > 0:
        if n_plants >= n:
            raise ValueError(f"n_plants must be smaller than the number of nodes ({n}): there must be "
                             "at least one animal")
        plant = np.arange(n) < n_plants
    else:
        # number of links to the lowest node of the same connected part
        _count, label = connected_components(adjacency, directed=False)
        _first, roots = np.unique(label, return_index=True)
        level = dijkstra(adjacency, directed=False, indices=roots, unweighted=True, min_only=True)
        plant = np.rint(level).astype(np.int64) % 2 == 0
    row, col = adjacency.nonzero()
    same = plant[row] == plant[col]
    if same.any():
        k = int(np.flatnonzero(same)[0])
        raise ValueError(f"the network must be two-sided, every link joining a plant and an animal; "
                         f"the link between nodes {int(row[k])} and {int(col[k])} joins two species "
                         "of the same group")
    return np.asarray(plant, np.bool_)


def _mutual_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    _mutual_check(spec, p)
    n = graph.n_nodes
    if n < 2 or n > MAX_SPECIES:
        raise ValueError(f"{spec.id}: needs a network with at least two and at most {MAX_SPECIES} nodes "
                         "(one species per node)")
    if graph.directed:
        raise ValueError(f"{spec.id}: the network of mutualistic links must be undirected")
    if graph.weights is not None and np.any(np.asarray(graph.weights) < 0):
        raise ValueError(f"{spec.id}: link weights multiply the mutualistic strength and must not be negative")
    try:
        plant = two_groups(graph, int(float(p["n_plants"])))
    except ValueError as err:
        raise ValueError(f"{spec.id}: {err}") from None
    plants, animals = np.flatnonzero(plant), np.flatnonzero(~plant)
    if animals.size == 0:
        raise ValueError(f"{spec.id}: the network has no links, so there is no animal species")
    c: dict[str, Any] = {name: float(p[name]) for name in _SPREADS}
    for group in _GROUPS:
        for name in _PER_GROUP:
            c[f"{name}_{group}"] = float(p[f"{name}_{group}"])
    # links[i, k]: weight of the link between plant i and animal k (1 without weights)
    links = sparse.csr_array(graph.to_scipy().tocsr()[plants][:, animals])
    return {**c, "n": n, "plants": plants, "animals": animals, "links": links}


def _drawn_competition(rng: np.random.Generator, size: int, strength: float, rho: float,
                       spread: float) -> NDArray[np.float64]:
    """A symmetric matrix with diagonal uniform in strength +- spread and the
    other entries uniform in rho strength +- spread."""
    diagonal = rng.uniform(strength - spread, strength + spread, size)
    upper = np.triu_indices(size, k=1)
    beta = np.zeros((size, size))
    beta[upper] = rng.uniform(rho * strength - spread, rho * strength + spread, upper[0].size)
    beta += beta.T
    beta[np.diag_indices(size)] = diagonal
    return beta


def _mutual_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """Draw what is drawn (see the module docstring for the order), then the start."""
    rng = generator(seed)
    c = dict(shared)
    sizes = {"plants": c["plants"].size, "animals": c["animals"].size}
    for group in _GROUPS:
        centre, spread = c[f"growth_{group}"], c["growth_spread"]
        c[f"alpha_{group}"] = (rng.uniform(centre - spread, centre + spread, sizes[group]) if spread > 0
                               else np.full(sizes[group], centre))
    for group in _GROUPS:
        spread = c["competition_spread"]
        c[f"beta_{group}"] = (_drawn_competition(rng, sizes[group], c[f"competition_{group}"],
                                                 c[f"rho_{group}"], spread) if spread > 0 else None)
    links = c["links"]
    for group in _GROUPS:
        centre, spread = c[f"mutualism_{group}"], c["mutualism_spread"]
        factor = rng.uniform(centre - spread, centre + spread, links.data.size) if spread > 0 else centre
        gamma = sparse.csr_array((links.data * factor, links.indices, links.indptr), shape=links.shape)
        # the benefit to an animal is indexed animal by plant
        c[f"gamma_{group}"] = gamma if group == "plants" else sparse.csr_array(gamma.T)
    n = c["n"]
    if init.mode == "values":
        if (init.values is None or len(init.values) != n or min(init.values) < 0
                or max(init.values) >= DIVERGED):
            raise ValueError(f"initial values: the abundance of every species, one per node ({n}), "
                             f"none negative and all below {DIVERGED:g}")
        y = np.asarray(init.values, np.float64).copy()
    elif init.mode == "random":
        # the source's Supplementary Fig. 1: uniform between 0 and 1
        y = rng.uniform(0.0, 1.0, n)
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return c, y


def _per_capita(own: Vec, other: Vec, c: dict[str, Any], group: str) -> Vec:
    """Growth rate per individual of the species of one group (the bracket of Eq. 7)."""
    beta = c[f"beta_{group}"]
    if beta is None:
        strength, rho = c[f"competition_{group}"], c[f"rho_{group}"]
        competition = strength * (rho * own.sum() + (1.0 - rho) * own)
    else:
        competition = beta @ own
    benefit = c[f"gamma_{group}"] @ other
    return np.asarray(c[f"alpha_{group}"] - competition + benefit / (1.0 + c[f"handling_{group}"] * benefit))


def _mutual(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    # the solver's trial points may dip a rounding error below zero
    plants, animals = np.maximum(y[c["plants"]], 0.0), np.maximum(y[c["animals"]], 0.0)
    out = np.empty_like(y)
    out[c["plants"]] = plants * _per_capita(plants, animals, c, "plants")
    out[c["animals"]] = animals * _per_capita(animals, plants, c, "animals")
    return out


def _mutual_limit(t: float, y: Vec, c: dict[str, Any]) -> float:
    return DIVERGED - float(y.max())


def _mutual_series(y: Vec, c: dict[str, Any]) -> list[float]:
    plants, animals = y[c["plants"]], y[c["animals"]]
    return [float(plants.sum()), float(animals.sum()), float(np.count_nonzero(plants > PRESENT)),
            float(np.count_nonzero(animals > PRESENT))]


def _mutual_summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    # how far the recorded totals still moved over the last tenth of the run
    back = min(arr.shape[0] - 1, max(1, arr.shape[0] // 10))
    return {"n_plants": int(c["plants"].size), "n_animals": int(c["animals"].size),
            "species_present": float(arr[-1, 2] + arr[-1, 3]),
            "late_change": float(np.abs(arr[-1, :2] - arr[-1 - back, :2]).max())}


def _mutual_node(y: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    n = c["n"]
    animal = np.zeros(n, np.int8)
    animal[c["animals"]] = 1
    growth = np.empty(n)
    growth[c["plants"]], growth[c["animals"]] = c["alpha_plants"], c["alpha_animals"]
    partners = np.zeros(n, np.int64)
    partners[c["plants"]] = np.diff(c["links"].indptr)
    partners[c["animals"]] = np.bincount(c["links"].indices, minlength=c["animals"].size)
    return {"abundance": np.maximum(y, 0.0), "animal": animal, "growth_rate": growth, "partners": partners,
            "present": (y > PRESENT).astype(np.int8)}


SYSTEMS["mutualistic-network"] = OdeSystem(
    "static", _mutual, ("plant_abundance", "animal_abundance", "plants_present", "animals_present"),
    _mutual_series, _mutual_begin, _mutual_prepare, summary=_mutual_summary, node=_mutual_node,
    check=_mutual_check, method="LSODA", limit=_mutual_limit)

__all__ = ["DIVERGED", "MAX_SPECIES", "PRESENT", "two_groups"]
