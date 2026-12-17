"""Model adapters for calibration: one interface for deterministic ODEs and stochastic UNDE models.

Every adapter is a :class:`CalibrationModel`: named free parameters with finite search
bounds (and where each bound came from), fixed parameters, and
``simulate(theta, t, rng_seed)`` returning latent states as **fractions of the
population** on the uniform grid ``t``.

* :class:`ReferenceODE` — the USDE reference systems ``km-sir`` and ``km-seir``;
* :class:`CandidateODE` — a stored :class:`~usde.candidates.CandidateModel` of kind ``ode``;
* :class:`UndeStochastic` — UNDE PM-003 (SIR) or PM-005 (SEIR) on a network: the mean
  of ``R`` seeded ``unde.ensemble`` realisations with **common random numbers** (the
  same seeds for every parameter value, so that differences between parameter values
  are not masked by Monte Carlo noise). The network is one of

  - :class:`KnownNetwork` — a given UNDE ``StaticGraph``;
  - :class:`MeanField` — no network: the well-mixed ODE is fitted instead
    (``beta_mf = beta * mean degree``), and the result says so;
  - :class:`GraphFamily` — nuisance sampling: realisation ``r`` runs on its own graph
    drawn (seeded) from a generator family, so the fitted ``beta`` is conditional on
    the family, never on one network.

No adapter ever reports a network as identified.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from ...candidates import CandidateModel
from ...expressions import Expr
from ...reference import systems as ref
from ...simulation.ode import integrate, ode_rhs

FloatArray = NDArray[np.float64]

#: stated default search bounds of a rate (per time unit) when nothing better is known
DEFAULT_RATE_BOUNDS: tuple[float, float] = (1e-3, 10.0)
DEFAULT_RATE_ORIGIN = "stated default for a rate: 1e-3 to 10 per time unit"
#: initial infectious fraction
I0_BOUNDS: tuple[float, float] = (1e-6, 0.5)
I0_ORIGIN = "stated default for an initial fraction: 1e-6 to 0.5"
#: ODE integration (looser than the reference simulations, for speed; well below data noise)
ODE_METHOD = "LSODA"
ODE_RTOL = 1e-7
ODE_ATOL = 1e-10

UNDE_MODELS: dict[str, dict[str, Any]] = {
    "PM-003": {"name": "SIR on a network", "states": ("S", "I", "R"), "rates": ("beta", "gamma"),
               "reference": "km-sir"},
    "PM-005": {"name": "SEIR on a network", "states": ("S", "E", "I", "R"), "rates": ("beta", "sigma", "gamma"),
               "reference": "km-seir"},
}
GRAPH_FAMILIES: tuple[str, ...] = ("erdos_renyi", "barabasi_albert", "watts_strogatz", "random_regular")


def rate_bounds_from_times(t: FloatArray) -> tuple[tuple[float, float], str]:
    """Data-derived bounds for a rate: ``[0.01 / span, 10 / median step]``.

    A rate below ``0.01 / span`` changes nothing visible within the data (its mean
    waiting time is 100 spans); a rate above ``10 / step`` acts within a tenth of a
    sampling step, which the data cannot resolve. Both bounds are stated in the result.
    """
    t = np.asarray(t, np.float64)
    span = float(t[-1] - t[0])
    step = float(np.median(np.diff(t))) if t.size > 1 else span
    if span <= 0 or step <= 0:
        return DEFAULT_RATE_BOUNDS, DEFAULT_RATE_ORIGIN
    lo, hi = 0.01 / span, 10.0 / step
    return (lo, hi), (f"data-derived: 0.01 / span ({span:g}) to 10 / median sampling step ({step:g}) "
                      "per time unit")


@runtime_checkable
class CalibrationModel(Protocol):
    """What the fitting code needs from a model."""

    #: a short label, e.g. ``reference:km-sir``
    label: str
    #: free parameters, in a fixed order
    param_names: list[str]
    #: finite search bounds of each free parameter
    bounds: dict[str, tuple[float, float]]
    #: where each bound came from
    bound_origin: dict[str, str]
    #: parameters held at a value
    fixed: dict[str, float]
    #: True when simulate does not depend on the seed
    deterministic: bool

    def simulate(self, theta: Mapping[str, float], t: FloatArray, rng_seed: int) -> dict[str, FloatArray]:
        """Latent states as fractions of the population at the uniform grid ``t``."""
        ...

    def growth_rate(self, theta: Mapping[str, float]) -> float | None:
        """The early-epidemic exponential growth rate implied by ``theta``, if the model defines one."""
        ...

    #: the transmission parameter solved from a growth rate when the growth rate is profiled
    growth_parameter: str

    def rate_for_growth(self, r: float, theta: Mapping[str, float]) -> float | None:
        """The value of :attr:`growth_parameter` that gives growth rate ``r`` with the other values of ``theta``."""
        ...

    def describe(self) -> dict[str, Any]:
        """What the model is and what it assumes (stored in the result)."""
        ...


def _check_override(names: Sequence[str], fixed: Mapping[str, float], bounds: Mapping[str, Sequence[float]]) -> None:
    unknown = (set(fixed) | set(bounds)) - set(names)
    if unknown:
        raise ValueError(f"unknown parameter(s) {sorted(unknown)}; the model has {list(names)}")
    for k, b in bounds.items():
        if len(b) != 2 or not (np.isfinite(b[0]) and np.isfinite(b[1])) or not b[0] < b[1]:
            raise ValueError(f"bounds of {k!r} must be two finite numbers, low < high")


class _Base:
    label: str
    param_names: list[str]
    bounds: dict[str, tuple[float, float]]
    bound_origin: dict[str, str]
    fixed: dict[str, float]
    deterministic: bool = True

    def _setup(self, all_params: Sequence[str], defaults: Mapping[str, tuple[tuple[float, float], str]],
               fixed: Mapping[str, float] | None, bounds: Mapping[str, Sequence[float]] | None) -> None:
        fixed = dict(fixed or {})
        user = dict(bounds or {})
        _check_override(all_params, fixed, user)
        self.fixed = {k: float(v) for k, v in fixed.items()}
        self.param_names = [p for p in all_params if p not in self.fixed]
        self.bounds, self.bound_origin = {}, {}
        for p in self.param_names:
            if p in user:
                self.bounds[p] = (float(user[p][0]), float(user[p][1]))
                self.bound_origin[p] = "user option"
            else:
                self.bounds[p], self.bound_origin[p] = defaults[p]

    def full(self, theta: Mapping[str, float]) -> dict[str, float]:
        out = dict(self.fixed)
        out.update({k: float(v) for k, v in theta.items()})
        return out

    def growth_rate(self, theta: Mapping[str, float]) -> float | None:
        return None

    growth_parameter: str = "beta"

    def rate_for_growth(self, r: float, theta: Mapping[str, float]) -> float | None:
        return None


def _sir_like_growth(states: Sequence[str], p: Mapping[str, float], s0: float, contact: float) -> float | None:
    """Early growth rate of SIR (``contact - gamma``) or SEIR (root of ``(r + sigma)(r + gamma) = sigma contact``)."""
    if "gamma" not in p:
        return None
    if "E" in states:
        sigma, gamma = p.get("sigma"), p["gamma"]
        if sigma is None:
            return None
        disc = (sigma - gamma) ** 2 + 4.0 * sigma * contact
        return float(0.5 * (-(sigma + gamma) + np.sqrt(disc)))
    return float(contact - p["gamma"])


def _contact_for_growth(states: Sequence[str], r: float, p: Mapping[str, float]) -> float | None:
    """The contact rate (beta times its factor) that gives growth rate ``r``: ``r + gamma`` (SIR) or
    ``(r + sigma)(r + gamma) / sigma`` (SEIR)."""
    gamma = p.get("gamma")
    if gamma is None:
        return None
    if "E" in states:
        sigma = p.get("sigma")
        if sigma is None or sigma <= 0:
            return None
        return float((r + sigma) * (r + gamma) / sigma)
    return float(r + gamma)


class ReferenceODE(_Base):
    """A USDE reference system (``km-sir`` or ``km-seir``) with a fitted initial infectious fraction ``i0``.

    Start: ``S = 1 - i0``, ``I = i0``, every other state 0. Integration with
    :func:`usde.simulation.ode.integrate` (LSODA, rtol 1e-7).
    """

    SUPPORTED = ("km-sir", "km-seir")

    def __init__(self, system_id: str, *, fixed: Mapping[str, float] | None = None,
                 bounds: Mapping[str, Sequence[float]] | None = None,
                 rate_bounds: tuple[tuple[float, float], str] | None = None) -> None:
        if system_id not in self.SUPPORTED:
            raise ValueError(f"reference system {system_id!r} cannot be calibrated; supported: {self.SUPPORTED}")
        self.system = ref.get(system_id)
        self.label = f"reference:{system_id}"
        self.deterministic = True
        rb = rate_bounds or (DEFAULT_RATE_BOUNDS, DEFAULT_RATE_ORIGIN)
        rates = list(self.system.params)
        defaults = {k: rb for k in rates}
        defaults["i0"] = (I0_BOUNDS, I0_ORIGIN)
        self._setup([*rates, "i0"], defaults, fixed, bounds)
        self._trees = self.system.trees()

    def simulate(self, theta: Mapping[str, float], t: FloatArray, rng_seed: int = 0) -> dict[str, FloatArray]:
        p = self.full(theta)
        i0 = p.pop("i0")
        states = self.system.states
        y0 = np.array([1.0 - i0 if s == "S" else (i0 if s == "I" else 0.0) for s in states])
        f = ode_rhs(self._trees, states, p)
        tr = integrate(f, y0, np.asarray(t, np.float64), states, method=ODE_METHOD, rtol=ODE_RTOL, atol=ODE_ATOL)
        return {s: tr.series[s] for s in states}

    def growth_rate(self, theta: Mapping[str, float]) -> float | None:
        p = self.full(theta)
        return _sir_like_growth(self.system.states, p, 1.0 - p["i0"], p["beta"] * (1.0 - p["i0"]))

    def rate_for_growth(self, r: float, theta: Mapping[str, float]) -> float | None:
        p = self.full(theta)
        c = _contact_for_growth(self.system.states, r, p)
        return None if c is None else c / (1.0 - p["i0"])

    def describe(self) -> dict[str, Any]:
        return {"kind": "reference", "id": self.system.id, "name": self.system.name, "label": self.label,
                "equations": dict(self.system.rhs), "states": list(self.system.states),
                "initial": "S = 1 - i0, I = i0, other states 0",
                "growth_rate": ("r = beta S0 - gamma" if "E" not in self.system.states else
                                "r solves (r + sigma)(r + gamma) = sigma beta S0"),
                "note": "USDE reference system (not a UNDE model); latent states are population fractions"}


class CandidateODE(_Base):
    """A stored candidate of kind ``ode``; its named parameters are the free parameters.

    Initial values: ``y0`` (one per state). When ``y0`` is not given and the states
    include ``S`` and ``I``, the start is ``S = 1 - i0``, ``I = i0`` (others 0) with ``i0``
    fitted. Bounds of a parameter: the candidate's ``low``/``high`` when finite, else
    ``[value / 100, value * 100]`` (sign kept) around its stored value, else ``[-10, 10]``.
    """

    def __init__(self, candidate: CandidateModel, *, y0: Mapping[str, float] | None = None,
                 fixed: Mapping[str, float] | None = None, bounds: Mapping[str, Sequence[float]] | None = None) -> None:
        if candidate.kind != "ode":
            raise ValueError(f"candidate {candidate.id} is {candidate.kind}; only ode candidates can be calibrated")
        self.candidate = candidate
        self.label = f"candidate:{candidate.id}"
        self.deterministic = True
        self.states = tuple(candidate.states)
        defaults: dict[str, tuple[tuple[float, float], str]] = {}
        names = []
        for prm in candidate.parameters:
            if not isinstance(prm.value, float | int | None):
                raise ValueError(f"parameter {prm.name!r} has one value per node; not supported here")
            names.append(prm.name)
            v = None if prm.value is None else float(prm.value)
            if prm.low is not None and prm.high is not None and prm.low < prm.high:
                defaults[prm.name] = ((float(prm.low), float(prm.high)), "candidate's stored low/high")
            elif v is not None and v != 0.0:
                lo, hi = sorted((v / 100.0, v * 100.0))
                defaults[prm.name] = ((lo, hi), "stored value divided and multiplied by 100")
            else:
                defaults[prm.name] = ((-10.0, 10.0), "stated default -10 to 10 (no stored value)")
        self.y0 = None if y0 is None else {k: float(v) for k, v in y0.items()}
        if self.y0 is None:
            if not {"S", "I"} <= set(self.states):
                raise ValueError("give initial values y0 for every state (states are not S, I, ...)")
            if "i0" in names:
                raise ValueError("the candidate already has a parameter named i0; give y0 explicitly")
            names.append("i0")
            defaults["i0"] = (I0_BOUNDS, I0_ORIGIN)
        else:
            missing = [s for s in self.states if s not in self.y0]
            if missing:
                raise ValueError(f"initial values missing for {missing}")
        self._setup(names, defaults, fixed, bounds)
        self._trees: dict[str, Expr] = candidate.trees()

    def simulate(self, theta: Mapping[str, float], t: FloatArray, rng_seed: int = 0) -> dict[str, FloatArray]:
        p = self.full(theta)
        if self.y0 is None:
            i0 = p.pop("i0")
            y0 = np.array([1.0 - i0 if s == "S" else (i0 if s == "I" else 0.0) for s in self.states])
        else:
            y0 = np.array([self.y0[s] for s in self.states])
        f = ode_rhs(self._trees, self.states, p)
        tr = integrate(f, y0, np.asarray(t, np.float64), self.states, method=ODE_METHOD, rtol=ODE_RTOL,
                       atol=ODE_ATOL)
        return {s: tr.series[s] for s in self.states}

    def describe(self) -> dict[str, Any]:
        return {"kind": "candidate", "id": self.candidate.id, "name": self.candidate.name, "label": self.label,
                "equations": self.candidate.describe(), "states": list(self.states),
                "initial": "S = 1 - i0, I = i0, other states 0" if self.y0 is None else self.y0,
                "note": "candidate (not a verified UNDE model)"}


# ------------------------------------------------------------------ networks


@dataclass
class KnownNetwork:
    """A given network (a UNDE ``StaticGraph``)."""

    graph: Any
    source: str = "given"

    def describe(self) -> dict[str, Any]:
        k = _degrees(self.graph)
        return {"approach": "known network", "source": self.source, "n_nodes": int(self.graph.n_nodes),
                "n_edges": int(self.graph.n_edges), "mean_degree": float(k.mean()),
                "assumes": "the given network is the contact network of the data; parameters are conditional "
                           "on it"}


@dataclass
class MeanField:
    """No network: fit the well-mixed ODE (``beta_mf = beta * mean degree``) for ``n_nodes`` individuals.

    ``mean_degree`` (optional, if known from elsewhere) converts ``beta_mf`` into an
    implied per-edge ``beta``; without it per-edge ``beta`` is not reported at all.
    """

    n_nodes: int
    mean_degree: float | None = None

    def describe(self) -> dict[str, Any]:
        return {"approach": "mean-field", "n_nodes": int(self.n_nodes), "mean_degree": self.mean_degree,
                "assumes": "a well-mixed population: every individual meets every other at the same rate "
                           "(beta_mf = beta x mean degree). The network is not identified; on a real network the "
                           "well-mixed fit misstates per-edge rates (degree heterogeneity and local depletion "
                           "change the growth rate)."}


@dataclass
class GraphFamily:
    """Nuisance sampling: realisation ``r`` runs on a graph drawn from ``generator`` with seed ``seed + r``.

    ``args_ranges`` gives each generator argument a range ``(low, high)`` from which a
    value is drawn uniformly per realisation (integers for ``m`` and ``k``); a fixed
    argument has ``low == high``.
    """

    generator: str
    n: int
    args_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    seed: int = 0

    def __post_init__(self) -> None:
        if self.generator not in GRAPH_FAMILIES:
            raise ValueError(f"unknown graph family {self.generator!r}; known: {GRAPH_FAMILIES}")
        need = {"erdos_renyi": {"mean_degree"}, "barabasi_albert": {"m"}, "watts_strogatz": {"k", "p"},
                "random_regular": {"k"}}[self.generator]
        if set(self.args_ranges) != need:
            raise ValueError(f"{self.generator} needs ranges for exactly {sorted(need)}")
        for k, (lo, hi) in self.args_ranges.items():
            if not (np.isfinite(lo) and np.isfinite(hi)) or lo > hi:
                raise ValueError(f"range of {k!r} must be finite with low <= high")

    def draw(self, r: int) -> tuple[Any, dict[str, float]]:
        """Graph ``r`` of the family and the arguments it was drawn with (deterministic in ``seed + r``)."""
        import unde

        rng = np.random.default_rng([self.seed, r])
        args: dict[str, Any] = {}
        for k, (lo, hi) in sorted(self.args_ranges.items()):
            v = float(rng.uniform(lo, hi)) if hi > lo else float(lo)
            args[k] = round(v) if k in ("m", "k") else v
        fn = getattr(unde.graphs, self.generator)
        return fn(self.n, **args, seed=self.seed * 100_003 + r), args

    def describe(self) -> dict[str, Any]:
        return {"approach": "graph family (nuisance sampling)", "generator": self.generator, "n_nodes": self.n,
                "args_ranges": {k: list(v) for k, v in self.args_ranges.items()}, "seed": self.seed,
                "assumes": "the contact network is a typical member of this family; each realisation runs on its "
                           "own seeded draw, so the parameters are conditional on the family, not on one network. "
                           "The network itself is not identified."}


@dataclass
class FittedGenerator:
    """Nuisance sampling from a FITTED generator: realisation ``r`` runs on a graph rebuilt from ``spec``
    (a D16 ``graph-generator`` candidate's ``{"generator", "args", "seed"}``) with the seed of
    ``SeedSequence([seed, r])``. Covers every generator D16 fits; the network is drawn, never identified.
    """

    spec: dict[str, Any]
    seed: int = 0
    source: str = "fitted generator"
    n: int = field(init=False)

    def __post_init__(self) -> None:
        from ...structure.generators import check_spec

        check_spec(self.spec)
        args = self.spec["args"]
        self.n = int(sum(args["sizes"])) if "sizes" in args else int(args["n"])
        if self.spec["generator"] == "directed_random":
            raise ValueError("a directed generator cannot carry an undirected epidemic model")

    def draw(self, r: int) -> tuple[Any, dict[str, float]]:
        """Graph ``r`` and the arguments it was built with (deterministic in ``seed`` and ``r``)."""
        from ...structure.generators import build_from_spec

        s = int(np.random.SeedSequence([int(self.seed), int(r)]).generate_state(1)[0])
        g = build_from_spec({"generator": self.spec["generator"], "args": dict(self.spec["args"]), "seed": s})
        return g, {"seed": float(s)}

    def describe(self) -> dict[str, Any]:
        return {"approach": "fitted generator (nuisance sampling)", "source": self.source,
                "generator": self.spec["generator"], "args": dict(self.spec["args"]), "n_nodes": self.n,
                "seed": self.seed,
                "assumes": "the contact network is a typical draw from a generator FITTED to an observed graph "
                           "(a D16 candidate); each realisation runs on its own seeded draw, so the parameters "
                           "are conditional on the fitted generator. The fitted generator is a candidate, and the "
                           "network itself is not identified."}


Network = KnownNetwork | MeanField | GraphFamily | FittedGenerator


def _degrees(graph: Any) -> FloatArray:
    return np.diff(np.asarray(graph.indptr, np.int64)).astype(np.float64)


def kappa(graph: Any) -> float:
    """``<k^2> / <k>`` of a graph (the mean degree of a neighbour)."""
    k = _degrees(graph)
    m = float(k.mean())
    return float((k**2).mean() / m) if m > 0 else 0.0


class UndeStochastic(_Base):
    """UNDE PM-003 (SIR) or PM-005 (SEIR) on a network, as the mean of ``R`` seeded realisations.

    Common random numbers: ``simulate(theta, t, rng_seed)`` always runs the
    realisations with the seeds derived from ``rng_seed`` (UNDE ``ensemble`` seeds),
    and the fitting code passes the same ``rng_seed`` for every ``theta``. With
    :class:`MeanField` the adapter is the deterministic well-mixed ODE instead.

    The start is ``initial`` infectious nodes chosen afresh in each realisation (as in
    UNDE); latent states are counts divided by the number of nodes.
    """

    def __init__(self, model_id: str, network: Network, *, n_realisations: int = 20, initial: int = 10,
                 fixed: Mapping[str, float] | None = None, bounds: Mapping[str, Sequence[float]] | None = None,
                 rate_bounds: tuple[tuple[float, float], str] | None = None) -> None:
        if model_id not in UNDE_MODELS:
            raise ValueError(f"UNDE model {model_id!r} cannot be calibrated here; supported: {sorted(UNDE_MODELS)}")
        if n_realisations < 1 or initial < 1:
            raise ValueError("n_realisations and initial must be at least 1")
        self.model_id = model_id
        self.info = UNDE_MODELS[model_id]
        self.network = network
        self.n_realisations = int(n_realisations)
        self.initial = int(initial)
        self.label = f"unde:{model_id}"
        self.states: tuple[str, ...] = self.info["states"]
        rb = rate_bounds or (DEFAULT_RATE_BOUNDS, DEFAULT_RATE_ORIGIN)
        rates = list(self.info["rates"])
        self._spec_bounds = self._paramspec_bounds()
        defaults: dict[str, tuple[tuple[float, float], str]] = {}
        if isinstance(network, MeanField):
            self.deterministic = True
            n = int(network.n_nodes)
            if self.initial >= n:
                raise ValueError("initial must be smaller than the number of nodes")
            names = ["beta_mf", *rates[1:]]
            mf_origin = rb[1] + " (well-mixed contact rate beta_mf)"
            defaults["beta_mf"] = (rb[0], mf_origin)
            for k in rates[1:]:
                defaults[k] = self._bound_for(k, rb)
            self._ode = ReferenceODE(self.info["reference"], fixed={"i0": self.initial / n})
            self.growth_parameter = "beta_mf"
            self._setup(names, defaults, fixed, bounds)
        else:
            self.deterministic = False
            for k in rates:
                defaults[k] = self._bound_for(k, rb)
            self._setup(rates, defaults, fixed, bounds)
            self._graphs: list[tuple[Any, dict[str, float]]] = []
            if isinstance(network, KnownNetwork):
                self._kappa = kappa(network.graph)
                self._n = int(network.graph.n_nodes)
            else:
                self._n = int(network.n)
                self._graphs = [network.draw(r) for r in range(self.n_realisations)]
                self._kappa = float(np.mean([kappa(g) for g, _ in self._graphs]))
            if self.initial >= self._n:
                raise ValueError("initial must be smaller than the number of nodes")

    def _paramspec_bounds(self) -> dict[str, tuple[float | None, float | None]]:
        from unde.models.catalogue import SPECS

        spec = next(s for s in SPECS if s.id == self.model_id)
        return {p.name: (p.lower, p.upper) for p in spec.params}

    def _bound_for(self, name: str, rb: tuple[tuple[float, float], str]) -> tuple[tuple[float, float], str]:
        """ParamSpec lower/upper where finite and positive, else the data-derived or stated rate bound."""
        lo_s, hi_s = self._spec_bounds.get(name, (None, None))
        (lo_d, hi_d), origin = rb
        parts = []
        if lo_s is not None and np.isfinite(lo_s) and lo_s > 0:
            lo, lo_o = float(lo_s), "UNDE ParamSpec lower"
        else:
            lo, lo_o = lo_d, (f"UNDE ParamSpec lower {lo_s} is not a positive finite bound; " if lo_s is not None
                              else "") + "lower from " + origin
        if hi_s is not None and np.isfinite(hi_s):
            hi, hi_o = float(hi_s), "UNDE ParamSpec upper"
        else:
            hi, hi_o = hi_d, "UNDE ParamSpec has no upper bound; upper from " + origin
        parts = [lo_o, hi_o]
        return (lo, hi), "; ".join(parts)

    # -------------------------------------------------------------- simulate
    def simulate(self, theta: Mapping[str, float], t: FloatArray, rng_seed: int = 0) -> dict[str, FloatArray]:
        p = self.full(theta)
        t = np.asarray(t, np.float64)
        if isinstance(self.network, MeanField):
            q = {k: v for k, v in p.items() if k != "beta_mf"}
            q["beta"] = p["beta_mf"]
            return self._ode.simulate(q, t, rng_seed)
        import unde

        d = np.diff(t)
        if d.size == 0 or np.ptp(d) > 1e-6 * float(np.mean(d)):
            raise ValueError("a UNDE model is simulated on a uniform time grid")
        span = float(t[-1] - t[0])
        params = {k: p[k] for k in self.info["rates"]}
        if isinstance(self.network, KnownNetwork):
            ens = unde.ensemble(self.model_id, self.network.graph, params, n=self.n_realisations,
                                initial=self.initial, seed=int(rng_seed), max_time=span, n_grid=t.size,
                                keep_series=True)
            return {s: np.asarray(ens.series[s], np.float64).mean(axis=0) / self._n for s in self.states}
        acc = {s: np.zeros(t.size) for s in self.states}
        for r, (g, _) in enumerate(self._graphs):
            res = unde.ensemble(self.model_id, g, params, n=1, initial=self.initial,
                                seed=int(rng_seed) * 100_003 + r, max_time=span, n_grid=t.size, keep_series=True)
            for s in self.states:
                acc[s] += np.asarray(res.series[s], np.float64)[0]
        return {s: acc[s] / (self.n_realisations * self._n) for s in self.states}

    def simulate_one(self, theta: Mapping[str, float], t: FloatArray, rng_seed: int) -> dict[str, FloatArray]:
        """ONE stochastic realisation with seed ``rng_seed`` (used for predictive bands, which must
        include the variability between realisations). Graph family: graph ``rng_seed mod R``."""
        if isinstance(self.network, MeanField):
            return self.simulate(theta, t, rng_seed)
        import unde

        p = self.full(theta)
        t = np.asarray(t, np.float64)
        params = {k: p[k] for k in self.info["rates"]}
        g = (self.network.graph if isinstance(self.network, KnownNetwork)
             else self._graphs[int(rng_seed) % len(self._graphs)][0])
        res = unde.ensemble(self.model_id, g, params, n=1, initial=self.initial, seed=int(rng_seed),
                            max_time=float(t[-1] - t[0]), n_grid=t.size, keep_series=True)
        return {s: np.asarray(res.series[s], np.float64)[0] / self._n for s in self.states}

    # ---------------------------------------------------------------- growth
    def _contact(self, p: Mapping[str, float]) -> float:
        if isinstance(self.network, MeanField):
            return p["beta_mf"] * (1.0 - self.initial / self.network.n_nodes)
        return p["beta"] * (self._kappa - 2.0)

    def growth_rate(self, theta: Mapping[str, float]) -> float | None:
        p = self.full(theta)
        if not isinstance(self.network, MeanField) and "E" in self.states:
            return None  # no network growth-rate formula is used for SEIR (see describe)
        return _sir_like_growth(self.states, p, 1.0, self._contact(p))

    def rate_for_growth(self, r: float, theta: Mapping[str, float]) -> float | None:
        p = self.full(theta)
        if not isinstance(self.network, MeanField) and "E" in self.states:
            return None
        c = _contact_for_growth(self.states, r, p)
        if c is None:
            return None
        factor = (1.0 - self.initial / self.network.n_nodes) if isinstance(self.network, MeanField) \
            else self._kappa - 2.0
        return c / factor if factor > 0 else None

    def describe(self) -> dict[str, Any]:
        net = self.network.describe()
        out: dict[str, Any] = {"kind": "unde", "id": self.model_id, "name": self.info["name"], "label": self.label,
                               "states": list(self.states), "initial_infectious": self.initial,
                               "network": net}
        if isinstance(self.network, MeanField):
            out.update(simulation=f"well-mixed ODE ({self.info['reference']}) with beta_mf = beta x mean degree, "
                                  f"i0 = {self.initial}/{self.network.n_nodes}; the stochastic network model is "
                                  "NOT simulated",
                       growth_rate="r = beta_mf S0 - gamma" if "E" not in self.states else
                       "r solves (r + sigma)(r + gamma) = sigma beta_mf S0")
        else:
            out.update(simulation=f"mean of {self.n_realisations} seeded unde.ensemble realisations, common "
                                  "random numbers (the same seeds for every parameter value)",
                       n_realisations=self.n_realisations, kappa=self._kappa,
                       growth_rate=("r = beta (<k^2>/<k> - 2) - gamma (pair approximation for a locally tree-like "
                                    "network)") if "E" not in self.states else
                       "not computed: no network growth-rate formula is used for SEIR")
            if isinstance(self.network, GraphFamily | FittedGenerator):
                out["graph_args"] = [a for _, a in self._graphs]
        return out


__all__ = [
    "DEFAULT_RATE_BOUNDS", "GRAPH_FAMILIES", "UNDE_MODELS", "CalibrationModel", "CandidateODE", "FittedGenerator",
    "GraphFamily",
    "KnownNetwork", "MeanField", "Network", "ReferenceODE", "UndeStochastic", "kappa", "rate_bounds_from_times",
]
