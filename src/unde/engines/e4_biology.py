"""Three differential-equation systems of engine E4 from biology.  None has a
network: each follows a few aggregate quantities.

``ross-macdonald``  the share x of humans infected with a pathogen carried by
mosquitoes and the share z of mosquitoes that are infectious (Smith et al.
2012, Box 7).  The human equation is the same in every form the source lists,

    dx/dt = m a b z (1 - x) - r x,

and the mosquito equation is one of

    dz/dt = a c x (e^(-g v) - z) - g z   (Smith and McKenzie),
    dz/dt = a x (1 - z) - g z            (Aron and May, their first form),
    dz/dt = a c x (1 - z) - g z          (Anderson and May).

``vaccination-sir``  the shares S and I of a population that are susceptible
and infectious when a share p of every birth cohort is vaccinated (Bauch and
Earn 2004, Eqs. 10-11, time in mean infectious periods):

    dS/dt = f (1 - p) - R0 (1 + f) S I - f S,
    dI/dt = R0 (1 + f) S I - (1 + f) I.

The uptake p is either given or the one the source's vaccination game predicts
for a perceived relative risk r of the vaccine (its Eq. 17).

``kinase-cascade``  the 22 chemical species of the three-tier protein kinase
cascade of Huang and Ferrell (1996): ten enzyme reactions of the form
S + E <-> S.E -> P + E with mass-action rates (their Eqs. 1-10).  The rate
equations are built from the list of reactions; they are the source's
Eqs. 11-28 together with the equations of the four free enzymes that its
conservation laws (Eqs. 30, 31, 33, 35) replace.

The systems are registered in :data:`unde.engines.e4_ode.SYSTEMS`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeSystem, Vec

Arr = NDArray[np.float64]


def _start(init: InitSpec, size: int, what: str) -> Vec | None:
    """The initial values given with a run, or ``None`` when the run says
    nothing about its start."""
    if init.mode == "random":  # the mode of a run that says nothing about its start
        return None
    if init.mode != "values":
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    if init.values is None or len(init.values) != size:
        raise ValueError(f"initial values must be {what}")
    return np.asarray(init.values, np.float64)


# -------------------------------------------------------- Ross-Macdonald
ROSS_MACDONALD_FORMS = ("smith-mckenzie", "aron-may", "anderson-may")


def ross_macdonald_terms(form: str, a: float, c: float, g: float, v: float) -> tuple[float, float]:
    """(uptake, ceiling) of the mosquito equation dz/dt = uptake x (ceiling - z) - g z
    in the three forms of Smith et al. (2012), Box 7."""
    if form not in ROSS_MACDONALD_FORMS:
        raise ValueError(f"form must be one of {ROSS_MACDONALD_FORMS}")
    uptake = a if form == "aron-may" else a * c
    ceiling = math.exp(-g * v) if form == "smith-mckenzie" else 1.0
    return uptake, ceiling


def ross_macdonald_r0(m: float, a: float, b: float, c: float, g: float, v: float, r: float,
                      form: str = "smith-mckenzie") -> float:
    """Number of human cases that one case causes when nobody else is infected.

    For the Smith-McKenzie form this is the source's formula
    R0 = m a^2 b c e^(-g v) / (g r).  For the other two forms it is the same
    threshold quantity of their own equations (the product of the two rates of
    infection over the product of the two rates of loss at x = z = 0), which
    lacks the factor e^(-g v), and for the first Aron-May form also c."""
    uptake, ceiling = ross_macdonald_terms(form, a, c, g, v)
    if not (g > 0 and r > 0):
        return math.inf
    return m * a * b * uptake * ceiling / (g * r)


def ross_macdonald_endemic(m: float, a: float, b: float, c: float, g: float, v: float, r: float,
                           form: str = "smith-mckenzie") -> tuple[float, float]:
    """The steady state (x, z) with infection present, or (0, 0) when R0 <= 1.

    Own derivation from the two equations set to zero:
    x = (R0 - 1) / (R0 + u / g) and z = u x P / (g + u x), where u x (P - z) is
    the infection term of the mosquito equation."""
    uptake, ceiling = ross_macdonald_terms(form, a, c, g, v)
    r0 = ross_macdonald_r0(m, a, b, c, g, v, r, form)
    if not r0 > 1.0:
        return 0.0, 0.0
    if math.isinf(r0):
        if not g > 0:
            return 1.0, ceiling
        x = 1.0
    else:
        x = (r0 - 1.0) / (r0 + uptake / g)
    return x, uptake * x * ceiling / (g + uptake * x)


def _rm_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    c = {k: float(p[k]) for k in ("m", "a", "b", "c", "g", "v", "r", "x0")}
    if not c["g"] > 0:
        raise ValueError(f"{spec.id}: the mosquito death rate g must be positive")
    form = str(p["form"])
    uptake, ceiling = ross_macdonald_terms(form, c["a"], c["c"], c["g"], c["v"])
    return {**c, "form": form, "uptake": uptake, "ceiling": ceiling}


def _rm_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """A share x0 of the humans infected and no infectious mosquito, or the two shares given."""
    given = _start(init, 2, "two shares between 0 and 1: infected humans, infectious mosquitoes")
    if given is None:
        return shared, np.array([shared["x0"], 0.0])
    if np.any(given < 0) or np.any(given > 1):
        raise ValueError("initial values must be two shares between 0 and 1: infected humans, "
                         "infectious mosquitoes")
    return shared, given


def _rm(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    x, z = float(y[0]), float(y[1])
    return np.array([c["m"] * c["a"] * c["b"] * z * (1.0 - x) - c["r"] * x,
                     c["uptake"] * x * (c["ceiling"] - z) - c["g"] * z])


def _rm_series(y: Vec, c: dict[str, Any]) -> list[float]:
    bites = c["m"] * c["a"] * float(y[1])
    return [float(y[0]), float(y[1]), bites, c["b"] * bites]


def _rm_summary(arr: Arr, times: Arr, c: dict[str, Any]) -> dict[str, Any]:
    args = (c["m"], c["a"], c["b"], c["c"], c["g"], c["v"], c["r"], c["form"])
    x, z = ross_macdonald_endemic(*args)
    return {"R0": ross_macdonald_r0(*args),
            "vectorial_capacity": c["m"] * c["a"] ** 2 * math.exp(-c["g"] * c["v"]) / c["g"],
            "endemic_infected_humans": x, "endemic_infectious_mosquitoes": z,
            "peak_infected_humans": float(arr[:, 0].max())}


SYSTEMS["ross-macdonald"] = OdeSystem(
    "none", _rm, ("infected_humans", "infectious_mosquitoes", "inoculation_rate", "force_of_infection"),
    _rm_series, _rm_begin, _rm_prepare, summary=_rm_summary)


# ------------------------------------------------------ vaccination game
def vaccination_critical_coverage(R0: float) -> float:
    """Coverage that eliminates the disease, Bauch and Earn (2004), Eq. 12."""
    return 1.0 - 1.0 / R0 if R0 > 1.0 else 0.0


def vaccination_infection_probability(p: Any, R0: float) -> Any:
    """Probability that an unvaccinated individual is eventually infected when
    a share p is vaccinated: 1 - 1 / (R0 (1 - p)) below the critical coverage
    (Eq. 15) and 0 from there on (Appendix)."""
    cover = np.asarray(p, np.float64)
    with np.errstate(divide="ignore"):
        risk = np.where(cover < vaccination_critical_coverage(R0),
                        1.0 - 1.0 / (R0 * np.where(cover < 1.0, 1.0 - cover, 1.0)), 0.0)
    return float(risk) if risk.ndim == 0 else risk


def vaccination_equilibrium_uptake(r: float, R0: float) -> float:
    """The convergently stable Nash equilibrium of the vaccination game: the
    probability P* of vaccinating that solves pi_P* = r, Eq. 17, when
    R0 (1 - r) > 1 (Eq. 16), and 0 ('never vaccinate') otherwise."""
    return 1.0 - 1.0 / (R0 * (1.0 - r)) if R0 * (1.0 - r) > 1.0 else 0.0


def vaccination_endemic_state(p: float, R0: float, f: float) -> tuple[float, float]:
    """Steady state (S, I) of Eqs. 10-11: Eqs. 13-14 below the critical
    coverage, the disease-free state (1 - p, 0) from there on."""
    crit = vaccination_critical_coverage(R0)
    if p >= crit:
        return 1.0 - p, 0.0
    return 1.0 - crit, f * (crit - p) / (1.0 + f)


def _risk(infectious: float, c: dict[str, Any]) -> float:
    """Share of the susceptibles who are infected rather than die, at the
    current rates (the first expression of Eq. 15, with S cancelled)."""
    force = c["R0"] * (1.0 + c["f"]) * infectious
    return force / (force + c["f"]) if force > 0 else 0.0


def _vacc_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    r0, f, risk = float(p["R0"]), float(p["f"]), float(p["r"])
    if not (r0 > 0 and f > 0):
        raise ValueError(f"{spec.id}: R0 and f must be positive")
    stable = vaccination_equilibrium_uptake(risk, r0)
    uptake = stable if p["uptake"] == "equilibrium" else float(p["p"])
    return {"R0": r0, "f": f, "r": risk, "p": uptake, "equilibrium": stable}


def _vacc_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """The endemic state with nobody vaccinated, or the shares (S, I) given.

    The second component of the state is ln I: the infectious share can fall by
    many orders of magnitude between two outbreaks and has to stay positive.
    A run that starts without infection keeps I = 0 and integrates S alone."""
    given = _start(init, 2, "two shares: susceptible and infectious, non-negative, adding up to at most 1")
    if given is None:
        if not shared["R0"] > 1.0:
            raise ValueError("with R0 <= 1 the disease is not endemic without vaccination, so there "
                             "is no state to start from: give initial values (susceptible and "
                             "infectious shares)")
        s, i = vaccination_endemic_state(0.0, shared["R0"], shared["f"])
    else:
        s, i = float(given[0]), float(given[1])
        if s < 0 or i < 0 or s + i > 1.0 + 1e-12:
            raise ValueError("initial values must be two shares: susceptible and infectious, "
                             "non-negative, adding up to at most 1")
    present = i > 0
    return {**shared, "present": present}, np.array([s, math.log(i) if present else 0.0])


def _vacc(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    s = float(y[0])
    f, r0 = c["f"], c["R0"]
    if not c["present"]:
        return np.array([f * (1.0 - c["p"]) - f * s, 0.0])
    return np.array([f * (1.0 - c["p"]) - r0 * (1.0 + f) * s * math.exp(float(y[1])) - f * s,
                     (1.0 + f) * (r0 * s - 1.0)])


def _vacc_series(y: Vec, c: dict[str, Any]) -> list[float]:
    infectious = math.exp(float(y[1])) if c["present"] else 0.0
    risk = _risk(infectious, c)
    return [float(y[0]), infectious, risk, risk - c["r"]]


def _vacc_summary(arr: Arr, times: Arr, c: dict[str, Any]) -> dict[str, Any]:
    s, i = vaccination_endemic_state(c["p"], c["R0"], c["f"])
    return {"uptake": c["p"], "equilibrium_uptake": c["equilibrium"],
            "critical_coverage": vaccination_critical_coverage(c["R0"]),
            "steady_susceptible": s, "steady_infectious": i,
            "steady_infection_risk": float(vaccination_infection_probability(c["p"], c["R0"])),
            "peak_infectious": float(arr[:, 1].max())}


SYSTEMS["vaccination-sir"] = OdeSystem(
    "none", _vacc, ("susceptible", "infectious", "infection_risk", "vaccination_incentive"),
    _vacc_series, _vacc_begin, _vacc_prepare, summary=_vacc_summary)


# -------------------------------------------------------- kinase cascade
#: the 22 species, named as in Huang and Ferrell (1996): KKK is the first
#: kinase (MAPKKK), KK the second (MAPKK), K the third (MAPK); a star or -P,
#: -PP marks the activated or phosphorylated forms; a dot joins a complex
KINASE_SPECIES = (
    "KKK", "E1", "KKK.E1", "KKK*", "E2", "KKK*.E2",
    "KK", "KK.KKK*", "KK-P", "KKPase", "KK-P.KKPase", "KK-P.KKK*", "KK-PP", "KK-PP.KKPase",
    "K", "K.KK-PP", "K-P", "KPase", "K-P.KPase", "K-P.KK-PP", "K-PP", "K-PP.KPase")
#: reactions 1-10 of the source: (substrate, enzyme, complex, product)
KINASE_REACTIONS = (
    ("KKK", "E1", "KKK.E1", "KKK*"),
    ("KKK*", "E2", "KKK*.E2", "KKK"),
    ("KK", "KKK*", "KK.KKK*", "KK-P"),
    ("KK-P", "KKPase", "KK-P.KKPase", "KK"),
    ("KK-P", "KKK*", "KK-P.KKK*", "KK-PP"),
    ("KK-PP", "KKPase", "KK-PP.KKPase", "KK-P"),
    ("K", "KK-PP", "K.KK-PP", "K-P"),
    ("K-P", "KPase", "K-P.KPase", "K"),
    ("K-P", "KK-PP", "K-P.KK-PP", "K-PP"),
    ("K-PP", "KPase", "K-PP.KPase", "K-P"))
#: the conserved totals (Eqs. 29-35) and the species whose sum each one is
KINASE_TOTALS: dict[str, tuple[str, ...]] = {
    "KKK_tot": ("KKK", "KKK*", "KKK.E1", "KKK*.E2", "KK.KKK*", "KK-P.KKK*"),
    "E1_tot": ("E1", "KKK.E1"),
    "E2_tot": ("E2", "KKK*.E2"),
    "KK_tot": ("KK", "KK-P", "KK-PP", "KK.KKK*", "KK-P.KKK*", "KK-P.KKPase", "KK-PP.KKPase",
               "K.KK-PP", "K-P.KK-PP"),
    "KKPase_tot": ("KKPase", "KK-P.KKPase", "KK-PP.KKPase"),
    "K_tot": ("K", "K-P", "K-PP", "K.KK-PP", "K-P.KK-PP", "K-P.KPase", "K-PP.KPase"),
    "KPase_tot": ("KPase", "K-P.KPase", "K-PP.KPase"),
}
#: where a run starts: each total in its free, unphosphorylated species
_KINASE_START = {"KKK_tot": "KKK", "E1_tot": "E1", "E2_tot": "E2", "KK_tot": "KK",
                 "KKPase_tot": "KKPase", "K_tot": "K", "KPase_tot": "KPase"}
#: the active form of each kinase and the total it is a share of
KINASE_ACTIVE = (("KKK*", "KKK_tot"), ("KK-PP", "KK_tot"), ("K-PP", "K_tot"))

_AT = {name: i for i, name in enumerate(KINASE_SPECIES)}
_SUB, _ENZ, _CPX, _PRO = (np.array([_AT[reaction[j]] for reaction in KINASE_REACTIONS]) for j in range(4))
_N_REACTIONS = len(KINASE_REACTIONS)


def _stoichiometry() -> Arr:
    """Change of every species per unit of (net binding, catalysis) of each
    reaction: binding turns substrate and enzyme into the complex, catalysis
    turns the complex into product and enzyme."""
    matrix = np.zeros((len(KINASE_SPECIES), 2 * _N_REACTIONS))
    for i in range(_N_REACTIONS):
        matrix[_SUB[i], i] -= 1.0
        matrix[_ENZ[i], i] -= 1.0
        matrix[_CPX[i], i] += 1.0
        matrix[_CPX[i], _N_REACTIONS + i] -= 1.0
        matrix[_PRO[i], _N_REACTIONS + i] += 1.0
        matrix[_ENZ[i], _N_REACTIONS + i] += 1.0
    return matrix


_STOICHIOMETRY = _stoichiometry()
_GROSS = np.abs(_STOICHIOMETRY)


def kinase_rates(Km: Any, kcat: Any = 1.0, dissociation: float = 1.0) -> tuple[Arr, Arr, Arr]:
    """Rate constants (a, d, k) of the ten reactions from their Michaelis
    constants Km = (d + k) / a, their catalytic rates k and the ratio d / k."""
    def ten(values: Any, name: str) -> Arr:
        arr = np.atleast_1d(np.asarray(values, np.float64))
        if arr.ndim != 1 or arr.size not in (1, _N_REACTIONS):
            raise ValueError(f"{name} must be one number or one per reaction ({_N_REACTIONS})")
        if not np.all(arr > 0):
            raise ValueError(f"{name} must be positive")
        return np.array(np.broadcast_to(arr, (_N_REACTIONS,)))

    k = ten(kcat, "kcat")
    if not dissociation >= 0:
        raise ValueError("dissociation must not be negative")
    d = dissociation * k
    return (d + k) / ten(Km, "Km"), d, k


#: a rate of change smaller than this share of the reaction rates it is the
#: balance of is rounding noise
REST = 1e-13


def kinase_rhs(y: Vec, a: Arr, d: Arr, k: Arr, rest: bool = False) -> Vec:
    """Mass-action rates of change of the 22 species for reactions 1-10.

    With ``rest``: when the rate of change of every species is below the share
    ``REST`` of the sum of the reaction rates that add up to it, all rates are
    returned as exactly zero.  Near a steady state the computed rates are
    rounding noise, and a solver asked to follow that noise to tight
    tolerances can take an unbounded number of steps."""
    bound = y[_CPX]
    forward, back, made = a * y[_SUB] * y[_ENZ], d * bound, k * bound
    out: Vec = _STOICHIOMETRY @ np.concatenate((forward - back, made))
    if rest and not (np.abs(out) > REST * (_GROSS @ np.concatenate((forward + back, made)))).any():
        out[:] = 0.0
    return out


def kinase_jacobian(y: Vec, a: Arr, d: Arr, k: Arr) -> Arr:
    """Matrix of derivatives of :func:`kinase_rhs` with respect to the species."""
    jac = np.zeros((y.size, y.size))
    for i in range(_N_REACTIONS):
        s, e, c, p = int(_SUB[i]), int(_ENZ[i]), int(_CPX[i]), int(_PRO[i])
        for col, value in ((s, a[i] * y[e]), (e, a[i] * y[s]), (c, -d[i])):
            jac[s, col] -= value
            jac[e, col] -= value
            jac[c, col] += value
        jac[e, c] += k[i]
        jac[c, c] -= k[i]
        jac[p, c] += k[i]
    return jac


def kinase_start(totals: dict[str, float]) -> Vec:
    """All enzymes free and no kinase activated."""
    y = np.zeros(len(KINASE_SPECIES))
    for name, species in _KINASE_START.items():
        y[_AT[species]] = float(totals[name])
    return y


def kinase_active_shares(y: Vec, totals: dict[str, float]) -> tuple[float, float, float]:
    """Free active form of each kinase as a share of that kinase's total."""
    shares = [float(y[_AT[species]]) / totals[total] if totals[total] > 0 else 0.0
              for species, total in KINASE_ACTIVE]
    return shares[0], shares[1], shares[2]


def kinase_steady_state(totals: dict[str, float], Km: Any, kcat: Any = 1.0,
                        dissociation: float = 1.0) -> Vec:
    """Concentrations of the 22 species once nothing changes any more, reached
    by integrating the rate equations from :func:`kinase_start` until every
    rate of change is rounding noise (see :func:`kinase_rhs`).

    The path to the steady state is integrated with loose tolerances: only its
    end matters, and the end is checked on the rates themselves."""
    a, d, k = kinase_rates(Km, kcat, dissociation)
    y = kinase_start(totals)
    present = [float(v) for v in totals.values() if float(v) > 0]
    if not present:
        return y
    t0, t1 = 0.0, 1e3 / float(k.min())
    for _ in range(12):
        sol = solve_ivp(lambda t, u: kinase_rhs(u, a, d, k, True), (t0, t1), y, method="BDF",
                        jac=lambda t, u: kinase_jacobian(u, a, d, k), rtol=1e-6, atol=1e-9 * min(present))
        if not sol.success:
            raise RuntimeError(f"integration failed: {sol.message}")
        y = np.maximum(sol.y[:, -1], 0.0)
        if not np.any(kinase_rhs(y, a, d, k, True)):
            return y
        t0, t1 = t1, 10.0 * t1
    raise RuntimeError("the cascade did not reach a steady state")


def kinase_response(E1_tot: float, totals: dict[str, float], Km: Any, kcat: Any = 1.0,
                    dissociation: float = 1.0) -> tuple[float, float, float]:
    """Steady-state active shares of the three kinases for an input E1_tot."""
    full = {**totals, "E1_tot": float(E1_tot)}
    return kinase_active_shares(kinase_steady_state(full, Km, kcat, dissociation), full)


def kinase_hill(totals: dict[str, float], Km: Any, kcat: Any = 1.0, dissociation: float = 1.0,
                saturating: float = 1e6) -> list[dict[str, float]]:
    """For each kinase: the inputs E1_tot that give 10%, 50% and 90% of its
    maximal steady-state response, and the effective Hill coefficient
    n_H = log 81 / log(EC90 / EC10) of Huang and Ferrell (1996).

    The maximal response is the one at the input ``saturating``, in units of
    the largest of E2_tot and the Michaelis constants.  The response is first
    computed at inputs half a decade apart, downwards from there, until all
    three kinases are below 10% of their maximum; each level is then located
    between two such inputs."""
    reference = max(float(totals["E2_tot"]), float(np.max(np.asarray(Km, np.float64))))
    step = 0.5 * math.log(10.0)
    cache: dict[float, tuple[float, float, float]] = {}

    def response(log_input: float) -> tuple[float, float, float]:
        if log_input not in cache:
            cache[log_input] = kinase_response(math.exp(log_input), totals, Km, kcat, dissociation)
        return cache[log_input]

    grid = [math.log(saturating * reference)]
    most = response(grid[0])
    while any(response(grid[-1])[tier] >= 0.1 * most[tier] for tier in range(3)):
        if len(grid) > 80:
            raise RuntimeError("a kinase stays above 10% of its maximal response at every input tried")
        grid.append(grid[-1] - step)
    out = []
    for tier in range(3):
        level = {}
        for share in (0.1, 0.5, 0.9):
            target = share * most[tier]
            # the highest grid input at which the response is still below the target
            below = next(u for u in grid if response(u)[tier] < target)
            root = brentq(lambda u, goal=target, j=tier: response(u)[j] - goal, below, below + step,
                          xtol=1e-8, rtol=1e-12)
            level[share] = math.exp(float(root))
        out.append({"EC10": level[0.1], "EC50": level[0.5], "EC90": level[0.9],
                    "hill": math.log(81.0) / math.log(level[0.9] / level[0.1]), "maximum": most[tier]})
    return out


def _kinase_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    totals = {name: float(p[name]) for name in KINASE_TOTALS}
    try:
        a, d, k = kinase_rates(p["Km"], p["kcat"], float(p["dissociation"]))
    except ValueError as err:
        raise ValueError(f"{spec.id}: {err}") from None
    return {"totals": totals, "a": a, "d": d, "k": k}


def _kinase_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """Nothing activated and no complex formed, or the 22 concentrations given.
    Given concentrations replace the totals of the parameters."""
    n = len(KINASE_SPECIES)
    given = _start(init, n, f"{n} non-negative concentrations, in the order {', '.join(KINASE_SPECIES)}")
    if given is None:
        return shared, kinase_start(shared["totals"])
    if np.any(given < 0):
        raise ValueError(f"initial values must be {n} non-negative concentrations")
    totals = {name: float(sum(given[_AT[s]] for s in species)) for name, species in KINASE_TOTALS.items()}
    return {**shared, "totals": totals}, given


def _kinase(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    return kinase_rhs(y, c["a"], c["d"], c["k"], True)


def _kinase_jac(t: float, y: Vec, c: dict[str, Any]) -> Arr:
    return kinase_jacobian(y, c["a"], c["d"], c["k"])


def _kinase_series(y: Vec, c: dict[str, Any]) -> list[float]:
    return list(kinase_active_shares(y, c["totals"]))


def _kinase_summary(arr: Arr, times: Arr, c: dict[str, Any]) -> dict[str, Any]:
    """How far the run still was from a steady state at its end: the largest
    change of an active share over the last tenth of the run."""
    tail = arr[-max(2, arr.shape[0] // 10):]
    return {"late_change": float((tail.max(axis=0) - tail.min(axis=0)).max())}


def _kinase_species(y: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    return {"concentration": y.copy()}


SYSTEMS["kinase-cascade"] = OdeSystem(
    "none", _kinase, ("MAPKKK_active", "MAPKK_active", "MAPK_active"), _kinase_series, _kinase_begin,
    _kinase_prepare, summary=_kinase_summary, events=_kinase_species, method="Radau", jac=_kinase_jac)
