"""Explanations for the models of batch B02 on engine E1.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b01`; each
function returns ``None`` (or nothing) for every other model.
"""

from __future__ import annotations

import math
from typing import Any

from .spec import (
    BackgammonRule,
    CoherentNoiseRule,
    DependencyAgeingRule,
    DragonKingRule,
    HerdingClusterRule,
    ModelSpec,
    OperatorSpreadingRule,
    SchumpeterRule,
    SpinMarketRule,
    TriadicPercolationRule,
    VegetationFacilitationRule,
)


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, HerdingClusterRule):
        n, a, lam = (_sym(spec, rule.agents_param), _sym(spec, rule.activation_param),
                     _sym(spec, rule.liquidity_param))
        return [
            f"There is no given network: {n} traders start alone, with no links between them.",
            "At every iteration one trader is picked at random.",
            f"With probability {a} the trader decides to trade, buying or selling with equal chance. "
            "Every trader in its cluster (all traders it is joined to through links) places the same "
            "order at once, and then all links in that cluster are removed.",
            "Otherwise the trader makes a link to another trader picked at random, which can join "
            "two clusters into one.",
            f"The log price moves by the signed order size divided by {lam}.",
            f"A small {a} means many links per order, so clusters grow large and some orders are "
            "huge: the returns get fat tails.",
        ]
    if isinstance(rule, CoherentNoiseRule):
        n, f, sig, m = (_sym(spec, rule.agents_param), _sym(spec, rule.renewal_param),
                        _sym(spec, rule.stress_param), _sym(spec, rule.types_param))
        shape = ("proportional to exp(-(η/σ)^2), a Gaussian cut at 0" if rule.stress == "gaussian"
                 else "exponential, exp(-η/σ)/σ")
        return [
            f"There is no given network: {n} agents each hold {m} thresholds between 0 and 1, the "
            "stress they withstand before giving way. They start uniformly at random.",
            f"At every step a fixed share {f} of the agents, picked at random, get new random "
            "thresholds (ageing).",
            f"Then a common stress level is drawn for each of the {m} types of stress; its "
            f"distribution is {shape}, with scale {sig}.",
            "Every agent with a threshold below the stress of its type gives way and gets all its "
            "thresholds renewed. The number that give way together is the avalanche size.",
            "The agents never interact: an avalanche is many agents hit by the same stress at once.",
        ]
    if isinstance(rule, SpinMarketRule):
        j, al, t = (_sym(spec, rule.coupling_param), _sym(spec, rule.global_param),
                    _sym(spec, rule.temperature_param))
        out = [
            "Every node is a trader who buys (+1) or sells (-1). The market magnetisation M is the "
            "average of all of them.",
            "Traders are updated one at a time in random order; one step is a sweep of as many "
            "updates as there are traders.",
            f"A trader feels the field h = {j} (sum of its neighbours' choices) minus {al} times its "
            "strategy times M, and buys with probability 1 / (1 + exp(-2 h / "
            f"{t})).",
        ]
        if rule.strategy == "instant":
            out.append("Here the strategy is the trader's own choice and M enters as |M| (the "
                       "source's Eq. 4): a trader in the majority is pushed to leave it, one in the "
                       "minority to join it.")
        else:
            out.append("After each update the trader picks its strategy: fundamentalist (+1) if it "
                       "is now in the majority, which pushes it towards the minority, or chartist "
                       "(-1) if it is in the minority, which pushes it to follow the majority.")
        out.append("Copying neighbours builds ordered 'bubble' phases; the global term breaks them "
                   "up again in turbulent bursts.")
        return out
    if isinstance(rule, BackgammonRule):
        n, t = _sym(spec, rule.particles_param), _sym(spec, rule.temperature_param)
        start = ("all particles start in one box (the ground state)" if rule.start == "ground"
                 else "each particle starts in a box drawn at random")
        return [
            f"There is no given network: {n} particles sit in {n} boxes; {start}.",
            "The energy is -2 times the number of empty boxes, so emptying a box lowers it.",
            "A particle is picked at random and offered a box drawn at random. Moving it is accepted "
            f"if the energy does not rise, and otherwise with probability exp(-2 / {t}) (never at "
            f"{t} = 0).",
            f"One step is a sweep of {n} such trials.",
            "At low temperature the particles crowd into fewer boxes, but a box empties only when "
            "its last particle happens to leave, which gets rarer and rarer: relaxation becomes very "
            "slow without any energy barrier.",
        ]
    if isinstance(rule, DependencyAgeingRule):
        n, g0, g1, d, eta = (_sym(spec, rule.nodes_param), _sym(spec, rule.failure_param),
                             _sym(spec, rule.repair_param), _sym(spec, rule.damage_param),
                             _sym(spec, rule.death_param))
        how_grown = ("in proportion to its number of links" if rule.growth == "preferential"
                     else "uniformly at random")
        return [
            f"There is no given network: each run first grows an organism of {n} parts. Every new "
            "part depends on one existing part and one existing part depends on it; the existing "
            f"parts are chosen {how_grown}.",
            f"At the start a share {d} of the parts is broken.",
            f"At every step each working part breaks with probability {g0} and each broken part is "
            f"repaired with probability {g1}.",
            "Then every working part whose providers (the parts it depends on) are broken in strict "
            "majority breaks too, and this is repeated until no more parts break.",
            f"The organism dies when the share of working parts falls to {eta} or below.",
        ]
    if isinstance(rule, OperatorSpreadingRule):
        q, side = _sym(spec, rule.dimension_param), _sym(spec, rule.size_param)
        geo = (f"a chain of {side} sites" if rule.dims == 1 else f"a {side} x {side} square of sites")
        lay = ("alternately on the even and the odd bonds (a brickwork)" if rule.dims == 1 else
               "on four dimer coverings in turn, so each site meets its four neighbours once per "
               "four layers")
        return [
            f"There is no given network: {geo}, each holding a quantum spin with {q} states. Random "
            "two-site gates act at every layer, " + lay + ".",
            "Averaged over the gates, the operator that starts on the middle site becomes a classical "
            "process: each site is occupied (the operator acts there) or empty.",
            "A gate on two empty sites does nothing. Otherwise the pair becomes occupied-empty or "
            f"empty-occupied with probability 1/({q}^2 + 1) each, and fully occupied otherwise.",
            "The occupied region grows at the butterfly speed; inside it a share (q^2 - 1)/q^2 of "
            "the sites is occupied.",
            "The run stops when the operator reaches the edge of the system.",
        ]
    if isinstance(rule, TriadicPercolationRule):
        cp, cn, p, p0 = (_sym(spec, rule.positive_param), _sym(spec, rule.negative_param),
                         _sym(spec, rule.retain_param), _sym(spec, rule.initial_param))
        return [
            f"Each link of the network gets on average {cp} positive and {cn} negative regulators: "
            "nodes drawn at random that switch it on or off. At the start a share "
            f"{p0} of the links is on.",
            "At every step the nodes in the giant connected component of the links that are on "
            "become active; all other nodes are inactive.",
            "Then a link is switched off if an active node regulates it negatively, or if no active "
            f"node regulates it positively; otherwise it is on with probability {p}.",
            "Because the links decide the giant component and the giant component decides the links, "
            "its size R can settle, blink between two values, or change chaotically.",
        ]
    if isinstance(rule, SchumpeterRule):
        n, rp, rn, p, d0 = (_sym(spec, rule.goods_param), _sym(spec, rule.production_param),
                            _sym(spec, rule.destruction_param), _sym(spec, rule.innovation_param),
                            _sym(spec, rule.initial_param))
        return [
            f"There is no given network: there are {n} possible goods, and a share {d0} of them exist "
            "at the start.",
            f"Fixed random rule tables give each good on average {rp} pairs of goods that can produce "
            f"it and {rn} pairs that can drive it out of the market.",
            "At every step each good is looked at once, in random order: if more of its productive "
            "pairs than destructive pairs are fully present, it exists; if fewer, it disappears; if "
            "as many, it stays as it is.",
            f"Then, with probability {p}, its state flips: a spontaneous invention or loss.",
            "Diversity, the share of goods that exist, shows long calm plateaus broken by bursts of "
            "restructuring.",
        ]
    if isinstance(rule, DragonKingRule):
        eps = _sym(spec, rule.reinforce_param)
        strong = ("a strong node fails as soon as two of its neighbours have failed"
                  if rule.contagion == "complex" else "strong nodes never fail (the inoculation model)")
        return [
            "Every node is weak or strong; at the start all are weak.",
            "At every time step one node is picked at random. A strong node becomes weak, and the "
            "time step ends. A weak node fails.",
            f"The failure spreads: a weak node fails as soon as one neighbour has failed, and {strong}.",
            f"Then all failed nodes are repaired, and each weak node that failed becomes strong with "
            f"probability {eps}.",
            "One step of the run is N time steps. Degradation and reinforcement balance, and the "
            "network organises itself to a state with failures of all sizes"
            + (", plus failures of nearly the whole network: dragon kings." if rule.contagion == "complex"
               else "."),
        ]
    if isinstance(rule, VegetationFacilitationRule):
        m, b, dl, c, d, r, f = (_sym(spec, x) for x in (
            rule.mortality_param, rule.establishment_param, rule.global_param, rule.competition_param,
            rule.degradation_param, rule.regeneration_param, rule.facilitation_param))
        return [
            "Each node of the network is a cell of land: vegetated, empty, or degraded. At the start "
            "a share of the cells is vegetated at random.",
            f"An empty cell is colonised at rate ({dl} times the vegetation cover plus (1 - {dl}) times "
            f"the share of its vegetated neighbours) times ({b} - {c} times the cover): seeds land "
            "nearby or anywhere, and more cover means more competition.",
            f"A vegetated cell dies at rate {m} (grazing raises it); an empty cell degrades at rate {d}.",
            f"A degraded cell recovers at rate {r} + {f} times the share of its vegetated neighbours: "
            "plants help the soil next to them recover (local facilitation).",
            "Cells are updated one at a time in random order; one step of the run is one unit of time.",
            "Patches are groups of vegetated cells joined through links.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, in words, or ``None``."""
    if isinstance(rule, HerdingClusterRule):
        return [
            "One row per order; the time axis counts iterations.",
            "order size: the signed number of traders who traded together (positive for a buy).",
            "log price: the logarithm of the price, which moves by the order size over lambda.",
            "connectivity: the mean number of links per trader; largest cluster: the size of the "
            "biggest group of linked traders.",
            "Over a long run the order sizes fall off as a power law with exponent about 1.5 when "
            "a is small (Eguíluz, Zimmermann 2000, Fig. 2).",
        ]
    if isinstance(rule, CoherentNoiseRule):
        return [
            "avalanche size: how many agents gave way to the stress at this step.",
            "mean threshold: the average threshold, which rises as weak agents are removed; "
            "lowest threshold: the weakest agent left.",
            "Over a long run the avalanche sizes are flat up to about N sigma f and then fall off as "
            "a power law with exponent near 2 (Newman, Sneppen 1996, Fig. 1); large avalanches are "
            "followed by aftershocks.",
        ]
    if isinstance(rule, SpinMarketRule):
        return [
            "magnetization: the average choice M, read as a price level.",
            "return: ln|M| now minus ln|M| one sweep earlier; calm phases alternate with bursts of "
            "large returns (Bornholdt 2001, Fig. 2).",
            "chartist fraction: the share of traders in the minority; it rises in the bursts "
            "(Fig. 5).",
        ]
    if isinstance(rule, BackgammonRule):
        return [
            "energy per particle: -2 times the share of empty boxes; compare it with the exact "
            "equilibrium value u(T) (Ritort 1995, Eq. 8), which runs from -2/e at high temperature "
            "to -2 at T = 0.",
            "occupied boxes and largest box: how crowded the particles are.",
            "At T = 0 the run ends in the ground state, all particles in one box, after a time that "
            "grows like exp(0.67 N).",
        ]
    if isinstance(rule, DependencyAgeingRule):
        return [
            "vitality: the share of working parts; it falls slowly at first, by about 1.75 gamma0 per "
            "step, then collapses suddenly near the share of parts with a single provider "
            "(Vural et al., Fig. 1 and Eqs. 6 and 7).",
            "broken in this step: how many parts were lost at once.",
            "Over many runs the share of organisms still alive at each step gives the mortality "
            "curve; the scalars give the lifetime and the network's P(1) and P(1, 1).",
        ]
    if isinstance(rule, OperatorSpreadingRule):
        return [
            "occupied sites: the size of the operator.",
            "right front and left front: how far the operator reaches from the start (in 2D along "
            "the row through it). In 1D the right front moves at v_B = (q^2 - 1)/(q^2 + 1) and "
            "spreads like a random walk (Nahum et al., Eqs. 5 and 6).",
            "Averaged over many runs, q^2/(q^2 - 1) times the occupation of a site is the averaged "
            "out-of-time-order correlator.",
        ]
    if isinstance(rule, TriadicPercolationRule):
        return [
            "giant component R: the share of active nodes; plotted over p at late times it traces "
            "the orbit diagram of Sun et al. 2023 (Fig. 4).",
            "active links: the share of links that are on after the regulation.",
            "The scalars give the smallest and largest R in the second half of the run: equal for a "
            "steady state, apart for blinking or chaos.",
        ]
    if isinstance(rule, SchumpeterRule):
        return [
            "diversity: the share of goods that exist (Thurner et al., Fig. 5).",
            "active productions and destructions: rules whose pair and target all exist; the "
            "productions are the model's stand-in for GDP.",
            "goods changed: how many goods appeared or disappeared in the step.",
        ]
    if isinstance(rule, DragonKingRule):
        return [
            "One row per N time steps. weak share: the share p(t) of weak nodes, which settles after "
            "about 5N time steps (Lin et al., Fig. 1 and Fig. S5).",
            "failures and largest failure: how many failures started in these N time steps and the "
            "size of the largest.",
            "The events list every failure with its size, the size of the weak-node cluster that "
            "failed first, and whether a strong node bridging that cluster failed with it.",
            "The scalars count dragon kings (more than 99.9% of the nodes failing) after the first "
            "quarter of the run, and give the shares of strong nodes with two and three weak "
            "neighbours that the birthday-problem estimate of Eqs. S4 to S6 needs.",
        ]
    if isinstance(rule, VegetationFacilitationRule):
        return [
            "vegetation cover, empty and degraded: the shares of the three kinds of cell.",
            "largest patch: the size of the biggest group of joined vegetated cells.",
            "The events give the patch-size distribution summed over the second half of the run. With "
            "strong facilitation it is a power law (Kéfi et al., Fig. 2a, d); with weak facilitation or "
            "heavy grazing large patches are missing, a warning that the desert is near (Figs. 2 and 3).",
            "A run that loses all vegetation stops: the desert cannot recover by itself.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, params: dict[str, Any]) -> list[str]:
    """Remarks on particular parameter values."""
    out: list[str] = []
    rule = spec.rule
    if isinstance(rule, HerdingClusterRule):
        a = float(params[rule.activation_param])
        if a >= 1.0:
            out.append("With a = 1 no links are ever made: every order is placed by a single trader.")
        elif a > 0.0:
            out.append(f"The herding parameter h = 1/a - 1 is {1.0 / a - 1.0:.3g}: the expected "
                       "number of links made per order.")
    if isinstance(rule, CoherentNoiseRule):
        n, f = float(params[rule.agents_param]), float(params[rule.renewal_param])
        sigma = float(params[rule.stress_param])
        if round(f * n) == 0 and f > 0:
            out.append("f N rounds to 0 agents: no thresholds are renewed by ageing.")
        if sigma > 0 and f < math.exp(-1.0 / sigma):
            out.append("With f below e^(-1/sigma) the source finds that the power law breaks down.")
    if isinstance(rule, OperatorSpreadingRule) and rule.dims == 1:
        from .analytic_operator import operator_butterfly_speed

        q = int(float(params[rule.dimension_param]))
        out.append(f"With q = {q} the butterfly speed is {operator_butterfly_speed(q):.3f} sites per "
                   "layer; the light cone of the circuit is 1.")
    if isinstance(rule, BackgammonRule):
        from .analytic_backgammon import backgammon_static_energy

        t = float(params[rule.temperature_param])
        out.append(f"In equilibrium the energy per particle at T = {t:g} is "
                   f"{backgammon_static_energy(t):.4f} (Ritort 1995, Eq. 8)."
                   + (" Below T of about 0.17 a run takes very long to get there." if t < 0.17 else ""))
        if t == 0.0 and float(params[rule.particles_param]) > 30:
            out.append("At T = 0 reaching the ground state takes about 0.39 exp(0.67 N) sweeps: "
                       "for this N the run will stop at the step limit first.")
    if isinstance(rule, VegetationFacilitationRule) and float(params[rule.global_param]) == 1.0 \
            and float(params[rule.facilitation_param]) == 0.0:
        out.append("With delta = 1 and f = 0 nothing depends on neighbours: the shares follow the "
                   "well-mixed rate equations (vegetation_well_mixed_equilibrium).")
    if isinstance(rule, SpinMarketRule) and float(params[rule.global_param]) == 0.0:
        out.append("With alpha = 0 this is the Ising model with heat-bath updates; on a square "
                   "lattice it orders below T = 2.269.")
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, params: dict[str, Any],
             max_time: float | None) -> list[str]:
    """Reasons a run cannot start, in words."""
    out: list[str] = []
    if isinstance(rule, HerdingClusterRule):
        if float(params[rule.activation_param]) <= 0.0:
            out.append(f"{spec.name} needs a above 0: with a = 0 no trader ever places an order.")
        if float(params[rule.liquidity_param]) <= 0.0:
            out.append(f"{spec.name} needs lambda above 0.")
    return out
