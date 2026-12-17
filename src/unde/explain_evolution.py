"""Explanations for the Bouchaud trap model (PM-286), the Jain-Krishna
autocatalytic network (PM-210) and the Tangled Nature model (PM-209).

:mod:`unde.explain` asks this module; each function returns ``None`` (or
nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic_evolution as closed
from .spec import CatalyticNetworkRule, ModelSpec, TangledNatureRule, TrapHoppingRule


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, TrapHoppingRule):
        s, x, tau0 = _sym(spec, rule.states), _sym(spec, rule.exponent), _sym(spec, rule.shortest)
        tw = _sym(spec, rule.waiting_time)
        return [
            f"There is no network to supply: the model follows one system that is always in one "
            f"of {s} states. Each state is a trap: once in it, the system stays for a while and "
            "then hops out.",
            f"Every trap has its own lifetime, fixed for the whole run. Lifetimes are at least "
            f"{tau0} and long ones are common: the chance that a trap's lifetime exceeds a value "
            f"falls as that value to the power -{x}. When {x} is below 1 the average lifetime is "
            "infinite.",
            "The system leaves a trap at a constant rate of 1 / lifetime, so the stay is random "
            "with the lifetime as its mean. It then lands in one of the other traps, all equally "
            "likely. It starts in a trap picked at random.",
            f"The waiting time {tw} changes nothing in the hopping. It is the moment at which the "
            "run notes which trap the system is in, so that it can report how much longer the "
            "system stays there. That this delay grows with the waiting time is what aging means.",
            "The hopping has no end of its own, so the model needs a time limit: the run stops "
            "there, or after 100,000 hops if that comes first. One run is one system; use an "
            "ensemble for shares and distributions.",
        ]
    if isinstance(rule, CatalyticNetworkRule):
        s, m = _sym(spec, rule.species), _sym(spec, rule.links_per_node)
        return [
            f"There is no network to supply: the model starts with {s} species and a random "
            f"directed graph. A link from species j to species i means that j catalyses the "
            f"production of i. Each possible link is present with probability {m} / ({s} - 1), so "
            f"a species has {m} catalysts on average. No species catalyses itself.",
            "Between two changes of the graph the populations grow: the population of a species "
            "grows at a rate equal to the summed populations of its catalysts. What matters is "
            "each species' share of the total, which settles to fixed values. A species' share "
            "is its fitness. The engine computes these final shares exactly, starting from equal "
            "populations.",
            "One step: among the species with the smallest share, one is picked at random. All "
            "its links, in and out, are removed and replaced by new random links with the same "
            "probability as at the start. In effect the least fit species is replaced by a new "
            "one. (With selection set to 'random' any species can be picked; this is the "
            "comparison case of the source.)",
            "An autocatalytic set is a group of species in which every member has a catalyst "
            "inside the group; the smallest is two species that catalyse each other. While the "
            "graph has none, only the species at the ends of the longest chains have a share. "
            "Once a set exists, its members and the species they feed take all the population, so "
            "they are never the ones replaced: the set cannot be destroyed until it spans the "
            "whole graph.",
            "The process has no end of its own: the run lasts for the number of graph updates set "
            "as the step limit (7000 if none is set, as in the source's figures).",
        ]
    if isinstance(rule, TangledNatureRule):
        genes, mu, kill = _sym(spec, rule.genes), _sym(spec, rule.crowding), _sym(spec, rule.kill)
        mut, c, theta = _sym(spec, rule.mutation), _sym(spec, rule.coupling_range), _sym(spec, rule.coupled_share)
        n0 = _sym(spec, rule.initial_population)
        return [
            f"There is no network to supply. Every individual has a genome of {genes} genes, each "
            f"+1 or -1. A genome is a position in genome space; many individuals can share one.",
            f"Any two positions are coupled with probability {theta}. A coupled pair has fixed "
            f"random strengths, one for each gene and each direction, uniform between -{c} and "
            f"+{c}: how much the presence of one kind of individual helps or harms the other. "
            "The couplings never change; individuals at the same position do not affect each other.",
            f"An individual's weight H is the average, over the whole population, of the coupling "
            f"it receives (each gene's strength times the product of the two gene values), minus "
            f"{mu} times the population size. Its chance to reproduce is p_off = 1 / (1 + exp(-H)).",
            f"One time step: an individual picked at random is removed with probability {kill}. "
            "Then an individual picked at random is replaced by two copies of itself with "
            f"probability p_off. In each copy every gene changes sign with probability {mut}.",
            f"The run starts with {n0} identical individuals at a random position. One step of "
            f"the run is one generation: population / {kill} time steps, the time it takes to "
            "remove everyone once on average.",
            "Reproduction is asexual. The run ends if the population dies out; otherwise it lasts "
            "for the number of generations set as the step limit (2000 if none is set).",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, TrapHoppingRule):
        return [
            "The lifetime of the current trap and the longest lifetime met so far, against time. "
            "With an exponent below 1 the longest lifetime keeps growing and stays of the order "
            "of the time elapsed: the system is always held by a trap about as old as itself.",
            "At the waiting time: the lifetime of the trap the system is in, the longest lifetime "
            "met until then, and the number of hops made.",
            "How long after the waiting time the system leaves that trap (the exit delay). If it "
            "has not left by the end of the run, the delay reported is the time observed after "
            "the waiting time and 'left trap after waiting time' is 0.",
            "In an ensemble, the share of runs still in their trap a time t after the waiting "
            "time depends on t divided by the waiting time only: older systems relax more slowly.",
            "In the results of a single run: every trap visited, with its lifetime, the number "
            "of visits and the time spent there.",
        ]
    if isinstance(rule, CatalyticNetworkRule):
        return [
            "The number of links. It stays near its starting value for a long time, then rises "
            "several-fold within a much shorter time, then fluctuates around a high level.",
            "The largest eigenvalue of the graph: 0 while there is no cycle, at least 1 from the "
            "update at which the first autocatalytic set appears.",
            "The number of species with a non-zero share of the population. After the first set "
            "appears this is the size of the dominant set and the species it feeds; it grows "
            "until it equals the number of species. Later it can drop sharply when a species "
            "that many others depend on is replaced.",
            "The updates at which the first cycle appeared and at which every species first had "
            "a share (-1 if that did not happen during the run).",
            "Per species: the final share of the population and the number of links in and out. "
            "The links of the final graph are in the results of a single run.",
        ]
    if isinstance(rule, TangledNatureRule):
        return [
            "The population against generations. Quiet periods with a large, steady population "
            "alternate with hectic periods in which it is smaller and fluctuates strongly. With "
            "the default values a quiet period lasts from hundreds to many thousands of "
            "generations: raise the step limit to see several.",
            "The number of occupied positions in genome space, and the share of the population at "
            "the most occupied one. In a quiet period a few positions hold most individuals, "
            "surrounded by short-lived mutants.",
            "The mean reproduction probability over the run. Births must balance removals, so it "
            "stays close to the removal probability.",
            "The mean and the relative fluctuation of the population over the second half of the "
            "run, and whether the population died out.",
            "In the results of a single run: the occupied positions at the end (genomes as "
            "integers whose bits are the genes) and their occupancies.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the parameters sit relative to results of the sources."""
    rule: Any = spec.rule
    out: list[str] = []
    if isinstance(rule, TrapHoppingRule):
        s, x, tau0 = float(p[rule.states]), float(p[rule.exponent]), float(p[rule.shortest])
        tw = float(p[rule.waiting_time])
        if s < 2 or x <= 0.0 or tau0 <= 0.0 or tw < 0.0:
            return out
        if x < 1.0:
            longest = tau0 * s ** (1.0 / x)
            text = (f"With an exponent of {x:.3g} the mean lifetime is infinite and the system "
                    f"ages. The longest lifetime among {s:.3g} traps is about {longest:.3g}.")
            if tw > 0.0:
                if tw < 0.01 * longest:
                    text += (f" The waiting time {tw:.3g} is far below it, so the trap occupied at "
                             f"the waiting time is still occupied a time {tw:.3g} later with "
                             f"probability about {closed.trap_persistence(tw, tw, x):.2f} "
                             "(a limit law for waiting times far above the shortest lifetime).")
                else:
                    text += (f" The waiting time {tw:.3g} is not far below it: the system has had "
                             "time to find its deepest traps and aging is interrupted.")
            out.append(text)
        elif x > 1.0:
            out.append(f"With an exponent of {x:.3g} the mean lifetime is finite, "
                       f"{x * tau0 / (x - 1.0):.3g}, and the system does not age: how long it "
                       "stays in a trap does not grow with the waiting time.")
        else:
            out.append("At an exponent of exactly 1 the mean lifetime diverges logarithmically: "
                       "the border between aging and no aging.")
        out.append("The hopping has no end of its own: set a time limit, well above the waiting "
                   "time if the exit delay is of interest.")
    if isinstance(rule, CatalyticNetworkRule):
        s, m = float(p[rule.species]), float(p[rule.links_per_node])
        if s < 2 or not 0.0 < m <= s - 1:
            return out
        scales = closed.catalytic_time_scales(int(s), m)
        out.append(f"The graph starts with about {m * s:.3g} links. The source estimates, as orders "
                   f"of magnitude, {scales['arrival']:.3g} updates until the first autocatalytic "
                   f"set appears (s / m^2) and {scales['growth']:.3g} updates for the time scale "
                   "of its growth (s / m).")
        if m >= 1.0:
            out.append("With one link per species or more the starting graph very likely already "
                       "contains a cycle, so there is no waiting period.")
    if isinstance(rule, TangledNatureRule):
        mu, kill = float(p[rule.crowding]), float(p[rule.kill])
        if mu <= 0.0 or not 0.0 < kill < 1.0:
            return out
        alone = closed.tangled_single_position_population(mu, kill)
        if alone > 0.0:
            out.append(f"A population at a single position, with no help from others, balances at "
                       f"about {alone:.3g} individuals (ln((1 - p_kill)/p_kill)/μ). Larger "
                       "populations are held up by positions that help each other.")
        else:
            out.append("With a removal probability of one half or more a population at a single "
                       "position cannot sustain itself; it survives only through positions that "
                       "help each other.")
        out.append("One generation is population / p_kill time steps. Quiet periods can last "
                   "thousands of generations.")
    return out
