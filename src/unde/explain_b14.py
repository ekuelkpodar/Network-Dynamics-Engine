"""Explanations for the models of batch B14 (engines E8 and E11, clearing and
flow optimisation).

:mod:`unde.explain` asks this module after :mod:`unde.explain_b13`; each
function returns ``None`` for every other model.  Each model's sentences
are kept in :data:`HOW` and :data:`WATCH`, keyed by the rule's kind, as
functions of the spec and the rule.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .spec import ModelSpec

Lines = Callable[[ModelSpec, Any], list[str]]
HOW: dict[str, Lines] = {}
WATCH: dict[str, Lines] = {}


def sym(spec: ModelSpec, name: str) -> str:
    """The symbol of parameter ``name``."""
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    f = HOW.get(getattr(rule, "kind", ""))
    return None if f is None else f(spec, rule)


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not one of this module's."""
    f = WATCH.get(getattr(rule, "kind", ""))
    return None if f is None else f(spec, rule)


# ------------------------------------------------------------------ PM-536 push-relabel flow
def _pr_how(spec: ModelSpec, rule: Any) -> list[str]:
    s, t, u = (sym(spec, n) for n in (rule.source_param, rule.sink_param, rule.max_capacity_param))
    order = {"fifo": "Junctions holding overflow wait in a queue; the one at the front pushes "
                     "until it is empty or has to be raised, and junctions that start to "
                     "overflow join the back.",
             "highest": "The overflowing junction with the highest label always goes next.",
             "generic": "An overflowing junction is picked at random each time."}[rule.selection]
    out = [
        f"Each link is a pipe with a capacity: its weight, or a whole number from 1 to {u} "
        "drawn at random when the network has no weights.",
        f"At the start every pipe out of the source {s} is filled to capacity, so the junctions "
        "next to it overflow. Each junction carries a height label: the source sits at the "
        f"number of junctions, everything else at {'its distance to the sink' if rule.labels == 'exact' else 'zero'}.",
        "An overflowing junction pushes as much of its overflow as fits through a pipe with "
        "spare room to a neighbour exactly one level lower. If no such neighbour exists, the "
        "junction is raised to one above its lowest neighbour that it can still send to.",
        order,
        f"Overflow that cannot reach the sink {t} keeps being raised until it is high enough to "
        "flow back towards the source.",
    ]
    if rule.min_cut_only:
        out.append("Junctions raised to the source's height or above stop working: the run then "
                   "finds the largest flow's value and a narrowest cut, but not the flow itself.")
    out.append("The run ends when no junction overflows.")
    return out


def _pr_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "excess at the sink: climbs to the largest flow the pipes can carry.",
        "active vertices: the number of overflowing junctions, zero at the end.",
        "largest label: never above twice the number of junctions, however long the run.",
        "At the end, the junctions that can no longer reach the sink through pipes with spare "
        "room are cut off from it by full pipes whose total capacity equals the flow.",
    ]


HOW["push-relabel"] = _pr_how
WATCH["push-relabel"] = _pr_watch


# ------------------------------------------------------------------ PM-502 graph pebbling
def _peb_how(spec: ModelSpec, rule: Any) -> list[str]:
    p, v, k, w = (sym(spec, n) for n in (rule.pebbles_param, rule.target_param,
                                         rule.request_param, rule.cost_param))
    lay = ("all on one node as far as possible from the target" if rule.distribution == "farthest"
           else "each on a node picked at random" + ("" if rule.allow_target
                                                    else ", never the target itself"))
    out = [
        f"{p} pebbles are laid on the network, {lay}.",
        f"A move takes {w} pebbles off one node and puts one pebble on a neighbouring node; "
        "the rest are lost.",
        f"The goal is to get {k} pebble(s) onto node {v}.",
    ]
    if rule.solver == "chung":
        out.append("The moves follow the recipe in the proof of Chung's theorem: split the cube "
                   "into the half containing the target and the other half, then either solve "
                   "the target's half directly, or first bring two pebbles to the target's "
                   "neighbour in the other half and step one across, or ferry pebbles across in "
                   "pairs, depending on how many pebbles each half holds and how many nodes hold "
                   "an odd number.")
    else:
        out.append("The moves are found by trying every possible sequence"
                   + (" of moves towards the target" if rule.toward_only else "")
                   + ", so if none is found, none exists.")
    out.append("The moves are then played one at a time.")
    return out


def _peb_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "pebbles at the target: reaches the number asked for when the distribution can do it.",
        "pebbles on the graph: every move loses pebbles, so the total only falls.",
        "On the n-cube, 2^n pebbles always suffice, but 2^n - 1 all on the far corner do not.",
    ]


HOW["graph-pebbling"] = _peb_how
WATCH["graph-pebbling"] = _peb_watch


# ------------------------------------------------------------------ PM-404 network bargaining
def _barg_how(spec: ModelSpec, rule: Any) -> list[str]:
    d = sym(spec, rule.delta_param)
    pick = {"uniform": "Each round one link is picked, every link equally likely.",
            "weights": "Each round one link is picked with probability proportional to its "
                       "weight.",
            "fixed": f"Each round each link is picked with probability "
                     f"{sym(spec, rule.link_probability_param)}; the rest of the time nobody "
                     "meets."}[rule.probabilities]
    return [
        "Each node holds a player who can only make deals with neighbours.",
        pick,
        "One of the two, chosen by a coin toss, proposes how to split one unit; the other "
        "accepts or refuses. A pair that agrees leaves with its shares, and identical newcomers "
        "take their places, so the network never changes.",
        f"A unit received one round later is worth {d} now, so waiting costs something.",
        "Every equilibrium gives each node the same expected payoff, and the run finds it by "
        "repeatedly updating each player's payoff from what they would get offering or being "
        "offered on each of their links. A pair agrees exactly when their two payoffs, "
        "discounted, add up to no more than the unit.",
        "Alongside, the shares for endlessly patient players are worked out by counting: the "
        "group of players who are not linked to each other and have the fewest neighbours per "
        "member is the weakest; they and their neighbours split according to that ratio and "
        "leave the count, and so on until everyone left gets half.",
    ]


def _barg_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "largest change: falls towards zero as the payoffs settle.",
        "smallest and largest payoff: how unequal the network makes the split.",
        "links in agreement: pairs that would strike a deal if they met; the others would "
        "rather wait for better partners.",
        "The final payoffs against the limit payoffs: closer the more patient the players.",
    ]


HOW["network-bargaining"] = _barg_how
WATCH["network-bargaining"] = _barg_watch


# ------------------------------------------------------------------ PM-517 sovereign-bank doom loop
def _doom_how(spec: ModelSpec, rule: Any) -> list[str]:
    regime = {
        "uncertain": f"Future output is uncertain (a shock between {sym(spec, rule.r_low_param)} "
                     f"and {sym(spec, rule.r_high_param)}), so the more debt per unit of expected "
                     "taxes, the likelier a default; the government may also pile on so much "
                     "debt that default is certain, wiping out the old bondholders.",
        "certain_solvent": "Future output is known and the government must stay solvent: it "
                           "issues only as much new debt as its taxes will repay.",
        "certain_default": "Future output is known; the government either stays solvent or "
                           "defaults outright, paying the default loss but freeing all its taxes "
                           "for the rescue.",
    }[rule.regime]
    sweep = {"L1": f"the banks' debt {sym(spec, rule.l1_param)}",
             "N_D": f"the existing government debt {sym(spec, rule.n_d_param)}",
             "none": None}[rule.sweep]
    out = [
        f"Banks owe {sym(spec, rule.l1_param)} and hold assets worth a random amount between 0 "
        "and 1; when they may go bust they supply too few financial services, because their "
        "creditors would take the proceeds.",
        "Firms combine capital with those services to produce, and invest for the future; "
        "taxing that future output discourages investment, so tax revenue first rises and then "
        "falls with the tax rate.",
        "The government rescues the banks by handing them new bonds, repaid from future taxes. "
        "It picks the tax rate and how much debt to issue to make the economy as well off as "
        f"possible, losing {sym(spec, rule.default_loss_param)} if it defaults.",
        regime,
    ]
    if sweep:
        out.append(f"The run repeats this for a range of values of {sweep}.")
    return out


def _doom_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "bailout T0 and tax revenue T: both grow with the banks' debt.",
        "insolvency ratio H and default probability: the government takes on sovereign risk "
        "rather than raise taxes further.",
        "bond price P0: falls as the rescue grows, and drops to zero where giving up on the "
        "old bondholders becomes the better choice.",
    ]


HOW["doom-loop"] = _doom_how
WATCH["doom-loop"] = _doom_watch


# ------------------------------------------------------------------ PM-521 cache network
def _cache_how(spec: ModelSpec, rule: Any) -> list[str]:
    n, c, s, m = (sym(spec, x) for x in (rule.files_param, rule.cache_size_param, rule.zipf_param,
                                         rule.sources_param))
    where = "the first nodes" if rule.placement == "first" else "nodes picked at random"
    sca = ("the exact long-run contents of a single cache" if rule.sca == "exact"
           else "a quick formula for which files a lone cache would hold")
    return [
        f"Every node keeps up to {c} of {n} files, throwing out the one used longest ago when a "
        "new one comes in.",
        f"The files live on {m} servers attached to {where}. Requests arrive at every node at "
        f"the same rate; a few files are asked for far more often than the rest (Zipf exponent "
        f"{s}).",
        "A request is served by the first store on the shortest path to its server that holds "
        "the file, or by the server; the file is then copied into every store it passes on the "
        "way back.",
        "The approximation treats each store on its own: its requests are its own plus the "
        f"misses of the neighbours that send through it, and {sca} gives its misses. This is "
        "repeated over the whole network until nothing changes.",
        "Then the network itself is simulated request by request, and each store's real miss "
        "rate is compared with the approximation's.",
    ]


def _cache_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "mean square change: falls to zero as the approximation settles.",
        "mean predicted miss probability: the share of requests each store fails to serve.",
        "At the end, the ratio of simulated to predicted misses at each store: above one almost "
        "everywhere, because the stream of misses one store passes on repeats files less "
        "often than independent requests would, which the approximation ignores.",
    ]


HOW["cache-network"] = _cache_how
WATCH["cache-network"] = _cache_watch


# ------------------------------------------------------------------ PM-425 risk-sharing
def _risk_how(spec: ModelSpec, rule: Any) -> list[str]:
    c, t = sym(spec, rule.capacity_param), sym(spec, rule.periods_param)
    draw = ("anywhere between -1 and 1" if rule.shocks == "uniform"
            else "either +1 or -1 with even odds")
    return [
        f"Each friendship has a value; an agent's friendships are worth {c} in total. A friend "
        "will hand over money only while it is worth less than the friendship.",
        f"Each season every agent's harvest is drawn by chance, {draw}.",
        "Money then moves along friendships, never more over one than it is worth, so as to "
        "make what everyone eats as equal as possible.",
        "Groups joined by friendships that are not used up eat exactly the same: these are the "
        "risk-sharing islands. Between islands every friendship is used to the full.",
        f"This repeats for {t} seasons with fresh harvests.",
    ]


def _risk_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "dispersion: how far, on average, what people eat is from the village average; "
        "compare it with autarky dispersion, the same with no help at all.",
        "islands: how many groups the village split into this season (1 means everyone ate "
        "the same).",
        "links at capacity: friendships used to the full.",
    ]


HOW["risk-sharing"] = _risk_how
WATCH["risk-sharing"] = _risk_watch
