"""Explanations for the models of batch B04 on engine E2.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b03`; each
function returns ``None`` (or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import (
    ArcConsistencyRule,
    ArgumentationRule,
    BubbleRidingRule,
    GraphBurningRule,
    ModelSpec,
    SequentialDefaultRule,
    StopLossCascadeRule,
    TakeGrantRule,
    TileAssemblyRule,
)


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, GraphBurningRule):
        choose = {"random": "one unburned node, picked at random, is set on fire as a new source",
                  "center-first": "a new source is set on fire: a central node first (one closest to "
                                  "every other node), then unburned nodes at random",
                  "farthest": "the unburned node farthest from the fire is set on fire as a new source",
                  "sequence": "the node given for that round in the initial values is set on fire as a "
                              "new source (nodes are given the round number, 0 for none)"}[rule.strategy]
        return [
            "Every node is unburned at the start, and a burned node stays burned.",
            "In each round, every node burned in an earlier round sets all its neighbours on fire.",
            f"Then, if unburned nodes remain, {choose}.",
            "The run ends when every node is burned; the number of rounds is the length of the burning "
            "sequence, and the fewest possible rounds is the graph's burning number.",
        ]
    if isinstance(rule, ArgumentationRule):
        if rule.semantics == "pollock":
            return [
                "Each node is an argument and each link an attack from one argument to another.",
                "Level 0 holds every argument; each next level holds the arguments that nothing in the "
                "previous level attacks (Pollock's levels).",
                "Even levels shrink and odd levels grow until they repeat; the odd levels end at the "
                "grounded extension: the arguments a sceptical reasoner accepts.",
            ]
        return [
            "Each node is an argument and each link an attack from one argument to another.",
            "Nothing is accepted at the start.",
            "In each round, an argument is accepted when every argument attacking it is attacked by an "
            "accepted argument (it is defended); unattacked arguments are accepted in the first round.",
            "The accepted set only grows; when it stops changing it is the grounded extension. Arguments "
            "attacked by it are defeated, and the rest stay undecided.",
        ]
    if isinstance(rule, ArcConsistencyRule):
        k, p = _sym(spec, rule.values_param), _sym(spec, rule.unary_param)
        con = ("the two variables must differ (colouring)" if rule.constraint == "not-equal" else
               "the variable at the lower node number must take the smaller value")
        alg = ("Each pass revises every link in both directions, until a pass deletes nothing (AC-1)."
               if rule.algorithm == "ac1" else
               "Links wait in a queue; after a deletion at a variable, only the links into that variable "
               "are queued again (AC-3). The run ends when the queue is empty.")
        return [
            f"Each node is a variable with values 0 to {k} - 1; each value is kept with probability {p} "
            "(its unary predicate), or the initial values fix a variable.",
            f"Each link is a constraint: {con}.",
            "Revising a link from i to j deletes every value of i that no value left at j fits with.",
            alg,
        ]
    if isinstance(rule, TakeGrantRule):
        rho = _sym(spec, rule.rights_param)
        out = [
            f"Each link becomes an arrow in a random direction; its label holds each right r (read), "
            f"w (write) and c (call) with probability {rho}.",
            "Take: if x can read y, x gets every right y holds over others. Grant: if x can write to y, "
            "y gets every right x holds over others. Each round applies every take and grant at once.",
        ]
        if rule.rules == "all":
            out.append("In round 1 each node also creates a new object it can read, write and call; later, "
                       "each node calls, once, every node it can call, which starts a process that reads "
                       "the program and holds the node's rights over its object.")
        out.append("The run ends after a round that changes nothing.")
        return out
    if isinstance(rule, SequentialDefaultRule):
        th, ka = _sym(spec, rule.loss_param), _sym(spec, rule.capital_param)
        who = {"most-significant": "the bank that has borrowed the most from the others",
               "second": "the second-largest borrower", "tenth": "the tenth-largest borrower",
               "top-two": "the two largest borrowers"}[rule.scenario]
        return [
            "Each link is an overnight loan (on an undirected network its direction is drawn at random); "
            "its amount is the link weight, or drawn at random with mean 1.",
            f"Each bank's capital is {ka} times what it has lent to other banks.",
            f"At the start {who} fails (or the initial values name the failing banks).",
            f"Each round, a bank fails when {th} times its loans to all banks failed so far is greater than "
            "its capital. The run ends after a round with no new failure.",
        ]
    if isinstance(rule, StopLossCascadeRule):
        sg, lm = _sym(spec, rule.shock_param), _sym(spec, rule.impact_param)
        d, rh, life = _sym(spec, rule.density_param), _sym(spec, rule.ratio_param), _sym(spec, rule.lifetime_param)
        kinds = {"both": "stop-loss and take-profit orders", "stop-loss": "stop-loss orders only",
                 "take-profit": "take-profit orders only"}[rule.orders]
        where = ("clustered by price ending as the source reports: take-profits at round numbers, stop-loss "
                 "buys just above them and stop-loss sells just below" if rule.clustering == "source"
                 else "spread evenly over price endings")
        return [
            f"The book holds {kinds} at each price level, {where}: about {d} take-profit orders per level "
            f"and {rh} stop-loss orders per take-profit order; each order lasts {life} minutes on average.",
            "Above the price wait stop-loss buys and take-profit sells; below it, stop-loss sells and "
            "take-profit buys.",
            f"Each minute the price moves by a random shock (s.d. {sg} points) plus {lm} points per order of "
            "net buying executed the minute before; every order at a level the price passes is executed.",
            "Executed stop-losses push the price on (and can reach the next cluster); take-profits push it back.",
        ]
    if isinstance(rule, BubbleRidingRule):
        lam, eta, kap = _sym(spec, rule.hazard_param), _sym(spec, rule.window_param), _sym(spec, rule.absorption_param)
        g, r, tb, n = (_sym(spec, rule.growth_param), _sym(spec, rule.rate_param), _sym(spec, rule.horizon_param),
                       _sym(spec, rule.agents_param))
        how_sell = {"equilibrium": "each rides the bubble for the source's equilibrium wait, then sells out for good",
                    "immediate": "each sells out the moment it becomes aware",
                    "hold": "none ever sells"}[rule.strategy]
        return [
            f"The price grows at rate {g}; from a random start t0 (exponential, rate {lam}) part of it is a "
            f"bubble, since the true value grows only at {r}.",
            f"{n} arbitrageurs become aware of the bubble one after another over a window of {eta} time units, "
            "none knowing how early or late it is.",
            f"Once aware, {how_sell}.",
            f"The bubble bursts when more than the share {kap} have sold, or {tb} after t0 at the latest.",
        ]
    if isinstance(rule, TileAssemblyRule):
        n = _sym(spec, rule.size_param)
        what = {"counter": f"the seven tiles of a binary counter {n} bits wide (Fig. 1)",
                "square-n2": f"{n} x {n} distinct tiles, one per site of the square (Fig. 2a)",
                "comb": f"2 x {n} - 1 tiles that build a comb-shaped square (Fig. 2b)",
                "square-2n": f"2 x {n} tiles: numbered border tiles and one blank filler (Fig. 4a)"}[rule.tiles]
        tau = rule.temperature if rule.temperature is not None else {"counter": 2, "square-n2": 1, "comb": 1,
                                                                     "square-2n": 2}[rule.tiles]
        return [
            f"The tile set is {what}; tiles do not rotate, and each edge label has a bond strength.",
            "A seed tile starts the structure on the grid.",
            f"A tile joins an empty site next to the structure when its matching edges add up to at least "
            f"the temperature {tau}; each step one allowed tile joins, chosen at random.",
            "The run ends when no tile can join.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, GraphBurningRule):
        return [
            "the burned nodes, which grow both by spreading and by one new source per round.",
            "The scalars give the rounds taken; the events list the sources in order, and each node "
            "records the round it caught fire.",
        ]
    if isinstance(rule, ArgumentationRule):
        return [
            "the accepted arguments grow round by round, and with them the defeated ones.",
            "The scalars count the arguments in, out and undecided at the end; each node records its "
            "label (1 in, -1 out, 0 undecided).",
        ]
    if isinstance(rule, ArcConsistencyRule):
        return [
            "the values left falling as deletions spread; an empty domain means there is no solution.",
            "The scalars count REVISE calls, deletions and variables left with one value; the events list "
            "each deleted value and when.",
        ]
    if isinstance(rule, TakeGrantRule):
        return [
            "the read, write and call rights among the network's nodes rising round by round until they stop.",
            "The scalars compare the final rights with the theorem's prediction: a node ends with a right "
            "over another exactly when the two are connected and some arrow into the second carries a "
            "right that enables it.",
        ]
    if isinstance(rule, SequentialDefaultRule):
        return [
            "the failed banks per round: the direct effect in round 1, then the second and third rounds.",
            "The scalars split the failures by round; each bank's failure round, capital and loss are in "
            "the node results.",
        ]
    if isinstance(rule, StopLossCascadeRule):
        return [
            "the price path and the orders executed each minute: runs of stop-loss executions are cascades.",
            "The scalars give the kurtosis of price changes and the source's test: the average move in the "
            "15 minutes after crossing round numbers against arbitrary ones, and how often rates reverse.",
        ]
    if isinstance(rule, BubbleRidingRule):
        return [
            "the aware share rising while the sold-out share lags behind it, until the crash.",
            "The scalars compare the crash time after t0 and the bubble's size then with Propositions 2 and 3.",
        ]
    if isinstance(rule, TileAssemblyRule):
        return [
            "the tiles placed and the number of possible additions; the free energy G counts bond strength.",
            "The scalars say whether the end result is the intended square (or how many counter rows read "
            "their row number); the events list every tile with its site, in the order it joined.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, params: dict[str, Any]) -> list[str]:
    """Remarks on particular parameter values."""
    return []


def blocking(spec: ModelSpec, rule: Any, graph: Any, params: dict[str, Any],
             max_time: float | None) -> list[str]:
    """Reasons a run cannot start, in words."""
    return []
