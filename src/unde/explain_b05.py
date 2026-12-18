"""Explanations for the models of batch B05 on engine E3.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b04`; each
function returns ``None`` (or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import (
    BackpropagationRule,
    GeomorphologicIUHRule,
    HubsAuthoritiesRule,
    LinearNoisyNetworkRule,
    MarketScoringRule,
    ModelSpec,
    MomentumDiffusionRule,
    PowerControlRule,
    PropagatorRule,
    QuantumStochasticWalkRule,
    SecondOrderConsensusRule,
    TrustDistrustRule,
    ValueIterationRule,
)


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, HubsAuthoritiesRule):
        return [
            "Every page has an authority weight and a hub weight, both 1 at the start.",
            "Each step a page's authority weight becomes the sum of the hub weights of the pages linking to "
            "it; then its hub weight becomes the sum of the new authority weights of the pages it links to.",
            "Both lists of weights are rescaled to unit length, and the steps repeat until nothing changes.",
        ]
    if isinstance(rule, PowerControlRule):
        j, rho, beta = (_sym(spec, rule.users_param), _sym(spec, rule.target_param),
                        _sym(spec, rule.step_param))
        return [
            f"{j} mobile users share one radio channel; each talks to its own base on a grid of cells, and "
            "every other link's signal reaches it as interference.",
            f"Each step every user measures its own signal-to-interference ratio and moves its power a "
            f"fraction {beta} of the way to what it would need to reach the target {rho} dB if the others "
            "stayed put.",
            "Powers start at zero; the run ends when every user is within 1% of the target, or when a user "
            "would need more than the maximum power.",
        ]
    if isinstance(rule, SecondOrderConsensusRule):
        g, a = _sym(spec, rule.gamma_param), _sym(spec, rule.damping_param)
        return [
            "Each vehicle has a position and a velocity, and chooses its acceleration from the vehicles it "
            "hears: a link from one node to another means the second hears the first.",
            f"It accelerates towards their positions and towards their velocities, the velocity "
            f"differences weighted by {g}; with {a} above zero it also brakes its own velocity.",
            "Positions start at 0, 0.2, 0.4, ... and velocities at 0, 0.1, 0.2, ..., as in the source's "
            "examples.",
        ]
    if isinstance(rule, ValueIterationRule):
        k = _sym(spec, rule.actions_param)
        return [
            f"Each node is a state with {k} possible decisions; a decision earns a random reward and moves "
            "the process to the node itself or a neighbour with random chances.",
            "Stage by stage, each state's value becomes the best, over its decisions, of the reward plus "
            "the expected value of where the process moves.",
            "The values grow by the same long-run rate everywhere when the network is connected.",
        ]
    if isinstance(rule, QuantumStochasticWalkRule):
        w = _sym(spec, rule.mix_param)
        jumps = ("random jumps along each link, as in an ordinary random walk" if rule.jumps == "classical"
                 else "a single jump operator built from the whole network")
        return [
            "A quantum walker starts on one node; its state is a density matrix over the nodes.",
            f"A share 1 - {w} of the motion is a coherent quantum walk along the links; a share {w} is "
            f"{jumps}.",
            "With no jumps it is a quantum walk; with only the link jumps it is a classical random walk.",
        ]
    if isinstance(rule, LinearNoisyNetworkRule):
        side, gain = _sym(spec, rule.side_param), _sym(spec, rule.gain_param)
        return [
            f"Units sit on a {side} x {side} sheet that wraps around at the edges.",
            "Each unit excites close neighbours and inhibits those a little further away (a Gabor kernel), "
            f"with 25% random variability, and the coupling matrix is scaled to norm {gain}.",
            "Every step each unit leaks, adds the input from the others and gets independent noise; "
            "the patterns the activity visits most are predicted from the couplings alone.",
        ]
    if isinstance(rule, TrustDistrustRule):
        spread = {"trust-only": "Distrust is ignored; only trust spreads.",
                  "one-step": "Trust spreads step after step; distrust is applied once, at the last step.",
                  "propagated": "Trust and distrust spread together, distrust as negative trust."}[rule.propagation]
        final = (f"The final beliefs are those after {_sym(spec, rule.steps_param)} steps."
                 if rule.iteration == "eig" else
                 f"The final beliefs add up every step, step k discounted by {_sym(spec, rule.gamma_param)}^k.")
        return [
            "Each link is one person's trust or distrust of another.",
            "Beliefs spread along links, backwards along links, between people who trust the same others "
            "and from people trusted by the same others, each with its own weight.",
            spread, final,
            "Hidden judgments are then predicted back by rounding the beliefs to trust or distrust.",
        ]
    if isinstance(rule, MarketScoringRule):
        b = _sym(spec, rule.liquidity_param)
        pay = f"b log r with b = {b}" if rule.scoring == "log" else f"the quadratic rule with b = {b}"
        return [
            "A market maker holds a probability for every combination of some yes-or-no questions.",
            "Traders arrive one at a time; each sees a private hint about the truth, updates the current "
            "prices with it and reports the result.",
            f"Each trader is paid the score of the new report minus that of the old one, scored by {pay}.",
        ]
    if isinstance(rule, PropagatorRule):
        beta, gam = _sym(spec, rule.beta_param), _sym(spec, rule.gamma_param)
        return [
            "Trades arrive one by one, each a buy or a sell; buys tend to follow buys, with a correlation "
            f"that fades only as a power {gam} of the lag.",
            f"Each trade moves the price, and its effect fades as a power {beta} of the number of later "
            "trades; the price is the sum of all these fading effects.",
            "The price moves as a plain random walk only when the two decays balance.",
        ]
    if isinstance(rule, GeomorphologicIUHRule):
        v = _sym(spec, rule.velocity_param)
        return [
            "A unit of rain falls at once, evenly, over a third-order river basin described by Horton's "
            "ratios of stream numbers, areas and lengths.",
            "Each drop starts in a first-, second- or third-order stream in proportion to the area that "
            "drains into it, and moves down to higher orders as the ratios dictate.",
            f"It waits a random time in each stream, its length divided by the velocity {v}; the outflow "
            "at the outlet over time is the unit hydrograph.",
        ]
    if isinstance(rule, MomentumDiffusionRule):
        z, j = _sym(spec, rule.z_param), _sym(spec, rule.horizon_param)
        return [
            f"Each month a piece of news starts to spread; it reaches all the newswatchers over {z} months, "
            "so their price takes it in gradually.",
            f"Momentum traders see only past prices: each month a new group buys in proportion to last "
            f"month's price change and holds for {j} months.",
            "Their trading intensity is the one at which, given the price moves it causes, they trade "
            "optimally (the equilibrium of Eq. 7).",
        ]
    if isinstance(rule, BackpropagationRule):
        eps, a = _sym(spec, rule.rate_param), _sym(spec, rule.momentum_param)
        return [
            "A layered network of neuron-like units sees every on-off input pattern and must say whether "
            "it reads the same backwards.",
            "After each pass over all the patterns, the output error is sent back layer by layer to give "
            "every weight its share of the blame (its error derivative).",
            f"Each weight moves against its derivative at rate {eps}, plus {a} times its last move.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, HubsAuthoritiesRule):
        return [
            "which pages end with the largest authority and hub weights, and how fast the weights settle.",
            "The node values give both weights; the scalars name the top authority and the top hub.",
        ]
    if isinstance(rule, PowerControlRule):
        return [
            "the smallest and largest signal-to-interference ratio relative to the target as the powers "
            "settle.",
            "The scalars say whether a setting serving everyone exists and was reached, and the factor by "
            "which the error shrinks per step; the events give each user's power, ratio and target power.",
        ]
    if isinstance(rule, SecondOrderConsensusRule):
        return [
            "the spread of positions and of velocities: both go to zero at consensus, while the group may "
            "keep moving at a common velocity.",
            "The scalars compare the outcome with the eigenvalue test of the source and give its sufficient "
            "bound on the velocity weight.",
        ]
    if isinstance(rule, ValueIterationRule):
        return [
            "the largest and smallest one-stage increase of the values: they close in on the long-run rate "
            "from both sides.",
            "The node values give each state's value and best decision; the scalars give the rate earned by "
            "the final decisions.",
        ]
    if isinstance(rule, QuantumStochasticWalkRule):
        return [
            "how fast the walker spreads and how its purity falls as jumps destroy coherence.",
            "The node values give the probability of finding the walker on each node.",
        ]
    if isinstance(rule, LinearNoisyNetworkRule):
        return [
            "how closely the observed covariance and its dominant patterns match the prediction as samples build up.",
            "The node values compare each unit's observed variance with the predicted one.",
        ]
    if isinstance(rule, TrustDistrustRule):
        return [
            "how the share of hidden judgments predicted wrongly changes with the number of steps, for each "
            "way of rounding.",
            "The node values give each person's net trust received and the wrong predictions of their own "
            "judgments.",
        ]
    if isinstance(rule, MarketScoringRule):
        return [
            "how the price of the true event climbs and the report's entropy falls as traders arrive, and "
            "what the patron has paid.",
            "The node values are the events: their first and last prices, and which one is true.",
        ]
    if isinstance(rule, PropagatorRule):
        return [
            "the price path and the trade signs; the results compare the measured response and spread of "
            "the price at each lag with the model's formula.",
        ]
    if isinstance(rule, GeomorphologicIUHRule):
        return [
            "the hydrograph rising to its peak and tailing off, and the shares of the rain in each "
            "stream order; the results give the peak and time to peak beside the source's formulas.",
        ]
    if isinstance(rule, MomentumDiffusionRule):
        return [
            "the price against the price fully informed investors would set; the results give the trading "
            "intensity, the overshoot after news and the autocorrelation of monthly returns.",
        ]
    if isinstance(rule, BackpropagationRule):
        return [
            "the total error falling and the share of patterns classified correctly rising to one; the "
            "results check whether the learned weights mirror each other as in the source's solution.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, params: dict[str, Any]) -> list[str]:
    """Remarks on particular parameter values."""
    return []
