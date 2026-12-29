"""Explanations for the models of batch B15 (engine E9, queueing and particles).

:mod:`unde.explain` asks this module after :mod:`unde.explain_b14`; each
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


# ------------------------------------------------------------------ PM-565 SSR process
def _ssr_how(spec: ModelSpec, rule: Any) -> list[str]:
    n, lam, m = (sym(spec, k) for k in (rule.states_param, rule.mixing_param, rule.restarts_param))
    return [
        f"There are {n} states, numbered 1 to {n}, like the steps of a staircase.",
        f"From a state above 1, with probability {lam} the next state is drawn evenly from the "
        f"states below the current one; otherwise it is drawn evenly from all {n} states.",
        f"From state 1 the process restarts on a state drawn evenly from all {n}.",
        f"The run counts how often each state is visited, over {m} restarts.",
    ]


def _ssr_watch(spec: ModelSpec, rule: Any) -> list[str]:
    lam = sym(spec, rule.mixing_param)
    return [
        "With only downward jumps, state i is visited in proportion to 1/i: Zipf's law.",
        f"With noise, the visits fall off as i to the power -{lam}; the fitted rank exponent "
        f"in the series settles on {lam}.",
        "Low states take most of the visits: state 1 is reached once per restart.",
    ]


HOW["sample-space-reducing"] = _ssr_how
WATCH["sample-space-reducing"] = _ssr_watch


# ------------------------------------------------------------------ PM-508 activated random walk
def _arw_how(spec: ModelSpec, rule: Any) -> list[str]:
    lam, mu, b = (sym(spec, k) for k in (rule.sleep_param, rule.density_param, rule.bias_param))
    out = [
        f"Each site starts with a random number of active particles, {mu} per site on average.",
        f"An active particle jumps at rate 1 to a neighbouring site, to the right with "
        f"probability {b}, and tries to fall asleep at rate {lam}.",
        "Falling asleep only works when the particle is alone on its site. A sleeping particle "
        "does not move until another particle lands on its site and wakes it.",
    ]
    if rule.boundary == "open":
        out.append("Particles that step off either end of the line are lost.")
    else:
        out.append("The sites form a ring, so no particle is ever lost.")
    return out


def _arw_watch(spec: ModelSpec, rule: Any) -> list[str]:
    lam = sym(spec, rule.sleep_param)
    return [
        f"Sparse systems fall asleep for good (fixation); the critical density is at least "
        f"{lam}/(1 + {lam}) and at most 1.",
        "Above the critical density the active share stays positive; with more particles than "
        "sites it can never reach zero.",
        "On an open line, crowded starts lose particles through the ends until what is left "
        "can sleep.",
    ]


HOW["activated-random-walk"] = _arw_how
WATCH["activated-random-walk"] = _arw_watch


# ------------------------------------------------------------------ PM-398 container mobility
def _cm_how(spec: ModelSpec, rule: Any) -> list[str]:
    L, b, g, n = (sym(spec, k) for k in (rule.levels_param, rule.branching_param,
                                         rule.exponent_param, rule.displacements_param))
    return [
        f"Space is a square grid of places, grouped into {L} nested levels: each container "
        f"splits into {b} x {b} smaller ones, down to single places.",
        f"Among siblings, containers differ in attractiveness, which falls off as a power "
        f"{g} of their rank. Home is the most attractive place at every level.",
        "Each move first picks how many levels up to go, with odds that depend on how far "
        "from home the person is, then a different container at that level, then smaller "
        "containers inside it down to a place, each by attractiveness.",
        f"The trace has {n} moves.",
    ]


def _cm_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "Most moves stay at low levels; the rare high-level moves are the long trips.",
        "The median trip length grows level by level: each level has its own scale.",
        "Mixed together, the trip lengths spread over several orders of magnitude, as in "
        "data that look scale-free.",
    ]


HOW["container-mobility"] = _cm_how
WATCH["container-mobility"] = _cm_watch


# ------------------------------------------------------------------ PM-462 intermittent search
def _is_how(spec: ModelSpec, rule: Any) -> list[str]:
    t1, t2, a, b, v, k, n = (sym(spec, getattr(rule, f"{x}_param")) for x in
                             ("tau1", "tau2", "radius", "half_length", "speed", "rate",
                              "searchers"))
    return [
        f"{n} searchers start at random places on a loop of length 2{b} with one target.",
        f"Each searcher alternates two phases. While searching (lasting {t1} on average) it "
        f"stays put and, if it is within {a} of the target, finds it at rate {k}.",
        f"While running (lasting {t2} on average) it moves at speed {v} in a random direction "
        "and cannot find anything.",
        "The run ends when every searcher has found the target.",
    ]


def _is_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "The mean search time sits next to the exact formula (A13) of the source.",
        "Changing the running time away from its optimum, either way, slows the search.",
        "The best running time stays the same whatever the detection rate.",
    ]


HOW["intermittent-search"] = _is_how
WATCH["intermittent-search"] = _is_watch


# ------------------------------------------------------------------ PM-356 fashion cycles
def _fa_how(spec: ModelSpec, rule: Any) -> list[str]:
    u, w, v, g, f = (sym(spec, getattr(rule, f"{x}_param")) for x in
                     ("base", "preferred", "abandon", "preference", "trait"))
    out = [
        "Each person may have a style (the trait), a liking for it (the preference), both "
        "or neither.",
        "Each unit of time every person meets someone at random and may copy them: the style "
        "and the liking are copied separately, each with the same chance. Copying something "
        "the other person lacks means dropping it.",
        f"The chance is {u}, except {w} when a person who likes the style meets someone "
        f"wearing it, and {v} when someone wearing it without liking it meets a person with "
        "neither.",
        f"At the start a share {g} likes the style and a share {f} of them wears it.",
    ]
    if rule.solver == "ode":
        out.append("The shares follow the source's equations 1-4 instead of individuals.")
    return out


def _fa_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "The liking only ever fades.",
        "With enough liking at the start, the style first spreads, then dies out: a fashion "
        "cycle.",
        "With too little liking, the style only declines.",
    ]


HOW["fashion-preference"] = _fa_how
WATCH["fashion-preference"] = _fa_watch


# ------------------------------------------------------------------ PM-442 model collapse
def _mc_how(spec: ModelSpec, rule: Any) -> list[str]:
    m, a = sym(spec, rule.samples_param), sym(spec, rule.original_param)
    if rule.family == "discrete":
        first = (f"The first model is a list of probabilities over {sym(spec, rule.states_param)} "
                 f"outcomes, each {sym(spec, rule.ratio_param)} times as likely as the one before.")
        fit = "the next model's probabilities are the shares of each outcome in that sample."
    else:
        first = "The first model is the true data: a standard bell curve (normal distribution)."
        fit = "the next model is the bell curve with that sample's mean and spread."
    return [
        first,
        f"Each generation draws {m} examples from the current model, and {fit}",
        f"A share {a} of each sample comes from the original data instead.",
    ]


def _mc_watch(spec: ModelSpec, rule: Any) -> list[str]:
    if rule.family == "discrete":
        return ["Rare outcomes vanish first and never come back.",
                "Eventually only one outcome is left, and the run stops there."]
    return ["The spread shrinks towards zero, even though each estimate is unbiased.",
            "The distance from the original data keeps growing on average."]


HOW["model-collapse"] = _mc_how
WATCH["model-collapse"] = _mc_watch


# ------------------------------------------------------------------ PM-376 exploration
def _ex_how(spec: ModelSpec, rule: Any) -> list[str]:
    n, k, vel, e = (sym(spec, getattr(rule, f"{x}_param")) for x in
                    ("bits", "epistasis", "velocity", "error"))
    return [
        f"Each person on the network holds an answer: {n} yes-or-no choices. How good an "
        f"answer is depends on how the choices combine, each one's value hanging on {k} "
        "others, so the problem has many good-but-not-best answers.",
        f"Every round, with chance {vel}, each person looks at their contacts and copies "
        "the best answer among them if it beats their own.",
        f"Copying can be imperfect: each choice that differs is left uncopied with chance "
        f"{e}, and a person keeps their old answer if the result is worse.",
        "Someone who does not copy changes one of their choices at random and keeps the "
        "change only if it helps.",
        "Scores are shown as the share of the best possible answer, raised to the power 8.",
    ]


def _ex_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "On a well-connected network everyone quickly agrees on one decent answer and stops "
        "improving.",
        "On a sparse network variety lasts longer: scores rise more slowly but end higher.",
        "Slower or less exact copying also keeps variety and helps in the long run.",
    ]


HOW["network-exploration"] = _ex_how
WATCH["network-exploration"] = _ex_watch


# ------------------------------------------------------------------ PM-475 polarization
def _po_how(spec: ModelSpec, rule: Any) -> list[str]:
    n, k, eta, mu = (sym(spec, getattr(rule, f"{x}_param")) for x in
                     ("actors", "issues", "rate", "scale"))
    return [
        f"{n} people each take a side on {k} issues, with a strength from -100 to 100: "
        "the sign is the side, the size how much they care.",
        f"Each round two people talk with a chance that grows with how much both care "
        f"overall (scaled by {eta}) and shrinks with how far apart they think they are. "
        "After talking they know exactly how far apart they are.",
        "They talk about the issue they care about most together.",
        "If they are on the same side, both become firmer. If not, both become firmer "
        "when they also disagree on most other issues, and both soften when they agree on "
        "most of them.",
        f"The change is {mu} times the gap in how much they care, divided by how much the "
        "person cares: people who care little change most.",
    ]


def _po_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "Opinions on every issue spread out and the middle empties.",
        "Usually all issues get talked about about equally.",
        "Now and then one issue takes off (HH index above 0.4): it dominates the talk and "
        "splits people into two camps, while the other issues stay milder.",
    ]


HOW["issue-polarization"] = _po_how
WATCH["issue-polarization"] = _po_watch


# ------------------------------------------------------------------ PM-524 garbage can
def _gc_how(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "Ten choices to be made, twenty problems and ten decision makers, over twenty "
        "periods. Choices arrive one per period and problems two per period, during the "
        "first ten.",
        "Each period every problem moves to the open choice it may use that looks closest "
        "to being made, and so does every decision maker.",
        "A choice needs as much energy as its problems need together; the decision makers "
        "working on it add their energy each period, scaled by the solution coefficient.",
        "Once enough energy has been spent the choice is made and the problems still "
        "attached are solved. A choice with no problems attached is made at once.",
        "The structures say which problems may use which choices (access) and which people "
        "may work on which choices (decisions): open to all, by rank, or one each.",
    ]


def _gc_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "Most choices are made by oversight (before problems arrive) or flight (after they "
        "leave), not by solving problems.",
        "Problems and decision makers move from choice to choice together.",
        "Heavier loads mean more unsolved problems, more movement and slower decisions.",
    ]


HOW["garbage-can"] = _gc_how
WATCH["garbage-can"] = _gc_watch


# ------------------------------------------------------------------ PM-514 MIPS
def _rt_how(spec: ModelSpec, rule: Any) -> list[str]:
    n, length, v0, lam, phi, alpha = (sym(spec, getattr(rule, f"{x}_param")) for x in
                                      ("particles", "length", "speed", "slowing",
                                       "saturation", "tumble"))
    out = [
        f"{n} swimmers move on a ring of length {length}, running straight and tumbling into "
        f"a new direction at rate {alpha}; on large scales this is diffusion with strength "
        "speed squared over tumble rate.",
        f"Each swimmer's speed falls with the crowding around it: {v0} times "
        f"exp(-{lam} {phi} arctan(density/{phi})), the density averaged over half a unit "
        "either side.",
        "Swimmers drift and spread according to the local speed and how it changes along "
        "the ring (the source's equation 10).",
    ]
    if rule.start == "separated":
        out.append("The run starts already split into a dense slab and a dilute gas.")
    return out


def _rt_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "In the unstable range, small crowds slow down, trap more swimmers and grow into "
        "dense domains, with a thin gas between them.",
        "The dense and dilute densities settle near the values a common tangent of the "
        "free energy predicts.",
        "Dilute systems, or swimmers that do not slow down, stay uniform.",
    ]


HOW["run-and-tumble"] = _rt_how
WATCH["run-and-tumble"] = _rt_watch


# ------------------------------------------------------------------ PM-344 recommender loop
def _rl_how(spec: ModelSpec, rule: Any) -> list[str]:
    n, new, start = (sym(spec, getattr(rule, f"{x}_param")) for x in ("users", "new", "startup"))
    names = {"popularity": "the most taken items first", "content": "items whose tags match "
             "what each user took", "mf": "a matrix factorisation of who took what",
             "social": "what each user's friends took", "random": "a random order",
             "ideal": "each user's true utility"}
    retrain = ("retrained every round on everything seen so far" if rule.schedule == "repeated"
               else "trained once")
    return [
        f"{n} users with hidden tastes; each round {new} new items appear and every user "
        "takes exactly one item they have not taken before.",
        "Users know most of how much they would like each item, but are drawn to the top "
        "of the list they are shown: they pick the item with the best liking times "
        "rank^-0.8.",
        f"For the first {start} rounds the list shows the newest items first. After that "
        f"the platform ranks items by {names[rule.recommender]}, {retrain}, and mixes the "
        "newest items in.",
    ]


def _rl_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "Global Jaccard: how alike two random users' choices are. Compare with the ideal "
        "variant: repeated training pushes it up.",
        "Mean utility: no recommender beats the ideal one.",
        "Gini coefficient: how unequally the items are taken.",
    ]


HOW["recommender-loop"] = _rl_how
WATCH["recommender-loop"] = _rl_watch


# ------------------------------------------------------------------ PM-335 technology evolution
def _te_how(spec: ModelSpec, rule: Any) -> list[str]:
    m, pp, pc, pf = (sym(spec, getattr(rule, f"{x}_param"))
                     for x in ("components", "primitive", "constant", "fresh"))
    needs = {"all": "the source's full list (negation, implication, many-input xor, or and "
                    "and, bitwise operations, the full adder, adders, equality and "
                    "comparison of up to eight bits)",
             "adders": "a short list aimed at adders (not, imply, or, xor, the full adder and "
                       "adders of one to eight bits)",
             "adders_no_full": "the adder list without the full adder"}[rule.goals]
    return [
        "Technologies are logic circuits. At the start there is only the NAND gate, and a "
        f"list of needs: {needs}.",
        f"Each step draws up to {m} components: the NAND gate or a technology that meets a "
        f"need exactly (probability {pp}), the constant 0 or 1 ({pc}), or any other "
        "technology in use. They are wired together at random; each input of a later "
        f"component becomes a new input with probability {pf}, otherwise it is joined to a "
        "wire already there.",
        "If the circuit comes closer to a need's truth table than the technologies kept for "
        "it, or does the same job more cheaply, it becomes a new technology and a building "
        "block. A cheaper twin takes the old one's place everywhere it is used.",
        "A technology no longer kept for a need and used by nothing drops out, and the "
        "components it used may follow.",
    ]


def _te_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "Satisfied needs: simple ones (not, imply, or) come first; adders only after the "
        "pieces they are built from.",
        "The standing reserve (everything ever invented) only grows; the active repertoire "
        "(what is in use) rises and falls as new inventions replace old ones.",
        "Avalanches: when an invention is replaced, the technologies only it used drop out "
        "with it, mostly a few at a time, now and then many.",
    ]


HOW["technology-evolution"] = _te_how
WATCH["technology-evolution"] = _te_watch


# ------------------------------------------------------------------ PM-373 work stealing
def _ws_how(spec: ModelSpec, rule: Any) -> list[str]:
    P = sym(spec, rule.processors_param)
    tree = ("each task of size n splits into tasks of sizes n-1 and n-2"
            if rule.shape == "fibonacci" else "each task splits into two smaller ones")
    return [
        f"A program is a tree of tasks: {tree}, then waits for both to finish.",
        f"{P} processors share the work. Each keeps a stack of tasks; when its task splits "
        "it saves the task on its stack and carries on with one of the new pieces.",
        "When a processor has nothing to do and its stack is empty, it picks another "
        "processor at random and takes the oldest task waiting on that one's stack.",
    ]


def _ws_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "Most of the time every processor is busy, and the steals cluster at the start "
        "and the end.",
        "The run takes about the total work divided by the number of processors, plus a "
        "small multiple of the longest chain of dependent steps.",
        "The number of live tasks never exceeds the processors times the depth of the tree.",
    ]


HOW["work-stealing"] = _ws_how
WATCH["work-stealing"] = _ws_watch


# ------------------------------------------------------------------ PM-482 vehicular messages
def _vm_how(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        f"Cars drive east and west along a highway, {sym(spec, rule.east_param)} and "
        f"{sym(spec, rule.west_param)} per km, with random gaps between them, all at the "
        f"same speed {sym(spec, rule.speed_param)}.",
        f"Any two cars closer than {sym(spec, rule.range_param)} can talk by radio. A message "
        "heading east hops along chains of such cars, in either direction, at radio speed.",
        "When the next eastbound car is out of reach, the car holding the message carries "
        "it until oncoming cars fill the gap with a chain.",
    ]


def _vm_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "In light traffic the message mostly rides along, at the cars' own speed.",
        "In medium traffic it alternates between waiting and fast hops; a little more "
        "traffic speeds it up a lot.",
        "In heavy traffic it travels at radio speed nearly all the time.",
    ]


HOW["vehicular-message"] = _vm_how
WATCH["vehicular-message"] = _vm_watch


# ------------------------------------------------------------------ PM-382 bucket brigade
def _bb_how(spec: ModelSpec, rule: Any) -> list[str]:
    if rule.velocities:
        team = "Workers have speeds " + ", ".join(f"{v:g}" for v in rule.velocities) + "."
    else:
        order = "fastest" if rule.order == "fastest_first" else "slowest"
        team = (f"{sym(spec, rule.workers_param)} workers, from speed "
                f"{sym(spec, rule.slowest_param)} to {sym(spec, rule.fastest_param)}, "
                f"line up with the {order} first.")
    return [
        team,
        "Each carries an item along the line, working on it station by station. Only one "
        "worker fits in a station, so a worker waits if the one ahead is still in it.",
        "When the last worker finishes an item, everyone walks back and takes over the item "
        "of the worker behind; the first worker starts a new item.",
    ]


def _bb_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "With the slowest worker first, the hand-over points settle down after a few items, "
        "and each worker keeps doing the same stretch of work.",
        "The line then makes items at the sum of all the workers' speeds.",
        "In other orders, fast workers can get stuck behind slow ones, and the hand-over "
        "points may cycle instead of settling.",
    ]


HOW["bucket-brigade"] = _bb_how
WATCH["bucket-brigade"] = _bb_watch


# ------------------------------------------------------------------ PM-326 retry storm
def _rs_how(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        f"User requests arrive at random, {sym(spec, rule.load_param)} per second. Each sends "
        f"one query to a database that answers {sym(spec, rule.capacity_param)} queries per "
        "second, first come first served.",
        f"A query that has not come back after {sym(spec, rule.timeout_param)} seconds is "
        f"retried, up to {sym(spec, rule.max_retries_param)} times per request. The database "
        "still works on the queries whose client gave up.",
        f"At second {sym(spec, rule.outage_start_param)} the network fails for "
        f"{sym(spec, rule.outage_param)} seconds; the queries sent meanwhile all arrive when "
        "it comes back.",
    ]


def _rs_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "Before the outage the database keeps up and goodput equals the user load.",
        "After it, if the load is above half the capacity, the queue stays full, every query "
        "times out and the retries double the queries: goodput stays at zero although the "
        "trigger is gone.",
        "Below half the capacity, or with few enough retries allowed, the backlog drains "
        "and the system heals by itself.",
    ]


HOW["retry-storm"] = _rs_how
WATCH["retry-storm"] = _rs_watch


# ------------------------------------------------------------------ PM-559 knowledge hierarchy
def _kh_how(spec: ModelSpec, rule: Any) -> list[str]:
    lam, c, h = (sym(spec, k) for k in (rule.lam_param, rule.cost_param, rule.helping_param))
    know = ("Each level learns the stretch of problems that maximizes output per head, given "
            f"the learning cost {c} and the helping cost {h}."
            if rule.knowledge == "optimal" else
            f"Production workers know the {sym(spec, rule.worker_knowledge_param)} most common "
            f"problems and each layer of solvers the next {sym(spec, rule.solver_knowledge_param)}.")
    return [
        f"Problems arrive one at a time, common ones far more often than rare ones "
        f"(an exponential density with parameter {lam}).",
        know,
        "A production worker solves a problem she knows; otherwise she asks the first layer "
        "of problem solvers, who pass it to the second layer if they do not know it, and so "
        "on up.",
    ]


def _kh_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "Most problems never leave the production floor; each higher layer sees a smaller "
        "share of them.",
        "The layers form a pyramid: each is smaller than the one below by the span of "
        "control, and every problem solver spends all her time answering questions.",
        "Cheaper communication makes workers ask more often; cheaper learning makes them ask "
        "less. Both widen the span of control.",
    ]


HOW["knowledge-hierarchy"] = _kh_how
WATCH["knowledge-hierarchy"] = _kh_watch


# ------------------------------------------------------------------ PM-441 blocking network
def _bn_how(spec: ModelSpec, rule: Any) -> list[str]:
    tail = ("A patient referred on to a full station keeps her bed, blocking it, until a "
            "place opens there."
            if rule.blocking else
            "A patient referred on to a full station leaves her bed at once and waits "
            "elsewhere (no blocking).")
    return [
        f"Three stations in a line, E, R and S, with {sym(spec, rule.beds_e_param)}, "
        f"{sym(spec, rule.beds_r_param)} and {sym(spec, rule.beds_s_param)} beds and no "
        "waiting room. Patients arrive from outside at random and wait in one first-come-"
        "first-served queue per station.",
        f"After a random stay a patient at E moves on to R with probability "
        f"{sym(spec, rule.r_er_param)}, one at R moves on to S with probability "
        f"{sym(spec, rule.r_rs_param)}; the others leave.",
        tail,
    ]


def _bn_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "Supported housing (S) runs close to full; its queue is long and drains slowly.",
        "With blocking, patients waiting for S hold beds at R, R fills, and patients waiting "
        "for R hold beds at E: the queue to enter E swings to hundreds.",
        "Adding a few dozen beds at S, the bottleneck, empties the queues all along the line.",
    ]


HOW["blocking-network"] = _bn_how
WATCH["blocking-network"] = _bn_watch


# ------------------------------------------------------------------ PM-520 deflection routing
def _dr_how(spec: ModelSpec, rule: Any) -> list[str]:
    learn = ("keeps the lowest handover number it has seen (perfect learning)"
             if rule.learning == "perfect" else
             f"moves a fraction {sym(spec, rule.k_up_param)} towards a larger handover number "
             f"and {sym(spec, rule.k_down_param)} towards a smaller one (forgetting)")
    ties = ("at random" if rule.tie_break == "random"
            else "always in the same fixed order of links")
    return [
        f"Stations sit on a square array of side {sym(spec, rule.size_param)}, linked to "
        f"their neighbours at redundancy level {sym(spec, rule.redundancy_param)}; each link "
        "carries one message block per time slot each way.",
        "Every block carries its sender and a handover number that rises by one at each "
        f"relay. Each station's table entry for (sender, incoming link) {learn}.",
        "A station stores nothing in transit: each block leaves at once on the free link with "
        f"the lowest entry for its destination, the next best if that one is busy. Equal "
        f"entries are broken {ties}. New local blocks enter only through links left free.",
    ]


def _dr_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "From blank tables the stretch (path length over shortest path) falls to near one "
        "within a few hundred slots.",
        f"Raising {sym(spec, rule.load_param)} lengthens paths as more blocks are deflected; "
        "past capacity the links stay full and local input waits, but nothing is lost.",
        "When two stations trade places, perfect learning keeps routing to their old places; "
        "forgetting slowly relearns.",
    ]


HOW["deflection-routing"] = _dr_how
WATCH["deflection-routing"] = _dr_watch


# ------------------------------------------------------------------ PM-507 frog model
def _fr_how(spec: ModelSpec, rule: Any) -> list[str]:
    start = (f"{sym(spec, rule.frogs_param)} sleeping frogs sit on every site"
             if rule.distribution == "constant" else
             f"a random, heavy-tailed number of sleeping frogs sits on every site "
             f"(tail exponent {sym(spec, rule.delta_param)})")
    return [
        f"On the lattice Z^{sym(spec, rule.dim_param)} {start}; the frogs at the origin are "
        "awake.",
        "Each step every awake frog hops to a random neighbouring site, independently of the "
        "others; any number of frogs may share a site.",
        "When an awake frog lands on a site whose frogs are asleep, they all wake up and start "
        "hopping from the next step.",
    ]


def _fr_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "The woken region grows at a steady speed, much faster than a single random walk.",
        "Its shape settles to a convex set inside the diamond |x| <= t; more frogs per site "
        "push its edges out to the diamond's sides, and heavy tails fill the whole diamond.",
    ]


HOW["frog"] = _fr_how
WATCH["frog"] = _fr_watch


# ------------------------------------------------------------------ PM-566 inclusion process
def _ip_how(spec: ModelSpec, rule: Any) -> list[str]:
    where = {"ring": "a ring, hopping to either neighbour",
             "chain": f"a closed line, to the right at rate {sym(spec, rule.p_param)} and to "
                      f"the left at rate {sym(spec, rule.q_param)}",
             "complete": "a complete graph, to any other site"}[rule.walk]
    return [
        f"{sym(spec, rule.density_param)} particles per site on {sym(spec, rule.sites_param)} "
        f"sites; particles move on {where}.",
        f"A particle jumps to a site at a rate proportional to {sym(spec, rule.m_param)}/2 plus "
        "the number of particles already there: diffusion plus attraction (inclusion).",
    ]


def _ip_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        f"For small {sym(spec, rule.m_param)} the particles gather in one large pile that "
        "wanders slowly; for large values they spread evenly.",
        "On the closed line with a drift almost all particles pile up on the last site.",
    ]


HOW["inclusion"] = _ip_how
WATCH["inclusion"] = _ip_watch
