"""Explanations for the models of batch B10 on engine E4.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b09`; each
function returns ``None`` for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import (
    BitTorrentRule,
    BudwormRule,
    CorePeripheryRule,
    CreditCyclesRule,
    DaisyworldRule,
    HedgingFeedbackRule,
    LatentBookRule,
    ModelSpec,
    NeuralCellularAutomatonRule,
    OtcRule,
    PonziRule,
    ProgressiveCollapseRule,
    RecurrentMobilityRule,
    SeismicityRule,
    ShellTurbulenceRule,
    TrafficGktRule,
)


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, BudwormRule):
        r_b, cap = _sym(spec, rule.budworm_growth_param), _sym(spec, rule.capacity_param)
        beta, half = _sym(spec, rule.predation_param), _sym(spec, rule.half_density_param)
        r_s, k_s = _sym(spec, rule.surface_growth_param), _sym(spec, rule.surface_capacity_param)
        r_e, k_e = _sym(spec, rule.energy_growth_param), _sym(spec, rule.energy_capacity_param)
        eat = _sym(spec, rule.consumption_param)
        lines = [
            "Three quantities move at once: the budworm, the branch surface of the forest, and "
            "an energy reserve the trees hold, which stands in for their foliage.",
            f"The budworm grows at {r_b} towards {cap} larvae a branch, so a bigger forest can "
            "carry a bigger population.",
            f"Birds eat the budworm. They take at most {beta} a year however many there are, and "
            f"reach half of that at {half} larvae a branch, so they press hardest on a sparse "
            "population and are swamped by a dense one.",
            "That is the whole trick: because the half-saturation density rises with the forest, "
            "a young forest saturates the birds at a low density and they hold the budworm down, "
            "while a grown forest does not.",
            f"The branch surface grows at {r_s} towards {k_s}, but scaled down by how far the "
            "reserve has fallen below its own capacity, so trees that have been stripped lose "
            "surface instead of gaining it.",
            f"The reserve grows at {r_e} towards {k_e} and each larva eats {eat} of it a year, so "
            "an outbreak empties it in two or three years.",
        ]
        if rule.fixed_forest:
            lines.append("Here the forest is frozen where it started: only the budworm equation "
                         "is stepped, which shows what the budworm would settle on at that "
                         "stage of the forest.")
        elif rule.regenerating:
            threshold = _sym(spec, rule.energy_threshold_param)
            lines.append(f"Here both the carrying capacity and the eating are damped once the "
                         f"reserve falls below {threshold}, so the reserve never runs out, the "
                         "forest comes back, and outbreak follows outbreak.")
        else:
            lines.append("Nothing brings the reserve back once it is gone, so the run follows "
                         "one outbreak and stops when the forest collapses.")
        return lines
    if isinstance(rule, ProgressiveCollapseRule):
        lam = _sym(spec, rule.compaction_param)
        mu, h = _sym(spec, rule.density_param), _sym(spec, rule.story_param)
        w_f, z0 = _sym(spec, rule.crush_energy_param), _sym(spec, rule.start_depth_param)
        lines = [
            f"The tower is smeared into a vertical line carrying {mu} of mass for every metre of "
            f"height, cut into storeys {h} tall.",
            f"Each storey absorbs {w_f} of energy as it is crushed, and ends up squashed to the "
            f"fraction {lam} of its original height.",
            f"A crushing front starts {z0} below the top, where the storey that failed is "
            "weaker than the rest, and runs downward.",
            "Everything above the front falls together: the intact block and the rubble it has "
            "already made. The front picks up each storey it passes, so the falling mass grows "
            "as it goes, which is why the front cannot easily be stopped.",
            "The front stops only if the weight above it is smaller than what the next storey "
            "can resist. Nothing else arrests the collapse, however strong the columns are.",
            "When the front reaches the ground the second phase begins. The rubble is now a heap "
            "standing still, and the front turns round and eats upward into the block that is "
            "still falling.",
            "In that second phase the mass above the front shrinks instead of growing, so the "
            "front slows down, and while the storeys still resist it never quite reaches the "
            "top.",
        ]
        if rule.demolition:
            lines.append("Here the first phase is skipped: the bottom storey is taken out at "
                         "rest, as in a demolition, and only the upward phase is run.")
        elif rule.crush_down_only:
            lines.append("Here the run stops when the front reaches the ground, at the end of "
                         "the first phase.")
        return lines
    if isinstance(rule, DaisyworldRule):
        gamma = _sym(spec, rule.death_param)
        opt = _sym(spec, rule.optimum_param)
        a_b, a_w = _sym(spec, rule.albedo_black_param), _sym(spec, rule.albedo_white_param)
        a_g, lift = _sym(spec, rule.albedo_ground_param), _sym(spec, rule.insulation_param)
        lines = [
            f"A planet is covered by bare ground of albedo {a_g} and by two kinds of daisy, dark "
            f"ones of albedo {a_b} and pale ones of albedo {a_w}.",
            f"Both kinds grow fastest at {opt} and not at all more than about seventeen degrees "
            f"either side of it, and both die at the rate {gamma}. Nothing distinguishes them "
            "but their colour.",
            "The planet's albedo is the average of the three, weighted by area, and that albedo "
            "sets how much sunlight the planet keeps and so how warm it is.",
            f"Each patch then sits {lift} degrees away from the planetary temperature for every "
            "unit its own albedo falls below the planet's, so the dark daisies are warmer than "
            "their planet and the pale ones cooler.",
            "That is the whole loop. A cool planet favours the dark daisies, which warm it; a "
            "warm planet favours the pale ones, which cool it.",
            "The run turns the sun up a little at a time and lets the areas settle at each "
            "brightness, so each row is a steady state, not a moment in a transient.",
        ]
        if rule.black_only:
            lines.append("Here only the dark daisies are allowed. Give them the albedo of the "
                         "bare ground and the feedback disappears altogether.")
        elif rule.white_only:
            lines.append("Here only the pale daisies are allowed.")
        if rule.cooling:
            lines.append("Here the sun is dimmed instead of brightened, which does not retrace "
                         "the same path.")
        if rule.quartic:
            lines.append("Here each patch temperature is taken from the fourth-power balance "
                         "rather than from the straight-line approximation to it.")
        return lines
    if isinstance(rule, BitTorrentRule):
        arrive, give_up = _sym(spec, rule.arrival_param), _sym(spec, rule.abort_param)
        down, up = _sym(spec, rule.download_param), _sym(spec, rule.upload_param)
        share, leave = _sym(spec, rule.efficiency_param), _sym(spec, rule.seed_departure_param)
        lines = [
            "A file is being shared by a swarm of two kinds of peer: downloaders, who still want "
            "the file, and seeds, who have it and are handing it out.",
            f"Downloaders arrive at {arrive} a unit of time, whatever the swarm is doing, and "
            f"each one gives up at {give_up}, so an unpopular file loses people.",
            f"Each downloader can take in at most {down}, and each peer of either kind can hand "
            f"out at most {up}.",
            f"The swarm's output is the uploading of the seeds plus {share} of the uploading of "
            "the downloaders, because a downloader has only part of the file and may hold "
            "nothing its neighbour wants.",
            "The completion rate is whichever of those two limits binds: what the downloaders "
            "can swallow, or what the swarm can serve.",
            f"A downloader that finishes becomes a seed, and seeds leave at {leave}, so the "
            "swarm's service capacity leaks away unless completions keep refilling it.",
            "The point of the model is that both sides of the rate grow with the number of "
            "downloaders, so the time to get the file hardly changes as the swarm grows.",
        ]
        if rule.piece_sharing:
            pieces, peers = _sym(spec, rule.pieces_param), _sym(spec, rule.max_peers_param)
            lines.append(f"Here the sharing efficiency is not given but worked out from {pieces} "
                         f"pieces and at most {peers} connections, as the chance that a peer "
                         "holds nothing any of its neighbours lacks.")
        if rule.fluctuations:
            lines.append("Here the two counts also wander: the model is read as its average plus "
                         "a drift back towards it driven by the randomness of arrivals and "
                         "departures, which gives the size of the swings around the average.")
        return lines
    if isinstance(rule, ShellTurbulenceRule):
        shells, ratio = _sym(spec, rule.shells_param), _sym(spec, rule.ratio_param)
        base, beta = _sym(spec, rule.base_wavenumber_param), _sym(spec, rule.coupling_param)
        nu, forced = _sym(spec, rule.viscosity_param), _sym(spec, rule.forced_shell_param)
        lines = [
            f"A turbulent flow is cut down to {shells} scales, each one {ratio} times finer than "
            f"the last, starting at {base}. One complex number stands for the whole of the "
            "motion at each scale.",
            "Each scale pushes on its two nearest neighbours above and its two below, and only "
            "on those, which is what makes the model cheap enough to run for a long time.",
            f"The three coupling strengths are fixed by {beta} alone, chosen so that the pushing "
            "moves energy between the scales without making or destroying any of it.",
            f"Energy is fed in steadily at scale {forced} and nowhere else.",
            f"Each scale is also damped at {nu} times the square of its wavenumber, which is "
            "nothing at all on the coarse scales and overwhelming on the fine ones, so the "
            "energy is burnt off at the bottom of the chain.",
            "Between the feeding and the burning there is nothing but passing on, and the "
            "spectrum there settles on Kolmogorov's -5/3 power law.",
        ]
        if rule.conservative:
            lines.append("Here the forcing and the damping are both switched off, so the chain "
                         "only shuffles its energy between the scales and the total stands "
                         "still: a check on the coupling and on the integrator.")
        else:
            lines.append("The passing on is not steady. Energy goes down the chain in bursts, "
                         "with long quiet stretches between them, which is the intermittency "
                         "the source set out to measure.")
        return lines
    if isinstance(rule, PonziRule):
        deposit, start = _sym(spec, rule.deposit_param), _sym(spec, rule.start_param)
        flow, growth = _sym(spec, rule.inflow_param), _sym(spec, rule.investment_param)
        out, owed = _sym(spec, rule.withdrawal_param), _sym(spec, rule.promised_param)
        earned = _sym(spec, rule.nominal_param)
        lines = [
            "Two sums of money are followed side by side, and the whole model is the difference "
            "between them.",
            f"The first is what the fund has promised its investors. It opens at {deposit} and "
            f"grows at {owed}, the rate the fund advertised.",
            f"The second is the money the fund actually holds. It opens at {start} and grows at "
            f"{earned}, which is what the money is really earning.",
            f"New deposits arrive at {flow} a unit of time at the start, growing at {growth}, and "
            "they are added to both sums: the fund takes the money in and owes it as well.",
            f"Investors take out {out} of the promised capital every unit of time, and that comes "
            "out of the money actually held, not out of the promise.",
            "So the gap between the promise and the holdings is bridged entirely by new money. "
            "While the intake grows fast enough the fund looks healthy; the moment it stops "
            "growing the withdrawals eat what is left.",
            "The fund fails when its real holdings reach zero, however large the promised capital "
            "is at that moment, and whether it will is settled by the signs of a few combinations "
            "of the rates, before the run starts.",
        ]
        if rule.no_switch:
            lines.append("Here the first flow of deposits runs to the end, so the run shows what "
                         "the scheme looks like while the intake is still growing.")
        else:
            moment = _sym(spec, rule.switch_time_param)
            second = _sym(spec, rule.new_inflow_param)
            later = _sym(spec, rule.new_investment_param)
            lines.append(f"At {moment} the intake changes to {second} growing at {later}, while "
                         "both sums carry on from where they stood. That is how the source "
                         "follows a scheme whose new money dries up.")
        return lines
    if isinstance(rule, SeismicityRule):
        friction, stress = _sym(spec, rule.friction_param), _sym(spec, rule.normal_stress_param)
        rate, reference = (_sym(spec, rule.stressing_rate_param),
                           _sym(spec, rule.reference_rate_param))
        background = _sym(spec, rule.background_param)
        jump = _sym(spec, rule.shear_step_param)
        lines = [
            "A patch of crust holds a great many places where an earthquake could start, each "
            "one creeping towards its own failure at its own pace.",
            "Rather than follow them one by one, the model carries the whole population in a "
            f"single number, and the rate of earthquakes is {background} divided by that number "
            f"times {reference}.",
            f"Left alone under steady stressing at {rate} the number settles, and the patch "
            "produces earthquakes at a steady background rate.",
            f"The one combination that matters is {friction} times {stress}: it is the stress "
            "change that makes a real difference to how soon these places fail.",
            f"A nearby earthquake raises the stress here by {jump} all at once. That divides the "
            "state by the exponential of the step over that combination, so the rate is "
            "multiplied by the same factor, which for a step of a few times the combination is "
            "a factor of tens or hundreds.",
            "The stressing then goes on and the state climbs back, so the rate decays. That "
            "decay is Omori's law, and the time it takes is the combination divided by the "
            "stressing rate, whatever the size of the step was.",
            "A drop in the squeezing across the fault does the same work as a rise in the shear "
            "stress, which is how the model handles water pumped into or out of the ground.",
        ]
        if rule.held_fixed:
            lines.append("Here the stressing stops at the step, so nothing brings the state "
                         "back and the rate falls as one over the time for ever: Omori's law "
                         "in its bare form.")
        elif rule.logarithmic:
            lines.append("Here the stress after the step rises with the logarithm of the time "
                         "rather than steadily, which is what the ground does as a deep "
                         "afterslip relaxes.")
        else:
            lines.append("The run also counts the earthquakes from a ring around the rupture, "
                         "where the stress change falls off with distance. Because the near "
                         "parts of the ring quieten before the far parts, the count from the "
                         "whole ring decays more slowly than any one place in it, and the "
                         "visible edge of the aftershock zone creeps outwards.")
        return lines
    if isinstance(rule, NeuralCellularAutomatonRule):
        channels, hidden = _sym(spec, rule.channels_param), _sym(spec, rule.hidden_param)
        mature = _sym(spec, rule.threshold_param)
        drop = _sym(spec, rule.dropout_param)
        rounds = _sym(spec, rule.iterations_param)
        lines = [
            f"Every cell of a square grid holds {channels} numbers: three of colour, one that "
            "says how solidly alive it is, and the rest hidden signals it can use as it likes.",
            "A cell can see only its eight neighbours. What it sees is its own numbers together "
            "with how fast each of them is changing across the grid and down it, measured with "
            "the pair of Sobel filters any image processor would use.",
            f"It feeds that through a small network, {hidden} units wide with a rectifier, and "
            "the network's output is added to its own numbers. Every cell runs the same "
            "network, so the whole organism is one rule.",
            "The output layer starts at zero, so before any training the cells do nothing at "
            f"all. The network is then trained for {rounds} rounds by running the automaton "
            "from a seed, comparing the picture it grew with the target, and pushing the error "
            "back through every step of the run.",
            f"Cells do not share a clock: at each step a fraction {drop} of the updates is "
            "simply dropped, so neighbours act at different moments.",
            f"A cell with no neighbour whose alpha is above {mature} is wiped to zero, which "
            "stops anything growing where there is no organism and makes the pattern spread "
            "one ring of cells at a time.",
            "Training starts not only from the seed but from grids the automaton has already "
            "reached, so the target becomes a shape the cells return to rather than one they "
            "pass through on their way to something else.",
        ]
        if rule.synchronous:
            lines.append("Here every cell updates at every step, the usual cellular automaton, "
                         "which is what the source's stochastic update is a departure from.")
        if rule.no_alive_masking:
            lines.append("Here dead cells are left to carry state, so signals can run through "
                         "empty space instead of only through the organism.")
        if rule.damaged:
            lines.append("Here the pattern is cut in half once it has grown, to see whether the "
                         "cells can put it back.")
        return lines
    if isinstance(rule, RecurrentMobilityRule):
        people = _sym(spec, rule.people_param)
        out, back = _sym(spec, rule.commuting_param), _sym(spec, rule.return_param)
        basic, heal = _sym(spec, rule.reproduction_param), _sym(spec, rule.recovery_param)
        share = _sym(spec, rule.invaded_param)
        lines = [
            "Each node of the network is a town, and the bigger towns are the better connected "
            f"ones: a town with twice the neighbours has twice the residents, {people} on "
            "average.",
            f"People commute. Each one leaves home at the rate {out}, picking among the "
            "neighbouring towns in proportion to how large they are, and comes home after "
            f"{back}. Nobody wanders: everyone has an address they return to, which is what "
            "separates this from ordinary diffusion.",
            "Wherever a person is standing at a given moment, that is who they mix with. A "
            "town's infection pressure is built from everyone present in it, residents and "
            "visitors together.",
            f"Within that mixture the epidemic is the ordinary one: a reproductive number "
            f"{basic} and recovery at {heal}, so an outbreak takes hold in a town only if "
            f"{basic} is above one.",
            "That is the first threshold, and it is not the interesting one. The interesting "
            "question is whether the contagion gets out of the town it started in, and it does "
            "so only by riding along with a commuter: either a visitor brings it in, or a "
            "resident catches it while away and brings it home.",
            "A few imported cases may simply fail to start anything, and that is why there is a "
            "second threshold. Count how many fresh towns each invaded town passes the "
            "contagion to; if that number is below one the outbreak stays local however large "
            "the epidemic is inside each town.",
            "That number depends on the commuting rate and the time away only through their "
            "product, and on the network only through the first four moments of its degrees, "
            "so a network with a few very well connected towns spreads the contagion at much "
            "lower commuting rates than an even one.",
            f"A town is counted as invaded here once {share} of its residents have caught it.",
        ]
        if rule.no_commuting:
            lines.append("Here nobody leaves home at all, so the contagion is stuck in the one "
                         "town it started in.")
        if rule.heavy_tailed:
            lines.append("Here the network is drawn with a heavy-tailed degree distribution, "
                         "the source's heterogeneous case, rather than a Poisson one.")
        return lines
    if isinstance(rule, CorePeripheryRule):
        share = _sym(spec, rule.manufacturing_param)
        swap = _sym(spec, rule.elasticity_param)
        ship = _sym(spec, rule.transport_param)
        pace = _sym(spec, rule.speed_param)
        lines = [
            "There are two regions and two kinds of people. Peasants grow food, are split "
            "evenly between the regions and cannot move. Workers make manufactures and can "
            "move wherever they like.",
            f"Everybody spends a share {share} of their income on manufactures and the rest on "
            f"food. The varieties of manufactures substitute for one another at {swap}, which "
            "is also, upside down, the strength of the economies of scale in making them.",
            f"Food travels free, but of any manufactured good shipped to the other region only "
            f"{ship} arrives: the rest melts away on the journey. That is the only cost of "
            "distance in the model, and it is the whole of geography.",
            "Given how the workers are divided, the wages and prices settle: each region's "
            "firms sell to both markets, and what they can pay their workers follows from what "
            "they sell.",
            "Three forces then pull in different directions. Firms want to be where the "
            "customers are, and the customers are the workers, so the bigger region pays "
            "better. The bigger region also makes more of what people buy at home, so its "
            "prices are lower and the same money goes further. Against both, the bigger region "
            "has more firms chasing the same local peasants, which pushes its wages down.",
            f"Workers compare what their wage will actually buy, prices included, and move "
            f"towards the better region at the rate {pace}.",
            "So whether the regions even out or split into a factory core and a farming "
            "periphery is not a matter of geography or history but of those three numbers.",
        ]
        if rule.nominal_wages:
            lines.append("Here the workers look only at the money wage and ignore what things "
                         "cost where they are going, which switches off one of the two forces "
                         "pulling them together.")
        else:
            lines.append("There is a second way to ask the same question, which the source "
                         "answers in closed form: if every factory were already in one region, "
                         "could a single firm make money by defecting to the other? If not, a "
                         "core can hold.")
        return lines
    if isinstance(rule, CreditCyclesRule):
        rate = _sym(spec, rule.interest_param)
        keep = _sym(spec, rule.durability_param)
        turn = _sym(spec, rule.investing_param)
        crop = _sym(spec, rule.productivity_param)
        cost = _sym(spec, rule.trees_param)
        slope = _sym(spec, rule.elasticity_param)
        hit = _sym(spec, rule.shock_param)
        lines = [
            "Land is fixed in supply and two kinds of firm use it. Farmers get more out of a "
            f"unit of land, {crop} of tradable crop a period, but their skill is their own: "
            "they cannot be made to keep working, so no lender will advance them more than "
            "what their land would fetch if they walked away.",
            "Gatherers get less out of the land and face diminishing returns, but nothing "
            "about them is special, so they borrow and lend freely at the going rate.",
            f"That makes the gatherers the ones who price land. They hold it up to the point "
            f"where its marginal product covers its user cost: today's price less tomorrow's "
            f"price discounted at {rate}. The same user cost is what a farmer has to find out "
            "of his own pocket for every unit he buys, because the rest is borrowed against "
            "the land itself.",
            "So the farmers' land is limited by their net worth, and their net worth is mostly "
            "the value of the land they already hold.",
            f"Now hit the economy with a one-off productivity shock {hit}. The farmers earn "
            "more, so they can put more down, so they bid for more land, so the user cost "
            "rises to clear the market. But the land price is the whole discounted stream of "
            "future user costs, and the shock raises those too, so the price jumps today by "
            "more than one period's worth. That capital gain lands on the farmers' balance "
            "sheets, which lets them hold yet more land.",
            "The shock is over in a period; the effect is not. The land the farmers keep this "
            "period is what they earn from next period, which is what they can put down next "
            "period, and so on down the chain.",
            f"Two things turn that persistence into a cycle. New land needs trees costing "
            f"{cost} a unit, which the farmers must also pay for and which survive at {keep} a "
            f"period, so a purchase commits them for years; and only {turn} of them can invest "
            "in any one period, so the response builds up after the shock instead of decaying "
            "from it.",
            "What results is a predator and its prey: the farmers' landholding feeds their "
            "borrowing, and their borrowing, once it is large enough, eats into the net worth "
            "that holds the land up. The two chase each other round for about ten years before "
            "they settle.",
            f"How far the quantities move rather than the prices is settled by {slope}, how "
            "readily the gatherers give up land when its user cost rises.",
            "The land price is not carried forward like the land and the debt: it is whatever "
            "today's market says the future is worth, so the run has to find it. All but one "
            "value of it sends the economy off into a bubble or a crash, and that one is found "
            "by trying values and following each to see whether the economy comes back to "
            "rest.",
        ]
        if rule.pegged_price:
            lines.append("Here next period's land price is nailed to its old value, so the "
                         "capital gain of the shock lasts exactly one period. What is left is "
                         "the static multiplier alone, and the farmers' land moves by no more "
                         "than the shock itself.")
        elif rule.basic_model:
            lines.append("Here there are no trees and every farmer can invest every period, "
                         "which is the source's simpler model: the same amplification on "
                         "impact, much larger because there is no cost of trees to dilute the "
                         "leverage, but a geometric decay afterwards instead of a cycle.")
        return lines
    if isinstance(rule, TrafficGktRule):
        aim = _sym(spec, rule.desired_param)
        queue = _sym(spec, rule.jam_density_param)
        ease = _sym(spec, rule.relaxation_param)
        gap = _sym(spec, rule.headway_param)
        look = _sym(spec, rule.anticipation_param)
        lines = [
            "A lane of freeway is treated as a fluid: at every point of the road there is a "
            "density of vehicles and an average velocity, and the two of them are all there "
            "is. No individual car is followed.",
            "Vehicles are conserved, so the density only changes because more of them come in "
            "at one end of a stretch than leave at the other.",
            f"The velocity does two things. Left alone, drivers work their way up to the "
            f"velocity {aim} they would like, taking a time of order {ease} about it.",
            f"Against that they brake. How hard is the whole model: it grows as the gap to "
            f"the traffic in front closes on the safe gap, which is the time headway {gap} "
            f"times the velocity plus the length of a standing vehicle, {queue} of them to the "
            "kilometre.",
            f"The one thing that sets this apart from the fluid models of traffic before it: "
            f"the braking is not a response to the traffic where the driver is, but to the "
            f"traffic {look} safe gaps further down the road, which is where a driver is "
            "actually looking.",
            "How hard the braking is also depends on how much faster the driver is than the "
            "traffic at that point ahead. Much faster and the braking is severe; slower, and "
            "there is no braking at all, however small the gap, because the gap is opening.",
            "Drivers do not all travel at the same speed, and the spread matters twice over. "
            "It makes a cluster of vehicles spread out on its own, as the faster ones leave "
            "it behind, and it sets how often a driver meets somebody slower. The spread is "
            "wider in congestion than in free traffic, which the model puts in as a function "
            "of density alone.",
            "The road here is closed into a ring, and the run starts from traffic of one "
            "density everywhere, flowing at the velocity that density settles at, with one "
            "local disturbance added: a bump of extra density with a shallower dip ahead of "
            "it, which is the shape any disturbance in traffic turns into within a minute.",
            "Whether that disturbance dies away or grows is the whole question. At low "
            "density the drivers coming up behind it can get past without braking and it "
            "disperses. Higher up, enough of them brake to raise the density further, which "
            "makes the next ones brake harder, and the feedback runs until the traffic is "
            "nearly stopped. Higher still, everybody is already going slowly enough that "
            "there is nothing to amplify, and traffic is steady again.",
            "What comes out of a jam is the striking part: whatever density the jam grew out "
            "of, the queue inside it and the flow leaving it come out the same.",
        ]
        if rule.local_braking:
            lines.append("Here the braking is read where the driver is rather than ahead, "
                         "which is what the earlier fluid models did. Nothing is anticipated, "
                         "and the sharp upstream edge of a jam has nothing holding it "
                         "together.")
        if rule.constant_variance:
            lines.append("Here the spread of velocities is the same fraction of the squared "
                         "velocity at every density, which is the source's own simplification "
                         "for qualitative work; the sharp drop in velocity at the transition "
                         "to congested traffic goes with it.")
        return lines
    if isinstance(rule, OtcRule):
        stock = _sym(spec, rule.supply_param)
        charge = _sym(spec, rule.cost_param)
        meet = _sym(spec, rule.investors_param)
        find = _sym(spec, rule.dealers_param)
        split = _sym(spec, rule.seller_param)
        cut = _sym(spec, rule.dealer_param)
        lines = [
            f"There is an asset that pays a steady dividend, and a share {stock} of the "
            "investors can hold one unit of it. There is no exchange: to trade it you have to "
            "find somebody.",
            f"At any moment an investor either wants the asset or does not. The ones who do "
            f"not still collect the dividend if they are holding it, but they pay {charge} a "
            "year for the privilege, which is what makes them want to sell. Who wants it and "
            "who does not keeps changing.",
            "So there are four kinds of investor: wanting and holding, wanting and not "
            "holding, not wanting and holding, not wanting and not holding. Only two of them "
            "have anything to gain from each other.",
            f"Two investors with gains from trade run into each other at the rate {meet}, "
            f"counting both directions. Either of them runs into a dealer at the rate {find}. "
            "Nothing else happens.",
            f"When a trade is possible the two parties bargain, and the price lands between "
            f"what the seller would need and what the buyer would pay: the seller gets "
            f"{split} of the gains from another investor, and a dealer takes {cut} of them "
            "from either side.",
            "What a seller would need and what a buyer would pay are not given from outside. "
            "They are what each of them expects from carrying on without the trade, which "
            "depends on how soon somebody else would turn up, which depends on how many of "
            "the other kind there are. The prices and the population of types settle "
            "together.",
            "Dealers hold no inventory: whatever they buy they pass straight on in the "
            "interdealer market. That means they must buy and sell at the same rate, so "
            "whichever side of the market is longer gets rationed, and the interdealer price "
            "sits at that side's own valuation.",
            "The asset therefore trades below what it would be worth if it could be traded "
            "instantly, and the gap is the price of having to search for a counterparty. The "
            "faster either kind of search is, the smaller the gap.",
            "The spread a dealer quotes moves the other way for the two kinds of search. "
            "Investors who can find each other easily do not need the dealer and it has to "
            "quote tighter; investors who can quickly find another dealer also bargain "
            "better, so long as this one does not have all the power to begin with.",
            "The run starts with the asset in the worst hands it can be in and watches the "
            "market sort it out, pricing the asset as it goes.",
        ]
        if rule.monopolistic:
            lines.append("Here one dealer has all of the bargaining power. Easier access to "
                         "it now makes the spread wider rather than narrower, because the "
                         "investors' threat to go and find each other instead gets weaker as "
                         "the dealer does more of the trading.")
        if rule.no_marketmakers:
            lines.append("Here there are no dealers at all, which is the market this model "
                         "started from: investors can only trade when they run into each "
                         "other.")
        return lines
    if isinstance(rule, HedgingFeedbackRule):
        return [
            "A share rho of the market replicates option payoffs. At each price the engine "
            "works out how much of the underlying those strategies want to hold: the hedge "
            "demand phi of Eq. 4.18, a mixture of Black-Scholes deltas over the book's "
            "strikes and maturities, and its elasticity Gamma = x dphi/dx.",
            "The rest of the market has to take the other side, and it does so at a finite "
            "elasticity, so the hedgers' trades move the price. In the continuous-trading "
            "limit that leaves the price a diffusion whose volatility is the reference one "
            "times (1 - rho phi) / (1 - rho phi - rho Gamma), Eq. 3.15: one when nobody is "
            "hedging, and larger the steeper the hedge demand is.",
            "Because the hedging strategies are themselves computed at a fixed input "
            "volatility, the input has to be consistent with the volatility it produces. The "
            "engine iterates the map of Proposition 4.4 to the super-volatility of "
            "Definition 4.3, the smallest input that is nowhere below the market volatility "
            "it causes, and hedges at that.",
            "It then runs one path of the resulting diffusion, rebalancing a Black-Scholes "
            "hedge of a single call at each step out of a cash account that absorbs the "
            "trades, and accumulates both the error the hedge actually makes and the "
            "integral of the Eq. 4.20 rate, which is what Proposition 4.2 says that error "
            "comes to in continuous time.",
        ]
    if isinstance(rule, LatentBookRule):
        return [
            "The state is not a set of nodes but a density on the price axis: the volume of "
            "buy intentions at each price less the volume of sell intentions there. Where it "
            "crosses zero is the price.",
            "Latent orders drift and diffuse as their owners reassess them, they are "
            "cancelled after a while, new ones rain down on the right side of the price, and "
            "a buy meeting a sell is a trade that removes both. The reaction rate drops out "
            "of the equation for the difference of the two densities, which is why the model "
            "has so few parameters.",
            "Left alone that equation settles into a book that is flat far from the price "
            "and linear through it, with a slope set by the volume the market transacts per "
            "unit time divided by the diffusion constant. That slope is the market's latent "
            "liquidity, and it is the only thing the impact of a meta-order depends on.",
            "A meta-order is an extra flow of orders deposited at the price itself. The "
            "engine steps the diffusion forward on a grid, adds that flow in the two cells "
            "either side of the current price, and reads the new price off the zero of the "
            "field, which is the source's own suggestion for handling a schedule that is not "
            "constant.",
            "Because the book is linear and a meta-order eats into it from the middle, the "
            "price it has to reach to find a given volume goes as the square root of that "
            "volume, which is the square-root impact law the paper exists to explain.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look for in a run, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, BudwormRule):
        return [
            "budworm per branch: flat and tiny for three decades, then two orders of magnitude "
            "in about two years. That jump is the whole model.",
            "largest_surface_fraction: how far the forest got before the outbreak caught it. "
            "The outbreak arrives at a particular size of forest, not at a particular year.",
            "scaled_growth_at_largest_forest against upper_fold: the outbreak is the moment the "
            "first of these passes the second and the quiet equilibrium stops existing.",
            "consumption_ratio: above a quarter the trees cannot hold a balance against a full "
            "outbreak, so the forest has to collapse.",
            "mean_period in the regenerating variant: how long the forest takes to grow back to "
            "the size at which the birds lose their grip again.",
        ]
    if isinstance(rule, ProgressiveCollapseRule):
        return [
            "tower top: the height of the top of the building. It falls almost as fast as a "
            "stone would, and flattens out at the height of the rubble heap.",
            "times_free_fall: the duration against a free fall from the same height. Crushing "
            "every storey on the way down costs surprisingly little time.",
            "arrested: whether the front stopped. Raise the crushing energy a storey and watch "
            "for the value at which this turns true; the tower top then barely moves.",
            "crush_down_time against duration: how much of the collapse is the first phase. "
            "Almost all of it, because the second phase has only the rubble height to cover.",
            "weight_at_start against force_at_start: the comparison the whole model turns on. "
            "If the first is the larger, the collapse begins.",
        ]
    if isinstance(rule, DaisyworldRule):
        return [
            "effective temperature against lifeless temperature: the first is nearly flat while "
            "daisies are present and the second climbs steadily. That gap is the whole point.",
            "black area and white area: the dark ones come first, the pale ones take over, and "
            "the crossing is where the sun is bright enough to suit neither alone.",
            "bare ground: the same fraction at every brightness where both kinds live, which is "
            "what the closed form predicts.",
            "black temperature and white temperature: fixed at their two values while both kinds "
            "coexist, however bright the sun.",
            "the slope of the effective temperature in that range: slightly downward, so the "
            "planet cools as its sun brightens.",
            "temperature_span_with_life against temperature_span_without_life: the regulation, "
            "in one number.",
        ]
    if isinstance(rule, BitTorrentRule):
        return [
            "downloaders and seeds: both climb to a level and stay there. Raising the arrival "
            "rate raises both roughly in step.",
            "measured_download_time against download_time: the swarm's own number against the "
            "closed form. It is the headline of the model, and it barely moves with the arrival "
            "rate.",
            "upload_limited: which of the two limits binds. When it is false, the file is going "
            "out as fast as the downloaders can take it.",
            "sharing_efficiency: with the piece-sharing variant this is worked out rather than "
            "given, and it is close to one for anything but a tiny swarm.",
            "swarm_dies: whether the seeds leak away faster than the downloaders can replace "
            "them, in which case there is no steady swarm at all.",
            "slowest_decay: how fast the swarm recovers from a disturbance. The closer to zero, "
            "the longer a shock lingers.",
        ]
    if isinstance(rule, ShellTurbulenceRule):
        return [
            "spectrum_slope: the slope of the energy spectrum over the middle scales. It should "
            "sit near -5/3, and it does, a little steeper.",
            "mean_flux against mean_dissipation: the energy crossing the middle of the chain "
            "against the energy burnt at the bottom. They are the same number, which is what a "
            "cascade means.",
            "flux_spread_over_inertial_range: how flat the flux is across those scales. Small is "
            "the point: the energy is only passing through, not piling up.",
            "flux through the inertial range over time: not steady at all, but bursts with quiet "
            "stretches between them.",
            "transfer_kurtosis: how burst-like that is, against the 3 of a bell curve. It is "
            "tens.",
            "dissipation_wavenumber: where the burning takes over, which should fall near the "
            "top of the chain. If it falls inside it, the chain is too short for this viscosity.",
            "energy with the conservative variant: dead flat, which is the check that the "
            "coupling and the step are right.",
        ]
    if isinstance(rule, PonziRule):
        return [
            "fund against promised capital: the two lines pull apart from the first day. The gap "
            "between them is the hole, and it is there long before anything goes wrong.",
            "fund over time: it climbs while the intake grows, turns over soon after the intake "
            "stalls, and falls to nothing.",
            "new deposits against withdrawals: the crossing of these two is the moment the "
            "scheme is finished, whatever the fund still holds.",
            "positive_zeros: nought means the fund never runs out, one means it collapses, two "
            "mean it collapses and would recover if the hole were filled. It is read off the "
            "rates alone, with no run at all.",
            "turning_time_after_switch and turning_value_after_switch: the closed form's peak, "
            "which the run should pass through.",
            "shortfall: what the fund owes beyond what it holds. For a real endowment this is "
            "negative.",
            "critical_start: the money the fund would have had to open with for its holdings to "
            "grow on their own. Below it the scheme is borrowing from the future from day one.",
        ]
    if isinstance(rule, SeismicityRule):
        return [
            "rate over background: the whole story in one line. It jumps at the step and then "
            "decays back to one.",
            "initial_rate_over_background: the jump itself, which is the exponential of the "
            "stress step divided by A times the normal stress, and nothing else.",
            "aftershock_duration: how long the sequence lasts. It does not depend on how big "
            "the step was, only on how fast the region is being stressed.",
            "merge_time against aftershock_duration: between these two the decay is a clean one "
            "over the time. Outside them it is flat at either end.",
            "omori_a and omori_b: the two numbers a seismologist fits to an aftershock sequence, "
            "here read straight off the stress step and the stressing rate.",
            "rate from the ring: the count from a region rather than a point, which decays more "
            "slowly, near the t^-0.8 the source reports.",
            "rate_at_distance against distance: the shape of the aftershock cloud at the end of "
            "the run, and zone_edge, where its visible edge has reached.",
        ]
    if isinstance(rule, NeuralCellularAutomatonRule):
        return [
            "loss against the target: high at the seed, down to a few thousandths by the "
            "training horizon, and then roughly level. That it stays level is the point.",
            "living cells against target_cells: the organism should settle at about the size of "
            "the pattern and stop, which is harder than it sounds for a rule with no idea how "
            "big it is.",
            "alpha over the grid at the end against target_alpha: the picture the cells grew "
            "beside the one they were asked for.",
            "the loss of a run with no training at all: flat, because the output layer starts "
            "at zero and the cells idle.",
            "the loss well past the training horizon: it creeps up. The source says the same of "
            "many of its own models, and the sample pool slows the drift without ending it.",
            "the damaged variant: whether the cells put the pattern back. Trained without "
            "damage, they largely do not.",
            "parameters: about eight thousand numbers, the whole genome of the organism.",
        ]
    if isinstance(rule, RecurrentMobilityRule):
        return [
            "invasion_number against one: the whole question, settled before the run starts. "
            "Above one the contagion goes everywhere, below it nowhere.",
            "subpopulations invaded over time against commuting_ratio: raise the commuting rate "
            "past critical_ratio and this jumps from a handful of towns to most of them.",
            "critical_ratio: the product of commuting rate and time away at which that happens. "
            "Either one can be the lever, which is the point of the source's phase diagram.",
            "share_of_people_infected against predicted_attack_rate: where the contagion does "
            "spread, almost every town has its own outbreak and the two agree.",
            "subpopulations_with_a_case against subpopulations_invaded: the gap is the towns "
            "that received cases and shrugged them off, which is the stochastic effect the "
            "threshold is made of.",
            "the heavy-tailed variant's critical_ratio against the Poisson one's: lower, even "
            "with a smaller mean degree, because the threshold lives on the high moments.",
            "people away from home: flat once the commuting has settled, at the share Eq. 2 "
            "predicts.",
        ]
    if isinstance(rule, CorePeripheryRule):
        return [
            "share of workers in region one: it either returns to a half or runs away to "
            "nearly one. There is nothing in between, which is the point.",
            "wage_gap_slope: whether the real wage gap widens or narrows as one region grows. "
            "Positive and the regions pull apart; negative and they come back together.",
            "real_wage_ratio against share: the curve of the source's Fig. 1. Lower the "
            "transport cost and it turns over from falling to rising.",
            "defection_index against one: the same answer from the other direction, read off "
            "the three parameters with no run at all.",
            "sustain_point: how much of a shipment has to survive the journey before a core "
            "can hold. Below it, no concentration is stable.",
            "price index ratio and nominal wage ratio: the two forces pulling apart, and which "
            "of them is doing the work at a given transport cost.",
            "income ratio at the end: in a fully concentrated world it settles at one plus the "
            "manufacturing share over one minus it, whatever else is true.",
        ]
    if isinstance(rule, CreditCyclesRule):
        return [
            "price_impact against the size of the shock: a 1 percent shock moves the land "
            "price by a third of a percent, which sounds small until you notice that in a "
            "model without credit constraints it would not move at all.",
            "land_impact and debt_impact: what the shock does on the day. Both are smaller "
            "than the peak, which is the point of the staggering.",
            "land_peak_period and debt_peak_period: the quantities go on building for seven "
            "or eight periods after the shock has gone, and the land price, which peaks at "
            "once, leads them.",
            "half_cycle: how long it takes the farmers' land to come back through its old "
            "level. Double it for the length of the cycle, which is about forty periods, or "
            "ten years.",
            "decay_rate against the measured path: the rate of Eq. 27, which falls when fewer "
            "farmers invest each period and when trees cost more, so both make the cycle last "
            "longer.",
            "oscillates, with lower_bound and upper_bound: outside those bounds on the supply "
            "elasticity the economy returns to rest without cycling at all.",
            "predicted_price_impact and predicted_land_impact against the measured ones: the "
            "closed forms are a linearisation, so they sit a few percent above the nonlinear "
            "path at a shock of this size and converge on it as the shock shrinks.",
            "output_rise against the 1 percent direct effect of the shock: the cumulative "
            "indirect effect over the first half of the cycle is the larger of the two.",
        ]
    if isinstance(rule, TrafficGktRule):
        return [
            "jam amplitude: the difference between the highest and lowest density on the "
            "road. It either falls back to nothing or grows to tens of vehicles a kilometre, "
            "with very little in between.",
            "jam_density and outflow_density at the end of runs started from different "
            "average densities: they come out the same, which is what real traffic does and "
            "what a model has to reproduce.",
            "outflow: about 1800 vehicles an hour and lane, the figure measured behind every "
            "kind of congestion from a motorway jam to a queue at a traffic light.",
            "group_velocity: the downstream edge of a jam walks backwards at about 15 km an "
            "hour, again a number that hardly depends on anything else.",
            "clusters: one cluster or a whole cascade of stop-and-go waves, which is the "
            "difference between traffic that is merely metastable and traffic that is "
            "linearly unstable.",
            "capacity and capacity_density against the average flow of the run: once the "
            "waves have formed the road carries noticeably less than its equilibrium curve "
            "says, which is why that curve cannot be calibrated on congested data.",
            "scaled_desired against 59, and globally_stable with it: below that, no "
            "perturbation of any size breaks the traffic up, which at these parameters means "
            "a relaxation time under about twelve seconds.",
            "overcrowded: a density that reaches a standing queue is the model's signature of "
            "an accident, which is what happens when drivers are given too long to react.",
        ]
    if isinstance(rule, OtcRule):
        return [
            "low owners: the assets sitting in the wrong hands. It falls fast at first and "
            "then crawls, because the last few misallocated units are the hardest to find a "
            "counterparty for.",
            "inter-investor price against walrasian: the gap between them is the illiquidity "
            "discount, and it is what the whole model is about.",
            "bid-ask spread: the dealer's share of the gains from trade. Watch which way it "
            "moves when the dealer is easier to reach, which is the one place competing and "
            "monopolistic dealers behave in opposite ways.",
            "bid-ask spread against the two search intensities: easier search between "
            "investors always closes it, easier access to a dealer only closes it when the "
            "dealer's power is short of total.",
            "illiquidity_discount as either intensity is raised a long way: it goes to "
            "nothing, and both the allocation and the price end up where a frictionless "
            "market would put them.",
            "investors_short_side: which side of the market the dealers ration, which is "
            "settled by the supply against the share of investors who want the asset, and "
            "which side it is decides whose valuation the interdealer price sits at.",
            "trades a year: the volume the market does, which is the direct trades plus "
            "whatever the dealers can match.",
            "holding_cost: the dividend the economy throws away each year on assets held by "
            "investors who do not want them.",
        ]
    if isinstance(rule, HedgingFeedbackRule):
        return [
            "market volatility against the reference one: the whole point of the model is "
            "the gap between them, and it is widest where the hedged book has its gamma.",
            "demand elasticity against elasticity_bound: Proposition 4.1 says the feedback "
            "can only be as strong as the book is concentrated, and the bound depends on the "
            "spread of strikes alone, not on the price or the volatility.",
            "spread: halve it and the feedback roughly doubles. This is the one parameter "
            "the source never prints, and the one everything else is most sensitive to.",
            "super_volatility against reference_volatility: how much extra volatility a "
            "hedger has to assume before the assumption is self-consistent.",
            "predicted error: with the super-volatility it only ever rises, because the "
            "input volatility is everywhere at least the market's; with reference_input set "
            "it only ever falls, and the hedge ends short of the payoff.",
            "tracking error against predicted error: the first is the second plus a "
            "rebalancing error that shrinks with the step, so at a feasible step the two "
            "agree only on average over paths, not path by path.",
            "hedge demand: how much of the underlying the program traders hold, which runs "
            "from nothing far below the book to the whole of it far above.",
            "max_volatility_ratio as the weight is raised: the feedback grows faster than "
            "the weight, and past some weight no equilibrium price clears at all, which is "
            "the model's version of a market that has broken.",
        ]
    if isinstance(rule, LatentBookRule):
        return [
            "price against square-root prediction: during the execution they should lie on "
            "top of each other, which is the exact solution of the source's Eq. 12.",
            "amplitude against predicted_amplitude: the amplitude of that square root, which "
            "the source's Fig. 2 shows running from proportional to the trading rate at a "
            "slow execution to proportional to its square root at a fast one.",
            "impact against slow_limit and fast_limit: whether this execution is in the "
            "propagator regime, where the impact still depends on how fast you trade, or in "
            "the non-linear one, where it depends only on how much.",
            "decayed: how much of the impact survives once the order stops. It never goes to "
            "nothing, but it falls as the inverse square root of the time.",
            "bid and ask against price: a fast meta-order leaves the book asymmetric, with "
            "much less volume behind the price than in front of it, which is what makes "
            "turning the order round so expensive.",
            "reversal_time against predicted_reversal_time: how long a reversed order takes "
            "to undo its own impact, which is a third of the duration in the propagator "
            "limit and much shorter when the execution was fast.",
            "cost: the money the round trip loses. It cannot be negative, which is the "
            "source's proof that the model cannot be used to manufacture a profit.",
            "book against linear book in the node output: how far from the price the "
            "meta-order has dug a hole, and how quickly the stationary shape takes over "
            "again away from it.",
        ]
    return None
