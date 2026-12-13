"""Explanations for the road-traffic models: Nagel–Schreckenberg (PM-154),
Biham–Middleton–Levine (PM-246), both run by engine E1, and the intelligent
driver model (PM-199), run by engine E4.

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic
from .spec import ModelSpec, OdeRule, VehicleCellRule


def _sym(spec: ModelSpec, name: str | None) -> str:
    return (spec.param(name).symbol or name) if name is not None else ""


def _is_car_following(rule: Any) -> bool:
    return isinstance(rule, OdeRule) and rule.system == "car-following"


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if _is_car_following(rule):
        s = {n: _sym(spec, n) for n in ("desired_speed", "time_headway", "max_acceleration",
                                        "comfortable_deceleration", "acceleration_exponent",
                                        "jam_distance")}
        return [
            "There is no network: the model is a single lane of identical vehicles that cannot "
            "overtake. Each driver looks only at the vehicle directly in front.",
            f"On an empty road a driver accelerates with {s['max_acceleration']} from rest and ever "
            f"more gently as the speed nears the desired speed {s['desired_speed']}; the exponent "
            f"{s['acceleration_exponent']} sets how late the acceleration fades.",
            f"Behind another vehicle the driver wants a gap of {s['jam_distance']} plus "
            f"{s['time_headway']} seconds of travel at the present speed, and more when closing in "
            "on the vehicle in front. The wanted gap divided by the actual gap, squared, is "
            "subtracted from the acceleration: when the actual gap equals the wanted one the "
            "driver neither gains nor loses speed on a free road at rest, and a smaller gap means "
            "braking.",
            f"The extra gap wanted while closing in is chosen so that a driver who approaches a "
            f"slower or standing vehicle brakes in time, with about {s['comfortable_deceleration']} "
            "when all goes well and harder when the situation has become critical.",
            "On the ring road every vehicle follows another. The run starts with equal gaps and all "
            "vehicles at the speed at which those gaps are kept, except one vehicle that starts a "
            "little slower: the disturbance whose fate the run shows.",
            "On the line the first vehicle follows an obstacle that moves at a constant speed (a "
            "standing obstacle at speed 0); further vehicles queue behind the first.",
            "There is no randomness: the same settings always give the same run. The equations are "
            "integrated numerically to high accuracy up to the time limit you set. Lengths are in "
            "metres and times in seconds.",
        ]
    if not isinstance(rule, VehicleCellRule):
        return None
    if len(rule.streams) == 1:
        vmax, p, rho, length = (_sym(spec, n) for n in (rule.max_speed, rule.slowdown, rule.density,
                                                         rule.length))
        return [
            f"There is no network: the road is one lane of {length} cells closed into a ring. A cell "
            f"is empty or holds one car; there are {rho} cars per cell.",
            f"Every car has a speed, a whole number of cells per time step between 0 and {vmax}.",
            "In each time step all cars do four things at the same moment. First, a car that is "
            f"slower than {vmax} speeds up by one.",
            "Second, a car that would run into the car in front slows down to the number of empty "
            "cells between them.",
            f"Third, with probability {p} a car that is moving slows down by one for no reason. This "
            "stands for uneven driving and is the only randomness.",
            "Fourth, every car moves forward by its speed.",
            "The run starts with the cars on cells chosen at random, all standing. It has no natural "
            "end: it stops at the step limit you set.",
        ]
    n, p, share = (_sym(spec, x) for x in (rule.length, rule.density, rule.stream_share))
    out = [
        f"There is no network: the city is a square grid of {n} × {n} cells whose opposite edges "
        "are joined. A cell is empty or holds one car.",
        f"There are two kinds of car: those that only drive right and those that only drive up. "
        f"{p} is the number of cars per cell and {share} the share of them that drive right.",
    ]
    if rule.schedule == "alternate":
        out += [
            "A traffic light rules the grid: in even time steps only the cars driving right move, "
            "in odd time steps only those driving up.",
            "A car whose turn it is moves one cell forward if that cell is empty at the start of the "
            "step. If the cell is occupied the car stays, even if the car blocking it moves away in "
            "the same step.",
            "Nothing is random except where the cars start: on cells chosen at random.",
        ]
    else:
        out += [
            "There is no traffic light: every car tries to move one cell forward in every time step, "
            "and does so if that cell is empty at the start of the step.",
            "When a car driving right and a car driving up aim at the same empty cell, one of the "
            "two, chosen with equal chances, moves and the other stays.",
            "The cars start on cells chosen at random.",
        ]
    out.append("The run ends when no car can move any more: a jam that never clears. Otherwise it "
               "stops at the step limit you set.")
    return out


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if _is_car_following(rule):
        return [
            "The mean, the lowest and the highest speed over time. On the ring, a lowest and a "
            "highest speed that drift apart mean the disturbance grows into a stop-and-go wave; if "
            "they come together the traffic is stable.",
            "The smallest gap between two vehicles, and on the ring the flow (vehicles passing a "
            "point per second; multiply by 3600 for vehicles per hour).",
            "On the line, the acceleration of the first vehicle: how it speeds up on the free road "
            "and how hard it brakes for the obstacle.",
            "The hardest braking of the whole run, the smallest gap and the lowest speed, followed "
            "between the recorded times.",
            "The position, speed and gap of every vehicle at the end (stored with a single run under "
            "'events').",
            "Inside a jam the equation as written can give slightly negative speeds (a vehicle "
            "creeping backwards when its gap falls below the standing gap); the lowest speed of the "
            "run shows whether that happened.",
        ]
    if not isinstance(rule, VehicleCellRule):
        return None
    if len(rule.streams) == 1:
        return [
            "The mean speed of the cars and the flow: the number of cars that pass a point of the "
            "road per time step, which is the density times the mean speed.",
            "The share of cars that stand still. Standing cars cluster into jams that travel "
            "backwards along the road.",
            "The averages reported at the end leave out a warm-up at the start of the run. They are "
            "not available if the run is shorter than the warm-up.",
            "Vary the density: the flow rises with the density on a nearly empty road, peaks, and "
            "falls once jams form.",
            "The position and speed of every car at the end (stored with a single run under 'events').",
        ]
    return [
        "The mean speed: of all the moves the cars attempt, the share that succeeds. 1 means every "
        "car moves whenever it is its turn, 0 means none moves.",
        "The mean speed of each kind of car, and the share of cars that did not move at their last turn.",
        "Whether the run ended in a jam, and after how many time steps.",
        "The mean speed reported at the end is taken over the second half of the run, and is 0 "
        "for a run that ended in a jam.",
        "Run an ensemble near the critical density: the same density gives a free-flowing end for "
        "some starting positions and a jam for others, and reaching either can take very long.",
        "The position of every car at the end (stored with a single run under 'events').",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Statements about the chosen parameters from the closed forms of the sources."""
    rule = spec.rule
    out: list[str] = []
    if _is_car_following(rule):
        model = {k: float(p[k]) for k in ("desired_speed", "time_headway", "acceleration_exponent",
                                          "jam_distance", "jam_distance_1")}
        n, length = float(p["vehicles"]), float(p["vehicle_length"])
        if not (model["desired_speed"] > 0 and model["acceleration_exponent"] > 0 and n >= 1):
            return out
        if p["road"] == "ring":
            road = float(p["road_length"])
            gap = road / n - length
            if gap > 0:
                v = analytic.idm_equilibrium_speed(gap, **model)
                out.append(f"{n:g} vehicles on {road:g} m are {1000 * n / road:.3g} vehicles per km. "
                           f"With equal gaps of {gap:.3g} m they keep a speed of {v:.3g} m/s "
                           f"({3.6 * v:.3g} km/h), a flow of {3600 * n / road * v:.4g} vehicles per "
                           "hour (the source's Eq. 8). Whether that even flow survives a disturbance "
                           "is what the run shows.")
        else:
            v = float(p["obstacle_speed"])
            if 0 <= v < model["desired_speed"]:
                out.append(f"Behind an obstacle moving at {v:g} m/s the first vehicle settles at a gap "
                           f"of {analytic.idm_equilibrium_gap(v, **model):.3g} m (the source's Eq. 8).")
            else:
                out.append("The obstacle is at least as fast as the desired speed: the first vehicle "
                           "never catches up with it.")
        return out
    if not isinstance(rule, VehicleCellRule):
        return out
    from .engines.e1_traffic import vehicle_counts

    length = float(p[rule.length])
    if length != int(length) or length < 2:
        return out
    rows, cols, counts = vehicle_counts(rule, p)
    cells, total = rows * cols, sum(counts)
    if not 1 <= total <= cells:
        return out
    density = total / cells
    if len(rule.streams) == 1:
        assert rule.max_speed is not None and rule.slowdown is not None
        vmax = int(float(p[rule.max_speed]))
        if vmax < 1:
            return out
        flow = analytic.traffic_deterministic_flow(density, vmax)
        text = (f"{total} cars on {cells} cells. Without random slowdowns the road would settle at a "
                f"flow of min(ρ × v_max, 1 − ρ) = {flow:.4g} cars per time step")
        if float(p[rule.slowdown]) > 0:
            text += "; random slowdowns lower the flow below that."
        else:
            text += ", which is what this run does."
        out.append(text)
        return out
    out.append(f"{counts[0]} cars drive right and {counts[1]} drive up on {cells} cells "
               f"(density {density:.4g}).")
    if counts[0] == 0 or counts[1] == 0:
        out.append("With one kind of car only, every row (or column) is a separate ring road: its "
                   "cars all move freely if they fill less than half of it, and otherwise move with "
                   "mean speed (1 − ρ)/ρ, ρ being the share of its cells that are occupied (exact; "
                   "the source's one-dimensional case).")
    elif rule.schedule == "alternate":
        out.append("In the source's simulations with equal numbers of both kinds, grids of 32 × 32 "
                   "cells end freely moving below a density of about 0.35 and jammed above about 0.42, "
                   "with both outcomes in between; the larger the grid, the lower and sharper the "
                   "transition (its Fig. 3). A free-flowing state cannot have a density above 2/3.")
    return out
