"""Engine E4, the recurrent-mobility metapopulation (D. Balcan and A.
Vespignani, 'Phase transitions in contagion processes mediated by
recurrent mobility patterns', Nature Physics 7 (2011) 581-586).

Executes :class:`~unde.spec.RecurrentMobilityRule`, on a static
network of subpopulations or on one the engine draws for itself.

Every person belongs to one subpopulation and is at any moment either
at home or standing in one of its neighbours.  They leave for a
particular neighbour at the rate sigma_kk' of Eq. 10 and come home at
1 / tau, so nobody wanders: this is commuting, not diffusion, and it
is what the source means by recurrent mobility.  Wherever people are
standing they mix, and an SIR epidemic runs on the people present.

The run is stochastic, which is the point.  The local epidemic needs
R_0 > 1, but whether the contagion reaches other subpopulations is a
second question, because a handful of seeds carried into a fresh
subpopulation may simply fail.  The source answers it with a
branching process whose reproductive number is R* (Eq. 4), and the
engine reports that number beside the subpopulations actually
invaded.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_metapopulation import (
    metapopulation_attack_rate,
    metapopulation_commuting_rate,
    metapopulation_critical_ratio,
    metapopulation_invasion_number,
    metapopulation_matrix,
    metapopulation_moments,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, RecurrentMobilityRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("people", "commuting", "return", "reproduction", "recovery", "seeds", "invaded",
         "nodes", "degree", "exponent", "step", "block")


def _configuration_model(rng: Any, count: int, degrees: NDArray[np.int64]
                         ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Wire up a network with the given degrees, dropping self-links and repeats."""
    stubs = np.repeat(np.arange(count, dtype=np.int64), degrees)
    rng.shuffle(stubs)
    if stubs.size % 2:
        stubs = stubs[:-1]
    left, right = stubs[::2], stubs[1::2]
    keep = left != right
    left, right = left[keep], right[keep]
    pairs = {(int(min(a, b)), int(max(a, b))) for a, b in zip(left, right, strict=True)}
    if not pairs:
        raise ValueError("the drawn network has no links at all")
    ordered = sorted(pairs)
    return (np.array([a for a, _ in ordered], dtype=np.int64),
            np.array([b for _, b in ordered], dtype=np.int64))


class RecurrentMobilityEngine(SteppedEngine):
    """Engine E4 for the recurrent-mobility metapopulation (see the module docstring)."""

    code = "E4"
    default_max_steps = 400
    substrate_kinds = ("none", "static")
    time_label = "Day"

    def _values(self, params: dict[str, Any], rule: RecurrentMobilityRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, RecurrentMobilityRule)
        v = self._values(params, rule)
        for key in ("people", "recovery", "step", "block"):
            if v[key] <= 0:
                raise ValueError(f"{spec.id}: {key} must be positive")
        if v["reproduction"] <= 0:
            raise ValueError(f"{spec.id}: the reproductive number must be positive")
        if v["return"] <= 0:
            raise ValueError(f"{spec.id}: people must come home at some rate")
        if v["commuting"] < 0:
            raise ValueError(f"{spec.id}: the commuting rate cannot be negative")
        if v["seeds"] < 1:
            raise ValueError(f"{spec.id}: the contagion has to start somewhere")
        if not 0 < v["invaded"] <= 1:
            raise ValueError(f"{spec.id}: the share of a subpopulation that counts as an "
                             "invasion lies in (0, 1]")
        if v["nodes"] < 3 or v["degree"] < 1:
            raise ValueError(f"{spec.id}: a drawn network needs at least three nodes and a "
                             "mean degree of one")
        if rule.heavy_tailed and v["exponent"] <= 2.0:
            raise ValueError(f"{spec.id}: the source draws its power law with an exponent "
                             "above two, so that the mean degree is finite")

    def _draw_network(self, v: dict[str, float], rule: RecurrentMobilityRule,
                      rng: Any) -> tuple[int, NDArray[np.int64], NDArray[np.int64]]:
        count = int(v["nodes"])
        if rule.heavy_tailed:
            # the uncorrelated configuration model: a power law cut at the square root of the
            # size, which is what keeps the network free of built-in correlations
            top = int(np.sqrt(count))
            support = np.arange(2, max(top, 3) + 1, dtype=np.int64)
            weights = support.astype(np.float64) ** -v["exponent"]
            degrees = rng.choice(support, size=count, p=weights / weights.sum())
        else:
            degrees = rng.poisson(v["degree"], count) + 1
        left, right = _configuration_model(rng, count, degrees.astype(np.int64))
        return count, left, right

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, RecurrentMobilityRule)
        v = self._values(params, rule)
        if graph.kind == "static":
            count = int(graph.n_nodes)
            rows = np.repeat(np.arange(count, dtype=np.int64), np.diff(graph.indptr))
            cols = graph.indices.astype(np.int64)
            keep = rows < cols
            left, right = rows[keep], cols[keep]
        elif graph.kind == "none":
            count, left, right = self._draw_network(v, rule, generator(0))
        else:
            raise ValueError(f"{spec.id}: this model runs on a static network of "
                             f"subpopulations, not on a {graph.kind} one")
        if left.size == 0:
            raise ValueError(f"{spec.id}: the subpopulation network has no links")
        degree = np.bincount(np.concatenate([left, right]), minlength=count).astype(np.float64)
        if float(degree.min()) <= 0:
            raise ValueError(f"{spec.id}: every subpopulation needs at least one neighbour")
        moments = metapopulation_moments(degree)
        mean, second = moments[0], moments[1]
        residents = np.rint(v["people"] * degree / mean).astype(np.int64)
        # both directions of every link, Eq. 10 for the rate along each
        origin = np.concatenate([left, right])
        destination = np.concatenate([right, left])
        rates = np.array([metapopulation_commuting_rate(v["commuting"], float(degree[o]),
                                                        float(degree[d]), mean, second)
                          for o, d in zip(origin, destination, strict=True)])
        if rule.no_commuting:
            rates = np.zeros_like(rates)
        ratio = 0.0 if rule.no_commuting else v["commuting"] * v["return"]
        out_rate = np.bincount(origin, weights=rates, minlength=count)
        share_away = float((residents * out_rate * v["return"] / (1.0 + out_rate * v["return"])
                            ).sum() / residents.sum())
        return {**v, "no_commuting": rule.no_commuting, "n": count, "share_away": share_away, "origin": origin,
                "destination": destination, "rates": rates, "degree": degree,
                "residents": residents, "moments": moments, "ratio": ratio,
                "transmission": v["reproduction"] * v["recovery"],
                "invasion_number": metapopulation_invasion_number(v["people"],
                                                                  v["reproduction"], ratio,
                                                                  *moments),
                "critical_ratio": metapopulation_critical_ratio(v["people"], v["reproduction"],
                                                                *moments),
                "attack_rate": metapopulation_attack_rate(v["reproduction"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("infected people", "recovered people", "subpopulations invaded",
                "subpopulations with a case", "people away from home")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        home = np.stack([c["residents"].copy(),
                         np.zeros(c["n"], dtype=np.int64),
                         np.zeros(c["n"], dtype=np.int64)])
        start = int(np.argmax(c["residents"]))
        seeds = min(int(c["seeds"]), int(home[0, start]))
        home[0, start] -= seeds
        home[1, start] += seeds
        away = np.zeros((3, c["origin"].size), dtype=np.int64)
        state.data.update(home=home, away=away, rng=rng, t=0.0, start=start,
                          ever=np.zeros(c["n"], dtype=np.int64))
        state.data["ever"][start] = seeds

    def _present(self, c: dict[str, Any], d: dict[str, Any]) -> NDArray[np.int64]:
        """How many susceptible, infectious and recovered people stand in each subpopulation."""
        present = d["home"].copy()
        for row in range(3):
            present[row] += np.bincount(c["destination"], weights=d["away"][row],
                                        minlength=c["n"]).astype(np.int64)
        return np.asarray(present, dtype=np.int64)

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        rng, dt = d["rng"], c["step"]
        steps = max(1, round(c["block"] / dt))
        for _ in range(steps):
            present = self._present(c, d)
            total = present.sum(axis=0)
            force = np.where(total > 0, c["transmission"] * present[1] / np.maximum(total, 1),
                             0.0)
            catch = 1.0 - np.exp(-force * dt)
            recover = 1.0 - np.exp(-c["recovery"] * dt)
            # infections, taken separately on the people at home and the people visiting
            caught_home = rng.binomial(d["home"][0], catch)
            caught_away = rng.binomial(d["away"][0], catch[c["destination"]])
            d["home"][0] -= caught_home
            d["home"][1] += caught_home
            d["away"][0] -= caught_away
            d["away"][1] += caught_away
            d["ever"] += caught_home + np.bincount(c["origin"], weights=caught_away,
                                                   minlength=c["n"]).astype(np.int64)
            for place in (d["home"], d["away"]):
                healed = rng.binomial(place[1], recover)
                place[1] -= healed
                place[2] += healed
            if not c["no_commuting"]:
                leaving = rng.binomial(d["home"][:, c["origin"]], c["rates"] * dt)
                wanted = np.zeros((3, c["n"]), dtype=np.int64)
                for row in range(3):
                    wanted[row] = np.bincount(c["origin"], weights=leaving[row],
                                              minlength=c["n"]).astype(np.int64)
                # two links can ask for the same person when sigma dt is not small; give way
                over = wanted > d["home"]
                if bool(over.any()):
                    for row in range(3):
                        share = np.where(wanted[row] > 0, d["home"][row] / np.maximum(
                            wanted[row], 1), 1.0)
                        leaving[row] = np.minimum(leaving[row],
                                                  np.floor(leaving[row]
                                                           * share[c["origin"]])).astype(np.int64)
                # the people who come home this step are drawn from those who were already
                # away, so that nobody leaves and returns inside one step
                # the chance of coming home in a step is dt / tau rather than its exponential:
                # paired with the same reading of the departure rate it puts the stationary
                # number of people away exactly at Eq. 2 rather than half a step above it
                coming = rng.binomial(d["away"], min(dt / c["return"], 1.0))
                d["away"] += leaving - coming
                for row in range(3):
                    d["home"][row] += np.bincount(
                        c["origin"], weights=coming[row] - leaving[row],
                        minlength=c["n"]).astype(np.int64)
            d["t"] += dt
        state.time = d["t"]
        if int(d["home"][1].sum() + d["away"][1].sum()) == 0:
            return "the contagion has died out"
        return None

    def _invaded(self, c: dict[str, Any], d: dict[str, Any]) -> int:
        return int((d["ever"] >= c["invaded"] * c["residents"]).sum())

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        return [float(d["home"][1].sum() + d["away"][1].sum()),
                float(d["home"][2].sum() + d["away"][2].sum()),
                float(self._invaded(c, d)),
                float((d["ever"] > 0).sum()),
                float(d["away"].sum())]

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        people = float(c["residents"].sum())
        return {
            "invasion_number": float(c["invasion_number"]),
            "spreads_globally": bool(c["invasion_number"] > 1.0),
            "critical_ratio": float(c["critical_ratio"]),
            "commuting_ratio": float(c["ratio"]),
            "subpopulations": int(c["n"]),
            "subpopulations_invaded": self._invaded(c, d),
            "share_invaded": self._invaded(c, d) / c["n"],
            "subpopulations_with_a_case": int((d["ever"] > 0).sum()),
            "people_infected": float(d["ever"].sum()),
            "share_of_people_infected": float(d["ever"].sum()) / people,
            "predicted_attack_rate": float(c["attack_rate"]),
            "predicted_share_away": float(c["share_away"]),
            "mean_degree": float(c["moments"][0]),
            "second_moment": float(c["moments"][1]),
            "largest_eigenvalue_of_g": float(np.linalg.eigvals(
                metapopulation_matrix(c["people"], c["reproduction"], c["ratio"],
                                      *c["moments"])).real.max()),
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        return {"degree": np.asarray(c["degree"], dtype=np.float64),
                "residents": np.asarray(c["residents"], dtype=np.float64),
                "ever_infected": np.asarray(d["ever"], dtype=np.float64),
                "infectious": np.asarray(d["home"][1], dtype=np.float64)}
