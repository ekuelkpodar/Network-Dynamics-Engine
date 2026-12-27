"""PM-324, Hughes' continuum crowd.

Checked against R. L. Hughes, 'A continuum theory for the flow of
pedestrians', Transp. Res. B 36 (2002) 507-535: the flow-density relation
and its capacity A^2/(4B) (Eqs. 3.3-3.4), the direction and speed of small
disturbances (Eqs. 3.12-3.13), the steady flow round a pillar (Eq. 8.6),
the light flow towards a pillar of Section 5 (Fig. 4b) and the bend of
Eqs. (3.6)-(3.7).
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from unde import simulate
from unde.analytic_hughes import (
    hughes_capacity,
    hughes_conjugate_densities,
    hughes_curved_passage_constants,
    hughes_curved_passage_density,
    hughes_linear_wave_speed,
    hughes_pillar_density,
)
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-324")
A, B = 1.4, 0.25


def test_corridor_carries_at_most_the_capacity() -> None:
    """A supercritical crowd entering a corridor passes through at q = rho (A - B rho), and no
    corridor ever carries more than A^2/(4B) per metre of width (1.96 per m per s)."""
    cap, crit = hughes_capacity(A, B)
    assert abs(cap - 1.96) < 1e-12 and abs(crit - 2.8) < 1e-12
    for rin in (0.5, 1.0, 2.0, 2.8, 4.5):
        run = simulate(MODEL, None, {"inflow": rin, "length": 100, "width": 4, "cell": 0.5,
                                     "duration": 400, "steps": 20}, seed=1, variant="corridor")
        out = run.series["leaving per second"][-1] / 4
        assert out <= cap * (1 + 1e-4)
        if rin <= crit:
            assert abs(out - rin * (A - B * rin)) < 0.01 * cap
            assert abs(run.events["density"][:, 100].mean() - rin) < 0.01
            lo, hi = hughes_conjugate_densities(rin * (A - B * rin), A, B)
            assert abs(lo - rin) < 1e-9 and hi >= crit


def test_disturbances_travel_with_the_regime() -> None:
    """A small bump moves downstream at A - 2 B rho in a thin crowd and upstream in a dense one."""
    for rho0 in (0.6, 4.0):
        fields = {}
        for pulse in (0.0, 0.2):
            run = simulate(MODEL, None, {"inflow": rho0, "pulse": pulse, "length": 200,
                                         "width": 1, "cell": 0.25, "duration": 30, "steps": 1},
                           seed=1, variant="corridor")
            fields[pulse] = run.events["density"].mean(axis=0)
            x = run.events["x"][0]
        excess = fields[0.2] - fields[0.0]
        start = 70.0  # centre of the strip from 30% to 40% of 200 m
        moved = ((excess * x).sum() / excess.sum() - start) / 30
        predicted = float(hughes_linear_wave_speed(rho0 + 0.1, A, B))
        assert np.sign(moved) == np.sign(predicted)
        assert abs(moved - predicted) < 0.1


def test_density_round_a_pillar_matches_the_conformal_solution() -> None:
    """Medium-density flow (rho f constant times rho^(1/2)) round a pillar of radius 5 m in a
    passage 80 m wide settles to rho = rho_far |1 - (R/z)^2|^2 (Eq. 8.6): crowded at the flanks,
    thin in front and behind.  Band averages agree within 10%, except next to the pillar in
    front and behind, where Eq. (8.6) drops below rho_trans and the source itself switches
    to the separated flow of Section 9."""
    run = simulate(MODEL, None, {"radius": 5, "length": 120, "width": 80, "cell": 0.5,
                                 "inflow": 0.6, "rho_trans": 0.2, "duration": 300, "steps": 30},
                   seed=1, variant="around_pillar")
    d, k, x, y = (run.events[n] for n in ("density", "kind", "x", "y"))
    exact = hughes_pillar_density(x, y, 0.6, 5.0)
    r = np.hypot(x, y)
    sides = {"flanks": np.abs(y) > np.abs(x), "front and back": np.abs(y) < np.abs(x)}
    for lo, hi in ((5, 6), (6, 8), (8, 12)):
        for name, side in sides.items():
            if lo == 5 and name == "front and back":
                continue  # there rho falls below rho_trans (Section 9)
            band = (k == 0) & (r >= lo) & (r < hi) & side
            assert abs(d[band].mean() / exact[band].mean() - 1) < 0.1
    flank = (k == 0) & (r < 6) & (np.abs(y) > 2 * np.abs(x))
    front = (k == 0) & (r < 6) & (np.abs(x) > 2 * np.abs(y))
    assert d[flank].mean() > 4 * d[front].mean()
    pop = run.series["pedestrians on the floor"]
    assert abs(pop[-1] - pop[-5]) < 1e-3 * pop[-1]


def test_light_flow_crowds_the_approach_side_of_the_pillar() -> None:
    """Fig. 4b: a light flow towards a pillar on the 50 m bridge whose barrier is the goal
    clusters on the approach side, with a largest density of about 1 per m^2, and leaves the
    far side almost empty."""
    run = simulate(MODEL, None, {}, seed=1)
    d, k, x, y = (run.events[n] for n in ("density", "kind", "x", "y"))
    near = (k == 0) & (np.hypot(x, y) < 10)
    assert d[near & (x < 0)].mean() > 100 * d[near & (x > 0)].mean()
    assert 0.5 < d.max() < 1.2
    assert abs(run.series["leaving per second"][-1] / run.series["entering per second"][-1] - 1) < 1e-3


def test_curved_passage_profile() -> None:
    """Eqs. (3.6)-(3.7): the constants of a bend carry the stated flow and give two states
    that fill the bend (supercritical and subcritical) for intermediate flows, one for low
    flows (the supercritical crowd then leaves the outer wall, Eq. 3.8) and none above the
    bend's capacity; the crowd is always thinner on the outside."""
    r_in, r_out = 5.0, 8.0
    assert len(hughes_curved_passage_constants(1.0, r_in, r_out, A, B)) == 1
    for flow in (4.0, 5.0, 5.5):
        cs = hughes_curved_passage_constants(flow, r_in, r_out, A, B)
        assert len(cs) == 2
        for c in cs:
            carried = quad(lambda r, c=c: hughes_curved_passage_density(r, c, A, B) * c * r,
                           r_in, r_out)[0]
            assert abs(carried - flow) < 1e-9 * flow
            prof = hughes_curved_passage_density(np.array([r_in, r_out]), c, A, B)
            assert prof[0] > prof[1] >= 0
        thin, thick = (hughes_curved_passage_density(6.5, c, A, B) for c in sorted(cs)[::-1])
        assert thin < 2.8 < thick
    assert hughes_curved_passage_constants(10.0, r_in, r_out, A, B) == ()
