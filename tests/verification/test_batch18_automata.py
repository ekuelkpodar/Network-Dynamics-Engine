"""Verification of elementary cellular automata (PM-180).

Source: Wolfram, 'Statistical mechanics of cellular automata', Rev. Mod. Phys.
55, 601 (1983), Sec. II, the first half of Sec. III and the start of Sec. IV.

Checks of different kinds:

* what the source prints: the table of rule 90 (Fig. 1) and one step of rule
  90 on the configuration of Fig. 2, digit by digit;
* an independent evaluation of all 256 rules (a dictionary keyed by the three
  old values, written out site by site with Python integers);
* closed forms of the source: Pascal's triangle modulo two and Eq. (3.2) for
  rule 90, the coefficients of (x^2 + x + 1)^n modulo two for rule 150,
  Eq. (3.1) for the density after one step (exact, by enumerating every
  configuration of a small ring), Eq. (3.3) for rule 90 from a disordered
  start (statistical), the Hamming distance of rule 90;
* numbers published in the source: the limiting densities 1/4 (rule 18),
  3/4 (rule 182) and 0.35 +- 0.02 (rule 22), 1/16 for rule 36, the fractions
  1/2 and 1/4 of reachable configurations of rule 90;
* exact counts: the configurations reachable under rules 0, 4 and 204, and
  the probability of the null configuration in the setting of Fig. 21.

Not asserted, because they do not hold (REGISTRY_ISSUES 21.B.1): the limiting
density 1/4 the source states for rules 122 and 126 (runs give 0.50), the
formula rho0^2 (1 - rho0) it prints for rule 4 (the table gives
rho0 (1 - rho0)^2; the two agree only at rho0 = 1/2), and the value 0.13 of
Fig. 21 (the exact value is 124/1024 = 0.121).
"""

from __future__ import annotations

import itertools
from math import comb

import numpy as np
import pytest

import unde
from unde import analytic
from unde.engines import engine_for
from unde.engines.e1_automaton import MAX_HISTORY_CELLS, line_of, step, table_of
from unde.run.config import InitSpec, StopSpec
from unde.substrates.static import StaticGraph

MODEL = "PM-180"


def _run(graph: StaticGraph, rule: int, steps: int, *, nodes: list[int] | None = None,
         density: float = 0.5, seed: int = 0) -> unde.RunResult:
    return unde.simulate(MODEL, graph, params={"rule_number": rule, "density": density},
                         initial=nodes, seed=seed, max_steps=steps)


def _reference_step(cells: list[int], rule: int, periodic: bool) -> list[int]:
    """One time step written from the definition: the rule number as eight
    binary digits for the neighbourhoods 111, 110, ..., 000."""
    digits = format(rule, "08b")
    new = dict(zip(["111", "110", "101", "100", "011", "010", "001", "000"], digits, strict=True))
    n = len(cells)
    out = []
    for i in range(n):
        left = cells[i - 1] if i > 0 else (cells[-1] if periodic else 0)
        right = cells[i + 1] if i < n - 1 else (cells[0] if periodic else 0)
        out.append(int(new[f"{left}{cells[i]}{right}"]))
    return out


def _all_configurations(n: int) -> np.ndarray:
    return np.array(list(itertools.product((0, 1), repeat=n)), np.int8)


def _images(rule: int, n: int, steps: int = 1) -> np.ndarray:
    """Every configuration of a ring of ``n`` sites after ``steps`` steps, through the engine
    (compiled once, one run per starting configuration)."""
    spec = unde.models.get(MODEL)
    engine = engine_for(spec.engine, spec.rule)
    compiled = engine.compile(spec, unde.graphs.ring(n), spec.resolve_params({"rule_number": rule}))
    stop = StopSpec(max_steps=steps)
    out = []
    for c in _all_configurations(n):
        ones = [int(i) for i in np.flatnonzero(c)]
        if not ones:  # a start needs at least one listed site: the empty line is stepped directly
            x = c
            for _ in range(steps):
                x = step(x, table_of(rule), True)
            out.append(x)
            continue
        state = engine.initialise(compiled, InitSpec(mode="nodes", nodes=ones), 0)
        engine.advance(state, stop)  # a run that froze early stays as it is from then on
        out.append(engine.observe(state)["node"]["final_state"])
    return np.array(out, np.int8)


# ------------------------------------------------------------ printed in the source
def test_rule_90_table_is_fig_1() -> None:
    # Fig. 1: 111 110 101 100 011 010 001 000 -> 0 1 0 1 1 0 1 0
    printed = {"111": 0, "110": 1, "101": 0, "100": 1, "011": 1, "010": 0, "001": 1, "000": 0}
    assert int("01011010", 2) == 90
    table = table_of(90)
    for key, value in printed.items():
        left, centre, right = (int(ch) for ch in key)
        assert table[4 * left + 2 * centre + right] == value
        assert analytic.automaton_table(90)[int(key, 2)] == value
    spec = unde.models.get(MODEL)
    assert spec.param("rule_number").default == 90 and spec.param("density").default == 0.5


def test_one_step_of_rule_90_is_fig_2() -> None:
    top = [int(c) for c in "010110110101011100010"]
    below = [int(c) for c in "0011011000001011010"]  # the 19 sites between the two end sites
    chain = unde.graphs.path(len(top))
    r = _run(chain, 90, 1, nodes=[i for i, v in enumerate(top) if v])
    assert r.node["initial_state"].tolist() == top
    assert r.node["final_state"][1:-1].tolist() == below
    assert r.events["history"].shape == (2, len(top))
    assert r.events["history"][1, 1:-1].tolist() == below


def test_every_rule_against_an_independent_evaluation() -> None:
    rng = np.random.default_rng(5)
    for rule in range(256):
        for graph, periodic in ((unde.graphs.ring(23), True), (unde.graphs.path(23), False)):
            start = rng.integers(0, 2, 23).tolist()
            if not any(start):
                start[3] = 1
            want = [start]
            for _ in range(6):
                want.append(_reference_step(want[-1], rule, periodic))
            r = _run(graph, rule, 6, nodes=[i for i, v in enumerate(start) if v])
            done = int(r.scalars["time_steps"])
            assert r.events["history"].tolist() == want[:done + 1]
            if r.stop_reason == "absorbed":
                assert want[done] == want[done - 1]
            else:
                assert done == 6 and r.stop_reason == "step-limit"


# ------------------------------------------------------------ closed forms
def test_rule_90_from_a_single_site_is_pascals_triangle_modulo_two() -> None:
    steps, n = 64, 201  # the pattern is 129 sites wide at the end: the ends are never reached
    for graph in (unde.graphs.path(n), unde.graphs.ring(n)):
        hist = _run(graph, 90, steps, nodes=[100]).events["history"]
        assert hist.shape == (steps + 1, n)
        for t in range(steps + 1):
            row = np.zeros(n, np.int8)
            for k in range(t + 1):
                row[100 - t + 2 * k] = comb(t, k) % 2  # Fig. 4
            assert np.array_equal(hist[t], row)
            assert int(hist[t].sum()) == analytic.automaton_rule90_ones(t) == 2 ** bin(t).count("1")  # Eq. (3.2)
    assert [analytic.automaton_rule90_ones(t) for t in (0, 1, 2, 3, 4, 7, 8)] == [1, 2, 2, 4, 2, 8, 2]


def test_rule_150_from_a_single_site_is_the_trinomial_modulo_two() -> None:
    steps, n = 40, 121
    hist = _run(unde.graphs.path(n), 150, steps, nodes=[60]).events["history"]
    poly = [1]
    for t in range(steps + 1):
        row = np.zeros(n, np.int8)
        row[60 - t:60 + t + 1] = [c % 2 for c in poly]
        assert np.array_equal(hist[t], row)
        nxt = [0] * (len(poly) + 2)  # multiply by x^2 + x + 1 with whole numbers
        for i, c in enumerate(poly):
            for j in range(3):
                nxt[i + j] += c
        poly = nxt


def test_density_after_one_step_is_eq_3_1_for_every_rule() -> None:
    n = 8
    start = _all_configurations(n)  # the equiprobable ensemble: every neighbourhood equally often
    for rule in range(256):
        table = table_of(rule)
        ones = sum(int(step(c, table, True).sum()) for c in start)
        digits = bin(rule).count("1")
        assert ones * 8 == digits * n * 2**n  # Eq. (3.1): density = #1(R) / 8, exactly
        assert analytic.automaton_density_after_one_step(rule) == pytest.approx(digits / 8)
    assert analytic.automaton_density_after_one_step(182) == pytest.approx(5 / 8)  # the example of p. 612
    # other densities: weight every start by p^ones (1 - p)^zeros
    p = 0.2
    weight = p ** start.sum(1) * (1 - p) ** (n - start.sum(1))
    for rule in (4, 18, 22, 90, 110, 182, 225):
        after = np.array([step(c, table_of(rule), True).mean() for c in start])
        assert float(weight @ after) == pytest.approx(analytic.automaton_density_after_one_step(rule, p))
    # and through a run on a long ring (sampling error of a mean of 200000 sites, 5 standard errors)
    r = _run(unde.graphs.ring(200_000), 182, 1, density=0.5, seed=2)
    assert r.series["density"][1] == pytest.approx(5 / 8, abs=5 * np.sqrt(0.25 / 200_000) * np.sqrt(3))


def test_rule_90_density_follows_eq_3_3() -> None:
    p0, steps, n, runs = 0.2, 50, 20_000, 24
    ring = unde.graphs.ring(n)  # 2 * 50 < n: no site is reached from two sides
    series = np.array([_run(ring, 90, steps, density=p0, seed=s).series["density"] for s in range(runs)])
    mean = series.mean(0)
    error = series.std(0, ddof=1) / np.sqrt(runs)
    want = np.array([analytic.automaton_rule90_density(t, p0) for t in range(steps + 1)])
    assert want[1] == pytest.approx(2 * p0 * (1 - p0)) and want[32] == pytest.approx(0.32)
    assert want[3] == pytest.approx(0.5 * (1 - 0.6**4))
    # 51 comparisons, each within 5 standard errors estimated from the 24 runs
    assert np.all(np.abs(mean - want) < 5 * error + 1e-12), np.abs(mean - want) / error
    # the irregular curve of Fig. 12: back to 0.32 at every power of two, near 1/2 in between
    assert mean[[1, 2, 4, 8, 16, 32]].max() < 0.33 < 0.48 < mean[[7, 15, 31, 47]].min()


@pytest.mark.slow
def test_limiting_densities_of_rules_18_182_and_22() -> None:
    ring = unde.graphs.ring(200_000)
    for p0 in (0.2, 0.5):
        r18 = _run(ring, 18, 4000, density=p0, seed=1).series["density"]
        r182 = _run(ring, 182, 4000, density=p0, seed=1).series["density"]
        r22 = _run(ring, 22, 2000, density=p0, seed=1).series["density"]
        # Rule 18 and rule 182 approach 1/4 and 3/4 as the kinks between domains annihilate, which
        # the source describes as a density of kinks falling as (4 pi t)^(-1/2): the distance from
        # the limit at t = 200, 1000 and 4000 should fall roughly as t^(-1/2).  Measured for rule
        # 18: 0.0058, 0.0027, 0.0013.  The tolerance 0.004 at t = 4000 is that remaining distance
        # plus the sampling error of a mean over 200000 sites (0.001).
        for series, limit, sign in ((r18, 0.25, 1.0), (r182, 0.75, -1.0)):
            late = float(series[3000:].mean())
            assert abs(late - limit) < 0.004
            early = sign * (float(series[150:250].mean()) - limit)
            mid = sign * (float(series[900:1100].mean()) - limit)
            assert early > mid > sign * (late - limit) > 0.0
            assert 1.5 < early / mid < 3.5  # (1000 / 200)^(1/2) = 2.2
        # rule 22: 'Simulations yield a numerical estimate 0.35 +- 0.02 ... with any nonzero rho0'
        assert abs(float(r22[1000:].mean()) - 0.35) < 0.02


# ------------------------------------------------------------ Sec. IV, exact
def test_reachable_configurations_of_section_iv() -> None:
    def distinct(rule: int, n: int) -> set[tuple[int, ...]]:
        return {tuple(int(v) for v in row) for row in _images(rule, n)}

    # rule 90 on a ring: half of the configurations for odd N (those with an even number of
    # ones), a quarter for even N
    for n in (7, 9):
        reached = distinct(90, n)
        assert len(reached) * 2 == 2**n
        assert reached == {tuple(int(v) for v in c) for c in _all_configurations(n) if c.sum() % 2 == 0}
    for n in (6, 8, 10):
        assert len(distinct(90, n)) * 4 == 2**n
    # rule 0: only the null configuration; rule 204: every configuration
    assert distinct(0, 7) == {(0,) * 7}
    assert len(distinct(204, 7)) == 2**7
    # rule 4 (only 010 gives 1): exactly the configurations with no two neighbouring ones
    n = 9
    isolated = {tuple(int(v) for v in c) for c in _all_configurations(n)
                if not np.any(c & np.roll(c, 1))}
    assert distinct(4, n) == isolated


def test_null_configuration_of_fig_21() -> None:
    # Fig. 21: ring of N = 10, rule 126, ten time steps from every configuration with equal weight
    n = 10
    after = _images(126, n, steps=10)
    null = int(np.count_nonzero(after.sum(1) == 0))
    # counted independently: rule 126 gives 0 only for 000 and 111, so a ring becomes all 1 exactly
    # when it holds no three equal values in a row, and all 0 from all 0 or all 1.  The null
    # configuration at any later time is therefore reached from those rings and from the two
    # uniform ones.
    no_run_of_three = 0
    for c in itertools.product("01", repeat=n):
        ring = "".join(c)
        doubled = ring + ring[:2]
        if "000" not in doubled and "111" not in doubled:
            no_run_of_three += 1
    assert null == no_run_of_three + 2 == 124
    assert null / 2**n == pytest.approx(0.1211, abs=1e-4)  # the source reads '≃ 0.13' off its figure
    # the null configuration is the most probable one, as the caption says
    _, counts = np.unique(after, axis=0, return_counts=True)
    assert counts.max() == null


def test_hamming_distance_of_rule_90() -> None:
    # p. 621: two configurations that differ at one site are 2^(#1(t)) sites apart after t steps
    n, steps = 301, 100
    ring = unde.graphs.ring(n)
    rng = np.random.default_rng(11)
    start = rng.integers(0, 2, n)
    other = start.copy()
    other[150] ^= 1
    a = _run(ring, 90, steps, nodes=[int(i) for i in np.flatnonzero(start)]).events["history"]
    b = _run(ring, 90, steps, nodes=[int(i) for i in np.flatnonzero(other)]).events["history"]
    distance = (a != b).sum(1)
    assert distance.tolist() == [2 ** bin(t).count("1") for t in range(steps + 1)]
    # Rule 126 is not additive: 'H_tau ~ tau' (p. 622, Fig. 20b), and a change of one site 'may
    # sometimes be eradicated'.  A loose check of the linear growth over 40 random starts: among
    # the pairs still apart at t = 200 the mean distance is of the order of 200 (about 168, derived from the mean over all 40),
    # and the mean over all pairs doubles from t = 100 to t = 200 (measured ratio 2.1).
    table, size, steps = table_of(126), 2001, 200
    apart = np.zeros((40, steps + 1))
    for k in range(40):
        x = np.random.default_rng(k).integers(0, 2, size).astype(np.int8)
        y = x.copy()
        y[1000] ^= 1
        for t in range(steps + 1):
            apart[k, t] = np.count_nonzero(x != y)
            x, y = step(x, table, True), step(y, table, True)
    alive = apart[:, -1] > 0
    assert alive.sum() >= 20
    assert 0.5 * steps < apart[alive, -10:].mean() < 1.5 * steps
    assert 1.5 < apart[:, 190:].mean() / apart[:, 90:101].mean() < 2.7


def test_simple_rules_and_the_formula_for_rule_4() -> None:
    n = 12
    start = _all_configurations(n)
    for p0 in (0.2, 0.5, 0.7):
        weight = p0 ** start.sum(1) * (1 - p0) ** (n - start.sum(1))
        # rule 4 freezes after one step; exact expected density on a ring of 12
        final = np.array([step(step(c, table_of(4), True), table_of(4), True).mean() for c in start])
        once = np.array([step(c, table_of(4), True).mean() for c in start])
        assert np.array_equal(final, once)
        density = float(weight @ final)
        assert density == pytest.approx(p0 * (1 - p0) ** 2)  # the density of 010, from the table
        printed = p0**2 * (1 - p0)  # what p. 613 prints ('101 sequences'): agrees only at 1/2
        assert (density == pytest.approx(printed)) == (p0 == 0.5)
        # rule 254 (p. 613): a site is still 0 after t steps with probability (1 - p0)^(2t + 1)
        x = start
        for t in range(1, 5):
            x = np.array([step(c, table_of(254), True) for c in x])
            assert float(weight @ (1 - x.mean(1))) == pytest.approx((1 - p0) ** (2 * t + 1))
    ring = unde.graphs.ring(100_000)
    # rule 204 is the identity: nothing changes, the run ends after one step
    r = _run(ring, 204, 50, density=0.3, seed=4)
    assert r.stop_reason == "absorbed" and r.scalars["time_steps"] == 1 and r.scalars["fixed"] == 1
    assert np.array_equal(r.node["final_state"], r.node["initial_state"])
    # rules 250 and 254 fill the ring; rule 0 empties it in one step
    assert _run(ring, 250, 5000, density=0.3, seed=4).scalars["final_density"] == 1.0
    assert _run(ring, 254, 5000, density=0.3, seed=4).scalars["final_density"] == 1.0
    assert _run(ring, 0, 50, density=0.3, seed=4).scalars["final_ones"] == 0
    # rule 36 at density 1/2: 'approximately 1/16' (p. 613); 5 standard errors of 100000 sites
    r = _run(ring, 36, 5000, density=0.5, seed=4)
    assert r.stop_reason == "absorbed"
    assert r.scalars["final_density"] == pytest.approx(1 / 16, abs=0.006)
    # rule 50: 1/2 (p. 613)
    late = _run(ring, 50, 400, density=0.5, seed=4).series["density"][200:]
    assert float(late.mean()) == pytest.approx(0.5, abs=0.005)


def test_legal_and_additive_rules() -> None:
    legal = [r for r in range(256) if analytic.automaton_is_legal(r)]
    # the 32 rules of Fig. 3
    assert legal == [0, 4, 18, 22, 32, 36, 50, 54, 72, 76, 90, 94, 104, 108, 122, 126, 128, 132, 146,
                     150, 160, 164, 178, 182, 200, 204, 218, 222, 232, 236, 250, 254]
    assert [r for r in legal if analytic.automaton_is_additive(r)] == [0, 90, 150, 204]
    # additivity checked on the evolution itself, for every rule: Eq. (2.2)
    rng = np.random.default_rng(3)
    a, b = rng.integers(0, 2, 40).astype(np.int8), rng.integers(0, 2, 40).astype(np.int8)
    for rule in range(256):
        t = table_of(rule)
        x, y, z = a, b, a ^ b
        same = True
        for _ in range(5):
            x, y, z = step(x, t, True), step(y, t, True), step(z, t, True)
            same = same and np.array_equal(x ^ y, z)
        assert same == analytic.automaton_is_additive(rule), rule
    # 'peripheral' rules of p. 604 do not depend on the site's own value
    for rule in (0, 90, 160, 250):
        t = table_of(rule)
        assert all(t[k] == t[k ^ 2] for k in range(8))


def test_boundaries_start_and_refusals() -> None:
    # the two boundaries differ only once the pattern reaches the ends (Fig. 9)
    ring, chain = unde.graphs.ring(21), unde.graphs.path(21)
    a = _run(ring, 90, 30, nodes=[10]).events["history"]
    b = _run(chain, 90, 30, nodes=[10]).events["history"]
    assert np.array_equal(a[:11], b[:11]) and not np.array_equal(a[11], b[11])
    assert line_of(ring) is True and line_of(chain) is False
    assert line_of(unde.graphs.lattice([30], periodic=True)) is True
    assert line_of(unde.graphs.lattice([30], periodic=False)) is False
    for bad in (unde.graphs.lattice([5, 5]), unde.graphs.complete(4), unde.graphs.erdos_renyi(30, 2, seed=1),
                StaticGraph.from_edges(6, [0, 2, 4, 1, 3, 5], [2, 4, 0, 3, 5, 1]),  # two triangles
                StaticGraph.from_edges(5, [0, 2, 1, 3], [2, 1, 3, 4])):  # a chain numbered out of order
        with pytest.raises(ValueError, match="line of sites"):
            unde.simulate(MODEL, bad)
    with pytest.raises(ValueError, match="whole number from 0 to 255"):
        unde.simulate(MODEL, ring, params={"rule_number": 90.5})
    with pytest.raises(ValueError):
        unde.simulate(MODEL, ring, params={"rule_number": 256})
    with pytest.raises(ValueError):
        unde.simulate(MODEL, ring, params={"density": 1.5})
    # a random start: independent sites with the given probability, reproducible
    big = unde.graphs.ring(100_000)
    r = _run(big, 90, 3, density=0.25, seed=8)
    again = _run(big, 90, 3, density=0.25, seed=8)
    assert np.array_equal(r.node["final_state"], again.node["final_state"]) and r.scalars == again.scalars
    assert r.scalars["initial_ones"] / 100_000 == pytest.approx(0.25, abs=5 * np.sqrt(0.1875 / 100_000))
    assert not np.array_equal(r.node["initial_state"], _run(big, 90, 3, density=0.25, seed=9).node["initial_state"])
    assert r.scalars["mean_density"] == pytest.approx(float(r.series["density"].mean()))
    # the history is kept only while it is small; the run itself goes on
    steps = MAX_HISTORY_CELLS // 100_000 + 5
    long = _run(big, 90, steps, density=0.5, seed=1)
    assert long.scalars["time_steps"] == steps and long.events["history"].shape == (MAX_HISTORY_CELLS // 100_000, 100_000)
    # an ensemble gives the same scalars as the single runs
    many = unde.ensemble(MODEL, ring, params={"rule_number": 22}, n=5, seed=6, max_steps=40)
    singles = [unde.simulate(MODEL, ring, params={"rule_number": 22}, seed=6, realisation=k, max_steps=40)
               for k in range(5)]
    assert many.scalars["final_ones"].tolist() == [s.scalars["final_ones"] for s in singles]
