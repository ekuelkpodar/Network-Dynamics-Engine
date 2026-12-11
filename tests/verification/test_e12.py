"""Verification of engine E12: the neighbour search, Vicsek and Hegselmann-Krause."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from scipy.spatial import cKDTree

from unde import analytic, models, simulate
from unde.engines import ENGINES
from unde.engines import neighbours as nb
from unde.engines.rng import derive_seeds
from unde.engines.stepped import SteppedState, generator
from unde.run.config import InitSpec, StopSpec
from unde.substrates import NoGraph

ENGINE = ENGINES["E12"]


def _start(model: str, params: dict[str, Any], init: InitSpec, seed: int = 0) -> SteppedState:
    """A run of the engine at its initial condition, to be advanced step by step."""
    spec = models.get(model)
    compiled = ENGINE.compile(spec, NoGraph(), spec.resolve_params(params))
    state = ENGINE.initialise(compiled, init, seed)
    assert isinstance(state, SteppedState)
    return state


def _advance(state: SteppedState, steps: int = 1) -> str:
    return str(ENGINE.advance(state, StopSpec(max_steps=state.step + steps)))


# =========================================================== neighbour search
def _lists(csr: tuple[np.ndarray, np.ndarray]) -> list[list[int]]:
    indptr, indices = csr
    return [indices[indptr[i]:indptr[i + 1]].tolist() for i in range(indptr.size - 1)]


@pytest.mark.parametrize(("n", "box", "radius"), [
    (300, 7.0, 1.0), (300, 25.0, 1.0), (40, 3.1, 1.0), (1000, 10.0, 1.0), (500, 4.0, 0.37),
    (200, 3.0, 1.0), (60, 2.5, 1.0), (50, 1.2, 1.0), (2000, 31.6, 1.0), (1, 5.0, 1.0),
    (500, 1e5, 1.0), (500, 300.0, 40.0),
])
def test_cell_list_neighbours_equal_brute_force(n: int, box: float, radius: float) -> None:
    """The cell-list search returns exactly the neighbour lists of the all-pairs
    search (same members, same order), and both agree with an independent
    reference, SciPy's periodic k-d tree.  Boxes of 1.2 and 2.5 radii exercise the
    fallback for fewer than three cells per side, where a pair can be within
    reach through more than one periodic image and must still be counted once;
    the box of 1e5 radii exercises the cap on the number of cells."""
    rng = np.random.default_rng(n)
    for _ in range(5):
        pos = rng.random((n, 2)) * box
        brute = nb.neighbours_brute(pos, box, radius)
        cells = nb.neighbours_cells(pos, box, radius)
        assert np.array_equal(brute[0], cells[0]) and np.array_equal(brute[1], cells[1])
        tree = cKDTree(pos, boxsize=box)
        assert _lists(brute) == [sorted(q) for q in tree.query_ball_point(pos, radius)]
        assert all(i in row for i, row in enumerate(_lists(brute)))  # an agent is its own neighbour


def test_cell_list_neighbours_on_cell_edges_and_at_exact_distance() -> None:
    """Agents exactly on cell boundaries, on the box edge and exactly one radius
    apart (a square lattice of spacing 1 in a box of side 8 with radius 1, all
    numbers exact in binary): every agent has itself and its four lattice
    neighbours, through the periodic boundary where needed, in both routines."""
    g = np.arange(8, dtype=np.float64)
    pos = np.array([(x, y) for x in g for y in g])
    brute = nb.neighbours_brute(pos, 8.0, 1.0)
    cells = nb.neighbours_cells(pos, 8.0, 1.0)
    assert np.array_equal(brute[0], cells[0]) and np.array_equal(brute[1], cells[1])
    for i, row in enumerate(_lists(cells)):
        x, y = divmod(i, 8)
        want = {i, ((x + 1) % 8) * 8 + y, ((x - 1) % 8) * 8 + y, x * 8 + (y + 1) % 8, x * 8 + (y - 1) % 8}
        assert set(row) == want and row == sorted(row)
    wrapped = np.array([[-1e-18, 8.0], [17.5, -0.25]])
    nb.wrap(wrapped, 8.0)
    assert np.array_equal(wrapped, [[0.0, 0.0], [1.5, 7.75]])


# ===================================================================== Vicsek
def _vicsek_reference(n: int, box: float, eta: float, v: float, radius: float, seed: int,
                      steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The model written a second time from the source's Eqs. (1)-(3), with dense
    N x N arrays and no neighbour search.  It draws its random numbers in the
    documented order: positions, headings, then one noise value per particle and step."""
    rng = generator(seed)
    pos = rng.random((n, 2)) * box
    theta = (rng.random(n) - 0.5) * 2 * np.pi
    va = [float(np.abs(np.exp(1j * theta).sum()) / n)]
    for _ in range(steps):
        d = pos[None, :, :] - pos[:, None, :]
        d -= box * np.rint(d / box)
        near = ((d**2).sum(axis=2) <= radius**2).astype(np.float64)
        mean = np.arctan2(near @ np.sin(theta), near @ np.cos(theta))
        pos = np.mod(pos + v * np.column_stack([np.cos(theta), np.sin(theta)]), box)
        theta = mean + eta * (rng.random(n) - 0.5)
        va.append(float(np.abs(np.exp(1j * theta).sum()) / n))
    return np.asarray(va), pos, theta


@pytest.mark.parametrize(("n", "box", "eta"), [(300, 7.0, 2.0), (300, 25.0, 0.1), (300, 5.0, 0.1)])
def test_vicsek_trajectory_identical_with_brute_force_search(
        n: int, box: float, eta: float, monkeypatch: pytest.MonkeyPatch) -> None:
    """With the O(N^2) all-pairs search in place of the cell lists the run is
    identical bit for bit: order parameter at every step, final positions and
    headings.  Settings: the three of the source's Fig. 1 (N = 300; L = 7, eta = 2;
    L = 25, eta = 0.1; L = 5, eta = 0.1), 400 steps."""
    fast = simulate("PM-064", eta=eta, L=box, initial=n, seed=4, max_steps=400)
    monkeypatch.setattr(nb, "neighbours_cells", nb.neighbours_brute)
    slow = simulate("PM-064", eta=eta, L=box, initial=n, seed=4, max_steps=400)
    assert np.array_equal(fast.series["order parameter"], slow.series["order parameter"])
    for name in ("x", "y", "heading"):
        assert np.array_equal(fast.node[name], slow.node[name])


@pytest.mark.parametrize(("n", "box", "eta"), [(100, 5.0, 2.0), (40, 3.1, 0.5), (150, 12.0, 1.0)])
def test_vicsek_matches_independent_implementation(n: int, box: float, eta: float) -> None:
    """The engine agrees with a second implementation of Eqs. (1)-(3) (dense
    arrays, NumPy only) over 60 steps.  The two add the same numbers in a
    different order, so they differ by rounding, about 1e-16 per step; the bound
    of 1e-9 leaves room for that to grow and is far below any real difference
    (a wrong neighbour or a shifted update changes headings by order 1)."""
    seed = 9
    run_seed = int(derive_seeds(seed, 1)[0])
    va, pos, theta = _vicsek_reference(n, box, eta, 0.03, 1.0, run_seed, 60)
    r = simulate("PM-064", eta=eta, L=box, initial=n, seed=seed, max_steps=60)
    assert r.stop_reason == "step-limit" and r.t[-1] == 60.0
    assert np.max(np.abs(r.series["order parameter"] - va)) < 1e-9
    dx = np.column_stack([r.node["x"], r.node["y"]]) - pos
    dx -= box * np.rint(dx / box)
    assert np.max(np.abs(dx)) < 1e-9
    assert np.max(np.abs(np.angle(np.exp(1j * (r.node["heading"] - theta))))) < 1e-9


def test_vicsek_two_particles_by_hand() -> None:
    """One update worked by hand (eta = 0, v = 0.03, r = 1, L = 10), Eqs. (1)-(2).

    * A at (0.5, 0.5) heading 0 and B at (0.5, 1.0) heading pi/2 are 0.5 apart:
      both take the mean direction pi/4.  They move with their old headings:
      A to (0.53, 0.5), B to (0.5, 1.03).
    * C at (0.01, 5) heading pi and D at (9.8, 5) heading pi/2 are 0.21 apart
      through the periodic boundary: both take 3 pi/4.  C moves to x = -0.02,
      which is 9.98 in the box; D moves to (9.8, 5.03).
    * E at (5, 8) heading -2 has no neighbour: it keeps -2 and moves 0.03 along it.
    """
    state = _start("PM-064", {"eta": 0.0, "L": 10.0}, InitSpec(count=5))
    state.data["pos"][:] = [[0.5, 0.5], [0.5, 1.0], [0.01, 5.0], [9.8, 5.0], [5.0, 8.0]]
    state.data["theta"][:] = [0.0, np.pi / 2, np.pi, np.pi / 2, -2.0]
    _advance(state)
    want_theta = [np.pi / 4, np.pi / 4, 3 * np.pi / 4, 3 * np.pi / 4, -2.0]
    want_pos = [[0.53, 0.5], [0.5, 1.03], [9.98, 5.0], [9.8, 5.03],
                [5.0 + 0.03 * np.cos(-2.0), 8.0 + 0.03 * np.sin(-2.0)]]
    assert np.allclose(state.data["theta"], want_theta, atol=1e-14)
    assert np.allclose(state.data["pos"], want_pos, atol=1e-14)
    # second update: the pairs are aligned and stay so; each particle now moves along its new heading
    _advance(state)
    assert np.allclose(state.data["theta"], want_theta, atol=1e-14)
    step = 0.03 * np.sqrt(0.5)
    assert np.allclose(state.data["pos"][0], [0.53 + step, 0.5 + step], atol=1e-14)
    assert np.allclose(state.data["pos"][2], [9.98 - step, 5.0 + step], atol=1e-14)


def test_vicsek_noise_is_uniform_on_the_stated_interval() -> None:
    """Eq. (2): the new heading is the neighbourhood mean plus a uniform angle in
    [-eta/2, eta/2].  In a box so large that nobody has a neighbour the mean is
    the particle's own heading, so the change of heading in one step is the
    noise itself: it must stay within eta/2 and have the mean 0 and the variance
    eta^2/12 of a uniform variable (tolerance: four standard errors, n = 20000)."""
    eta, n = 1.3, 20_000
    state = _start("PM-064", {"eta": eta, "L": 1e5}, InitSpec(count=n), seed=3)
    before = state.data["theta"].copy()
    assert np.all(np.abs(before) <= np.pi)  # initial headings cover the circle
    _advance(state)
    d = state.data["theta"] - before
    assert np.max(np.abs(d)) <= eta / 2 + 1e-12
    sd = eta / np.sqrt(12)
    assert abs(d.mean()) < 4 * sd / np.sqrt(n)
    # a uniform variable has fourth central moment (9/5) sd^4, so the sample variance has
    # standard error sqrt((9/5 - 1) / n) sd^2
    assert abs(d.var() - sd**2) < 4 * np.sqrt(0.8) * sd**2 / np.sqrt(n)


def test_vicsek_zero_noise_aligns() -> None:
    """Exact limit eta = 0: particles that keep interacting end up with one
    common heading, v_a = 1.  At the density of the source's Fig. 1d (N = 300,
    L = 5) the order parameter rises without ever falling by more than rounding
    and is 1 to within 1e-9 after 1000 steps.  With the small noise of that
    figure (eta = 0.1) the motion is 'ordered' as the caption says: v_a stays
    above 0.99 over the second half of the run."""
    r = simulate("PM-064", eta=0.0, L=5.0, initial=300, seed=1, max_steps=1000)
    va = r.series["order parameter"]
    assert va[0] < 0.2  # random start: about 1/sqrt(300) = 0.06
    assert 1.0 - va[-1] < 1e-9 and va.max() <= 1.0 + 1e-12
    assert np.all(np.diff(va)[50:] > -1e-9)
    r = simulate("PM-064", eta=0.1, L=5.0, initial=300, seed=1, max_steps=1000)
    assert r.series["order parameter"][500:].min() > 0.99
    assert r.scalars["late_mean_order_parameter"] == pytest.approx(r.series["order parameter"][500:].mean())


@pytest.mark.parametrize(("n", "box"), [(40, 3.1), (400, 10.0)])
def test_vicsek_maximal_noise_is_random_headings(n: int, box: float) -> None:
    """Exact limit eta = 2 pi: every new heading is uniform on the circle and
    independent of everything else, so E[v_a^2] = 1/N exactly at every step
    after the first (analytic.vicsek_random_headings_order).  Checked over
    6 runs x 2000 steps, which are independent samples; tolerance four standard
    errors of the sample mean of v_a^2.  For N = 400 the mean of v_a also
    matches the large-N (Rayleigh) value sqrt(pi/4N) within four standard errors."""
    rms, mean = analytic.vicsek_random_headings_order(n)
    va = np.concatenate([
        simulate("PM-064", eta=2 * np.pi, L=box, initial=n, seed=s, max_steps=2000).series["order parameter"][1:]
        for s in range(6)])
    sq = va**2
    assert abs(sq.mean() - rms**2) < 4 * sq.std(ddof=1) / np.sqrt(sq.size)
    if n >= 400:
        assert abs(va.mean() - mean) < 4 * va.std(ddof=1) / np.sqrt(va.size)


def test_vicsek_order_falls_with_noise() -> None:
    """The source's Fig. 2a: v_a against eta at density 4 for N = 40 (L = 3.1),
    100 (L = 5) and 400 (L = 10).  v_a is the mean over all steps after the
    first 1000 of several runs (N = 40, 100: 8 runs of 4000 steps; N = 400:
    4 runs of 3000 steps).

    Asserted, as the figure shows: for each size v_a falls steadily from close
    to 1 as eta grows; at low noise (eta = 1) the three sizes nearly coincide;
    at high noise (eta = 4, 5) larger systems have lower v_a.  Asserted, exact
    and independent of the figure: v_a never exceeds the upper bound
    sqrt(s^2 + (1 - s^2)/N), s = sin(eta/2)/(eta/2), that follows from Eq. (2)
    (analytic.vicsek_order_upper_bound; tolerance four standard errors).  At
    eta = 1 it also lies within 0.015 of the estimate s (1 - eta^2 / (24 n)),
    n = 4 pi + 1 particles per neighbourhood, which treats each particle's
    mean direction as an average of n independent headings.

    NOT reproduced, and therefore not asserted: the figure's numbers.  The
    figure is vector graphics, so the symbols' coordinates can be read from the
    PDF (to about 0.005 where symbols do not overlap).  For N = 40 it shows
    v_a = 0.935, 0.802, 0.597, 0.273, 0.167 at eta = 1.0, 1.8, 2.7, 3.9, 4.9;
    this implementation gives 0.957, 0.865, 0.713, 0.452, 0.217 (standard
    errors below 0.002).  The figure's curve is matched within 0.03 when the
    noise is made 1.2 times wider than its axis says (0.939, 0.810, 0.600,
    0.256, 0.144), and it lies between our results for density 4 and for
    density 0.4, the value the source's text quotes for its critical noise.
    The source explains neither; Eq. (2), not the figure, is what is implemented."""
    sizes = [(40, 3.1, 8, 4000), (100, 5.0, 8, 4000), (400, 10.0, 4, 3000)]
    etas = (1.0, 2.0, 3.0, 4.0, 5.0)
    table = {}
    for n, box, n_runs, steps in sizes:
        got = []
        for eta in etas:
            runs = [simulate("PM-064", eta=eta, L=box, initial=n, seed=s, max_steps=steps)
                    .series["order parameter"][1000:].mean() for s in range(n_runs)]
            mean, se = float(np.mean(runs)), float(np.std(runs, ddof=1) / np.sqrt(n_runs))
            assert se < 0.02
            assert mean <= analytic.vicsek_order_upper_bound(eta, n) + 4 * se
            got.append(mean)
        assert np.all(np.diff(got) < -0.05), got
        s1 = np.sin(0.5) / 0.5
        assert abs(got[0] - s1 * (1 - 1 / (24 * (4 * np.pi + 1)))) < 0.015
        table[n] = got
    assert table[40][3] > table[100][3] + 0.03 > table[400][3] + 0.06
    assert table[40][4] > table[100][4] + 0.03 > table[400][4] + 0.06


# ========================================================== Hegselmann-Krause
def _hk_exact(x: list[Fraction], eps: Fraction) -> list[list[Fraction]]:
    """Model (BC) of the source in exact rational arithmetic, all pairs compared:
    the list of profiles x(0), x(1), ... up to and including the first that repeats."""
    out = [x]
    while True:
        new = []
        for xi in x:
            near = [xj for xj in x if abs(xi - xj) <= eps]
            new.append(sum(near, Fraction(0)) / len(near))
        out.append(new)
        if new == x:
            return out
        x = new


def _values(x: Any) -> InitSpec:
    return InitSpec(mode="values", values=[float(v) for v in x])


@pytest.mark.parametrize("eps", [0.039, 0.151, 0.303])
def test_hk_matches_exact_rational_reference(eps: float) -> None:
    """The engine (sorted sweep with running sums, floating point) against the
    model written out in exact fractions with all pairs compared.  40 agents,
    10 random start profiles (uniform on [0, 1]) per bound.  The reference is
    given exactly the numbers the engine gets (the binary values of the start
    opinions and of eps), so it is the exact dynamics of the same input.  Every
    profile along the way agrees to 1e-12, the run stops after the same number
    of periods and leaves the same number of distinct opinions.

    A first version of this test used start opinions on the decimal grid k/500
    with eps = 0.039.  It failed, and the cause was the test input, not the
    update: averages of such opinions are sometimes exactly 0.039 apart as
    decimals, and whether two opinions exactly eps apart hear each other is then
    decided by the last bit of a floating-point subtraction.  That limit of the
    engine is recorded in the model's notes; with input that is exact in binary
    (the two-agent and six-agent tests) the comparison '<=' is exact."""
    rng = np.random.default_rng(round(eps * 1000))
    for _ in range(10):
        start = rng.random(40)
        exact = _hk_exact([Fraction(float(v)) for v in start], Fraction(eps))
        state = _start("PM-049", {"epsilon": eps}, _values(start))
        for profile in exact[1:]:
            _advance(state)
            assert np.max(np.abs(state.data["x"] - np.asarray([float(v) for v in profile]))) < 1e-12
        assert state.stop_reason == "absorbed"
        s = ENGINE.scalars(state)
        assert s["periods"] == len(exact) - 2
        assert s["n_opinions"] == len(set(exact[-1])) == s["n_groups"]


def test_hk_two_agents_by_hand() -> None:
    """Two agents: within the bound (the bound itself included, '<=' in Eq. 2.3)
    both move to the midpoint in one period; outside it nothing ever changes."""
    r = simulate("PM-049", epsilon=0.25, initial=_values([0.25, 0.5]))
    assert r.stop_reason == "absorbed" and r.scalars["consensus"] == 1 and r.scalars["periods"] == 1
    assert r.node["final_opinion"].tolist() == [0.375, 0.375]
    r = simulate("PM-049", epsilon=0.25, initial=_values([0.25, 0.5625]))
    assert r.scalars["consensus"] == 0 and r.scalars["periods"] == 0 and r.scalars["n_opinions"] == 2
    assert r.node["final_opinion"].tolist() == [0.25, 0.5625]
    # three agents by hand, eps = 1: (0, 1, 2) -> (1/2, 1, 3/2), the outer two not yet hearing
    # each other; then all three are within 1 of each other -> (1, 1, 1); then no change
    state = _start("PM-049", {"epsilon": 1.0}, _values([0.0, 1.0, 2.0]))
    seen = []
    for _ in range(3):
        _advance(state)
        seen.append(state.data["x"].tolist())
    assert seen == [[0.5, 1.0, 1.5], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    assert state.stop_reason == "absorbed" and ENGINE.scalars(state)["periods"] == 2


def _is_eps_profile(x: np.ndarray, eps: float) -> bool:
    return bool(np.all(np.diff(np.sort(x)) <= eps))


def test_hk_small_groups_property_iv() -> None:
    """Source, Sec. 3 D, Property IV and the remarks after it:

    * for n = 2, 3, 4 a consensus is approached if and only if the start profile
      is an eps-profile (neighbouring opinions at most eps apart): checked on
      3000 random profiles for each n, of which roughly half are eps-profiles;
    * 'no longer true for n = 5': random search finds eps-profiles of five
      agents that do not reach a consensus;
    * five agents exactly eps apart reach a consensus, six agents exactly eps
      apart do not (start values are multiples of 1/8, exact in binary)."""
    def consensus(x: np.ndarray, eps: float) -> bool:
        state = _start("PM-049", {"epsilon": eps}, _values(x))
        assert ENGINE.advance(state, StopSpec()) == "absorbed"
        return bool(ENGINE.scalars(state)["consensus"])

    rng = np.random.default_rng(5)
    for n in (2, 3, 4):
        eps = {2: 0.5, 3: 0.4, 4: 0.35}[n]
        both = [0, 0]
        for _ in range(3000):
            x = rng.random(n)
            reached = consensus(x, eps)
            assert reached == _is_eps_profile(x, eps)
            both[reached] += 1
        assert min(both) > 500
    counterexamples = 0
    for _ in range(3000):
        x = rng.random(5)
        if not consensus(x, 0.3):
            counterexamples += _is_eps_profile(x, 0.3)
        else:
            assert _is_eps_profile(x, 0.3)  # Property III: consensus needs an eps-profile
    assert counterexamples > 0
    five = simulate("PM-049", epsilon=0.125, initial=_values(np.arange(5) / 8))
    six = simulate("PM-049", epsilon=0.125, initial=_values(np.arange(6) / 8))
    assert five.scalars["consensus"] == 1 and six.scalars["consensus"] == 0
    assert six.scalars["n_opinions"] == 2


def test_hk_order_and_splits_properties_i_ii() -> None:
    """Source, Sec. 3 D, Properties I and II, on 625 random start opinions (the
    source's population size) for six bounds: an update never changes the order
    of the opinions (up to 1e-12 for rounding), and once two neighbouring
    opinions are more than eps apart they stay so.  The run ends in finite time
    (Result 6) with every remaining opinion more than eps from the next."""
    for k, eps in enumerate((0.01, 0.05, 0.1, 0.15, 0.2, 0.25)):
        state = _start("PM-049", {"epsilon": eps}, InitSpec(count=625), seed=k)
        order = np.argsort(state.data["x"], kind="stable")
        split = np.zeros(624, bool)
        while state.stop_reason is None:
            _advance(state)
            gaps = np.diff(state.data["x"][order])
            assert gaps.min() > -1e-12
            assert np.all(gaps[split] > eps)
            split |= gaps > eps
        assert state.stop_reason == "absorbed" and state.step < 200
        final = np.unique(state.data["x"])
        assert final.size == 1 or np.diff(final).min() > eps
        assert ENGINE.scalars(state)["n_opinions"] == 1 + np.count_nonzero(split)


def test_hk_regular_profiles_of_the_source() -> None:
    """The deterministic single runs described in the source's Sec. 4.1, started
    from a 'regular' profile (equally spaced opinions; taken here as running
    from 0 to 1 inclusive, which the source does not spell out):

    * Figs. 4-5, 50 opinions, eps = 0.2: the profile 'splits in period t6' and
      'from period 7 to 8 onwards nothing changes anymore'; two camps remain;
    * Fig. 7, 100 opinions, eps = 0.05: 'the profile splits 8 times';
    * Fig. 8, 100 opinions, eps = 0.25: 'no split, total consensus'.

    With opinions at the midpoints of n equal intervals instead, the Fig. 7 run
    splits 7 times, not 8, which is why the inclusive reading is used."""
    r = simulate("PM-049", epsilon=0.2, initial=_values(np.linspace(0, 1, 50)))
    groups = r.series["opinion groups"]
    assert groups[:6].tolist() == [1] * 6 and groups[6] == 2  # first split seen after the 6th update
    assert r.scalars["periods"] == 7 and r.scalars["n_opinions"] == 2 and r.stop_reason == "absorbed"
    final = np.unique(r.node["final_opinion"])
    assert final[0] + final[1] == pytest.approx(1.0, abs=1e-12)  # the two camps mirror each other
    r = simulate("PM-049", epsilon=0.05, initial=_values(np.linspace(0, 1, 100)))
    assert r.scalars["n_opinions"] == 9 and r.series["opinion groups"][-1] == 9
    r = simulate("PM-049", epsilon=0.25, initial=_values(np.linspace(0, 1, 100)))
    assert r.scalars["consensus"] == 1 and np.all(r.series["opinion groups"] == 1)
    assert r.node["final_opinion"][0] == pytest.approx(0.5, abs=1e-12)
    r = simulate("PM-049", epsilon=0.05, initial=_values((np.arange(100) + 0.5) / 100))
    assert r.scalars["n_opinions"] == 8


def test_hk_random_start_examples_of_fig_2() -> None:
    """Source, Sec. 4.1 and Fig. 2: single runs from 625 random opinions end with
    'exactly 38 different opinions' at eps = 0.01, in 'two camps' at eps = 0.15
    (called fairly typical for that bound) and in consensus at eps = 0.25.  The
    source's random start profile is not available, so only what does not
    depend on it is asserted, over 20 seeds: at 0.25 every run ends in
    consensus; at 0.15 no run does, and two surviving opinions is the most
    frequent outcome (11 of our 20 runs; the other 9 keep a third opinion
    between the two camps); at 0.01 the number of surviving opinions varies
    from run to run (35 to 43 here) and its range includes 38."""
    few, many = [], []
    for seed in range(20):
        assert simulate("PM-049", epsilon=0.25, initial=625, seed=seed).scalars["consensus"] == 1
        few.append(simulate("PM-049", epsilon=0.15, initial=625, seed=seed).scalars["n_opinions"])
        many.append(simulate("PM-049", epsilon=0.01, initial=625, seed=seed).scalars["n_opinions"])
    assert set(few) == {2, 3} and few.count(2) > few.count(3)
    assert min(many) <= 38 <= max(many) and min(many) > 30 and max(many) < 50
