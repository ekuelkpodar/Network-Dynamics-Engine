"""A3 lattice walks and A4 coverage."""

import numpy as np
import pytest

from unde.toolkit import coverage, walks


def test_msd_equals_step_count_before_boundary():
    r = walks.displacement_test(n_walkers=6000, n_steps=40, seed=3)
    assert r.parameters["boundary"] == 41
    assert not r.warnings                     # boundary farther than the horizon
    assert r.errors["max_abs_z"] < 4.5        # 40 steps, pre-declared tolerance
    assert r.errors["max_rel_error"] < 0.08


def test_boundary_contact_is_separated_from_scaling():
    pos, contact = walks.lattice_walks(2000, 200, seed=1, boundary=5)
    assert (contact >= 0).mean() > 0.9
    _msd, count = walks.msd_before_contact(pos, contact)
    assert count[0] == 2000 and count[-1] < 200
    # an absorbed walker never leaves the boundary
    w = int(np.nonzero(contact >= 0)[0][0])
    assert np.all(pos[w, contact[w]:] == pos[w, contact[w]])


def test_track_fit_separates_noise_from_diffusion():
    pos, _ = walks.lattice_walks(3000, 60, seed=5)
    clean = walks.infer_from_tracks(walks.observe(pos, 0.0, seed=5))
    noisy = walks.infer_from_tracks(walks.observe(pos, 0.7, seed=5))
    assert clean["slope"] == pytest.approx(1.0, abs=0.05)
    assert clean["sigma_hat"] < 0.15
    assert noisy["slope"] == pytest.approx(1.0, abs=0.05)   # noise does not bias the slope
    assert noisy["sigma_hat"] == pytest.approx(0.7, abs=0.06)


def test_walks_replay_and_streams_differ():
    a, _ = walks.lattice_walks(10, 20, seed=9)
    b, _ = walks.lattice_walks(10, 20, seed=9)
    c, _ = walks.lattice_walks(10, 20, seed=10)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_one_cell_on_unit_square_converges_to_centre():
    q, m = coverage.unit_square_cells(51)
    p, costs, term = coverage.lloyd(np.array([[0.1, 0.9]]), q, m)
    assert term == "converged"
    assert p[0] == pytest.approx([0.5, 0.5], abs=1e-12)
    assert costs[-1] == pytest.approx(1 / 6, rel=1e-3)   # polar moment of the unit square


def test_lloyd_cost_never_increases_and_matches_continuous_flow():
    r = coverage.compare(n_sites=4, seed=2, cells=41)
    assert r.values["lloyd_cost_monotone"]
    assert r.termination == "converged"
    assert r.errors["cost_gap"] < 5e-3
    # coverage is reported separately from the cost
    assert 0 < r.values["lloyd_coverage"] <= 1


def test_coverage_and_cost_are_different_quantities():
    q, m = coverage.unit_square_cells(41)
    centre = np.array([[0.5, 0.5]])
    corner = np.array([[0.0, 0.0]])
    assert coverage.coverage_fraction(centre, q, m, 0.3) > coverage.coverage_fraction(corner, q, m, 0.3)
    assert coverage.coverage_fraction(centre, q, m, 1.0) == 1.0
    with pytest.raises(ValueError):
        coverage.lloyd(np.array([0.5, 0.5]), q, m)
