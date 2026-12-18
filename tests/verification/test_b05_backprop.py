"""Verification of PM-495, back-propagation (Rumelhart, Hinton and
Williams, Nature, 1986), on the mirror-symmetry task of Fig. 1."""

from __future__ import annotations

import itertools

import numpy as np

from unde import simulate
from unde.analytic_backprop import bp_error, bp_gradients, bp_sweep, bp_symmetry_cases
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-495")
SEEDS = range(10)


def _params(**kw: float) -> dict[str, float]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def _net(seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.uniform(-1, 1, (7, 3)), rng.uniform(-1, 1, (4, 2)), rng.uniform(-1, 1, (3, 1))]


def test_backward_pass_gives_the_gradient() -> None:
    """Eqs. (4)-(7): the backward pass gives dE/dw of Eq. (3), summed over
    the cases, for every weight and bias of a three-layer net (checked by
    central differences), also with the error margin of Fig. 4."""
    x, d = bp_symmetry_cases(6)
    w = _net(1)
    for margin in (0.0, 0.2):
        g = bp_gradients(w, x, d, margin)
        h = 1e-6
        for k, m in enumerate(w):
            for idx in itertools.product(*(range(s) for s in m.shape)):
                up = [a.copy() for a in w]
                dn = [a.copy() for a in w]
                up[k][idx] += h
                dn[k][idx] -= h
                num = (bp_error(up, x, d, margin) - bp_error(dn, x, d, margin)) / (2 * h)
                assert abs(num - g[k][idx]) < 1e-6


def test_momentum_update() -> None:
    """Eq. (9): Delta w(t) = -epsilon dE/dw(t) + alpha Delta w(t-1)."""
    x, d = bp_symmetry_cases(6)
    w = _net(2)
    prev = [np.full_like(m, 0.01) for m in w]
    new_w, new_dw = bp_sweep(w, prev, x, d, 0.1, 0.9)
    g = bp_gradients(w, x, d)
    for k in range(3):
        np.testing.assert_allclose(new_dw[k], -0.1 * g[k] + 0.9 * prev[k])
        np.testing.assert_allclose(new_w[k], w[k] + new_dw[k])


def test_symmetry_is_learned() -> None:
    """Fig. 1: with epsilon = 0.1, alpha = 0.9 and weights from [-0.3, 0.3]
    the 6-2-1 net learns to classify all 64 inputs (the source's run took
    1,425 sweeps).  Here most starts learn within 6,000 sweeps, with a
    median of the same order; the error E falls on the way."""
    sweeps = []
    for seed in SEEDS:
        r = simulate(M, None, _params(), seed=seed, max_steps=6000)
        e = np.asarray(r.series["total error E"])
        assert e[-1] < e[0]
        if r.stop_reason == "absorbed":
            sweeps.append(r.scalars["sweeps"])
    assert len(sweeps) >= 6
    assert 500 < float(np.median(sweeps)) < 4000


def test_learned_solution_of_figure_1() -> None:
    """Fig. 1 caption: in a learned net, for each hidden unit the weights
    symmetric about the middle are equal in size and opposite in sign; the
    two hidden units have opposite weights; the three weights on one side
    give a different sum for each of the 8 half-patterns; the hidden units
    have negative biases and the output a positive one."""
    found = 0
    for seed in SEEDS:
        r = simulate(M, None, _params(), seed=seed, max_steps=6000)
        if r.stop_reason != "absorbed":
            continue
        found += 1
        assert r.scalars["mirror_asymmetry"] < 0.05
        assert r.scalars["hidden_weight_correlation"] < -0.95
        wih = r.events["input_hidden"].reshape(7, 2)
        who = r.events["hidden_output"].reshape(3, 1)
        for unit in range(2):
            sums = [float(np.dot(p, wih[:3, unit])) for p in itertools.product((0, 1), repeat=3)]
            gaps = np.diff(np.sort(sums))
            assert gaps.min() > 0.02 * np.abs(wih[:3, unit]).max()
        assert np.all(wih[6] < 0) and who[2, 0] > 0
    assert found >= 6
