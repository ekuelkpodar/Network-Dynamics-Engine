"""Verification of PM-557, the quantum repeater with nested purification
(Briegel, Dür, Cirac, Zoller, Phys. Rev. Lett. 81, 5932 (1998), read as
arXiv quant-ph/9803056v1).  Eqs. (5) and (6) are checked against explicit
density-matrix calculations with the error models (2)-(4)."""

from __future__ import annotations

import itertools

import numpy as np

from unde import simulate
from unde.analytic_repeater import (
    qr_connection_fidelity,
    qr_purification,
    qr_purification_interval,
    qr_resources,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-557")
P: dict[str, float] = {"L": 2, "n": 7, "F1": 0.96, "p1": 0.995, "p2": 0.995, "eta": 0.995}

I2 = np.eye(2)
X = np.array([[0.0, 1.0], [1.0, 0.0]])
Z = np.diag([1.0, -1.0])
H = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
CNOT = np.array([[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
PHI = np.array([1.0, 0, 0, 1]) / np.sqrt(2)
N_Q = 4


def _werner(f: float) -> np.ndarray:
    p = np.outer(PHI, PHI)
    return f * p + (1 - f) / 3 * (np.eye(4) - p)


def _embed(u: np.ndarray, qubits: list[int]) -> np.ndarray:
    """u acting on the given qubits of four (qubit 0 is the most significant)."""
    k = len(qubits)
    out = np.zeros((16, 16))
    for i in range(16):
        bits = [(i >> (N_Q - 1 - q)) & 1 for q in range(N_Q)]
        sub = int("".join(str(bits[q]) for q in qubits), 2)
        for s2 in range(2 ** k):
            if u[s2, sub] == 0:
                continue
            nb = bits.copy()
            for t, q in enumerate(qubits):
                nb[q] = (s2 >> (k - 1 - t)) & 1
            out[int("".join(map(str, nb)), 2), i] += u[s2, sub]
    return out


def _depolarised(rho: np.ndarray, qubits: list[int]) -> np.ndarray:
    """tr_qubits(rho) (x) I / 2^k, as an average over Pauli operators."""
    paulis = [I2, X, Z, X @ Z]
    out = np.zeros_like(rho)
    for ps in itertools.product(range(4), repeat=len(qubits)):
        u = np.eye(16)
        for q, k in zip(qubits, ps, strict=True):
            u = _embed(paulis[k], [q]) @ u
        out += u @ rho @ u.T
    return out / 4 ** len(qubits)


def _operate(rho: np.ndarray, u: np.ndarray, qubits: list[int], p: float) -> np.ndarray:
    """Eqs. (2)-(3): p rho_ideal + (1 - p) tr{rho_ideal} (x) I / 2^k."""
    g = _embed(u, qubits)
    ideal = g @ rho @ g.T
    return p * ideal + (1 - p) * _depolarised(ideal, qubits)


def _measure(rho: np.ndarray, q: int, eta: float) -> list[tuple[int, np.ndarray]]:
    """Eq. (4): outcome k with the POVM eta |k><k| + (1 - eta) |1-k><1-k|."""
    proj = [_embed(np.diag([1.0, 0.0]), [q]), _embed(np.diag([0.0, 1.0]), [q])]
    return [(k, eta * proj[k] @ rho @ proj[k] + (1 - eta) * proj[1 - k] @ rho @ proj[1 - k]) for k in (0, 1)]


def _reduce(rho: np.ndarray, keep: tuple[int, int]) -> np.ndarray:
    r = rho.reshape([2] * 8)
    a, b = keep
    others = [q for q in range(4) if q not in keep]
    letters = "abcd"
    ket = list(letters)
    bra = [letters[q] if q in others else "efgh"[q] for q in range(4)]
    spec = "".join(ket) + "".join(bra) + "->" + letters[a] + letters[b] + "efgh"[a] + "efgh"[b]
    return np.einsum(spec, r).reshape(4, 4)


def _swap(f: float, p1: float, p2: float, eta: float) -> float:
    """Connect pairs (0, 1) and (2, 3): noisy CNOT on 1 -> 2, measure 1 in
    the X basis and 2 in the Z basis, Pauli correction on 3 (one-qubit
    operation)."""
    rho = np.kron(_werner(f), _werner(f))
    rho = _operate(rho, CNOT, [1, 2], p2)
    h = _embed(H, [1])
    rho = h @ rho @ h.T
    fid = 0.0
    for k1, r1 in _measure(rho, 1, eta):
        for k2, r2 in _measure(r1, 2, eta):
            corr = np.linalg.matrix_power(Z, k1) @ np.linalg.matrix_power(X, k2)
            fid += float(PHI @ _reduce(_operate(r2, corr, [3], p1), (0, 3)) @ PHI)
    return fid


def _purify(f: float, p2: float, eta: float) -> tuple[float, float]:
    """Pairs (0, 1) and (2, 3): bilateral noisy CNOTs 0 -> 2 and 1 -> 3,
    measure 2 and 3, keep pair (0, 1) when the results agree."""
    rho = np.kron(_werner(f), _werner(f))
    rho = _operate(rho, CNOT, [0, 2], p2)
    rho = _operate(rho, CNOT, [1, 3], p2)
    succ = fid = 0.0
    for k1, r1 in _measure(rho, 2, eta):
        for k2, r2 in _measure(r1, 3, eta):
            if k1 == k2:
                red = _reduce(r2, (0, 1))
                succ += float(np.trace(red))
                fid += float(PHI @ red @ PHI)
    return fid / succ, succ


def test_connection_formula_matches_density_matrices() -> None:
    """Eq. (5) for L = 2 against the density matrix of a swap with
    imperfect operations; for larger L Eq. (5) is the same swap repeated."""
    for f, p1, p2, eta in ((0.9, 1, 1, 1), (0.9, 0.99, 0.98, 0.97), (0.8, 0.95, 0.9, 0.99), (0.97, 0.995, 0.995, 0.995)):
        assert abs(_swap(f, p1, p2, eta) - qr_connection_fidelity(f, 2, p1, p2, eta)) < 1e-12
    f, args = 0.93, (0.99, 0.98, 0.97)
    g = f
    for k in range(2, 7):
        g = qr_connection_fidelity(g, 2, *args) if k == 2 else 0.25 + 0.75 * (
            args[0] * args[1] * (4 * args[2] ** 2 - 1) / 3) * ((4 * g - 1) / 3) * ((4 * f - 1) / 3)
        assert abs(g - qr_connection_fidelity(f, k, *args)) < 1e-12


def test_purification_formula_matches_density_matrices() -> None:
    """Eq. (6): the new fidelity of the recurrence step with imperfect CNOTs
    and measurements, and its success probability; for perfect operations it
    is the formula of Bennett et al."""
    for f, p2, eta in ((0.8, 1, 1), (0.8, 0.98, 1), (0.8, 1, 0.97), (0.9, 0.97, 0.98), (0.95, 0.995, 0.995)):
        new, ps = _purify(f, p2, eta)
        a, b = qr_purification(f, p2, eta)
        assert abs(new - a) < 1e-12 and abs(ps - b) < 1e-12
    f = 0.85
    g = (1 - f) / 3
    assert abs(qr_purification(f, 1, 1)[0] - (f * f + g * g) / (f * f + 2 * f * g + 5 * g * g)) < 1e-15


def test_purification_interval_and_connection_curve() -> None:
    """Fig. 2: the purification map has fixed points 1/2 < F_min < F_max < 1
    with imperfect operations (1/2 and 1 for perfect ones), pairs inside
    move up towards F_max; the connection curve stays below the diagonal on
    (1/4, 1] with an offset at F = 1."""
    lo, hi = qr_purification_interval(1.0, 1.0)
    assert abs(lo - 0.5) < 1e-9 and hi == 1.0
    lo, hi = qr_purification_interval(0.995, 0.995)
    assert 0.5 < lo < 0.6 and 0.98 < hi < 1.0
    for f in np.linspace(lo + 0.01, hi - 0.01, 20):
        assert f < qr_purification(f, 0.995, 0.995)[0] < hi
    for f in np.linspace(0.26, 1.0, 50):
        assert qr_connection_fidelity(f, 2, 0.995, 0.995, 0.995) < f
    q = 0.995 ** 2 * (4 * 0.995 ** 2 - 1) / 3
    assert abs(1 - qr_connection_fidelity(1.0, 2, 0.995, 0.995, 0.995) - 0.75 * (1 - q)) < 1e-12


def test_fidelity_decays_exponentially_without_purification() -> None:
    """Connecting all N pairs at once: F_N - 1/4 shrinks by a constant
    factor per added segment, and soon falls below F_min."""
    lo, _ = qr_purification_interval(0.995, 0.995)
    gaps = []
    for n in range(1, 8):
        r = simulate(M, None, {**P, "n": n}, seed=0, variant="no-purification")
        gaps.append(r.scalars["final_fidelity"] - 0.25)
        assert r.scalars["segments_spanned"] == 2 ** n
    ratios = [np.log(gaps[k + 1] / gaps[k]) / (2 ** (k + 1) - 2 ** k) for k in range(6)]
    assert np.allclose(ratios, ratios[0])
    assert gaps[-1] + 0.25 < lo


def test_nested_protocol_needs_polynomial_resources() -> None:
    """The nested protocol keeps the fidelity at F1 or above over N = 2^7 =
    128 segments, and uses R = prod (L M_k) = N^(log_L M + 1) elementary
    pairs (Eq. 1, M the geometric mean of the copies per level): a power of
    N whose exponent stays put as N grows."""
    exps = []
    for n in range(3, 8):
        r = simulate(M, None, {**P, "n": n}, seed=n)
        s, ev = r.scalars, r.events
        assert s["success"] and s["final_fidelity"] >= 0.96 and s["segments_spanned"] == 2 ** n
        assert abs(s["log10_elementary_pairs"] - np.sum(np.log10(2 * ev["copies"]))) < 1e-9
        assert abs(10 ** s["log10_elementary_pairs"] / qr_resources(2 ** n, 2, s["mean_copies"]) - 1) < 1e-9
        exps.append(s["log10_elementary_pairs"] / np.log10(2 ** n))
    assert max(exps) - min(exps) < 0.15 * min(exps) and max(exps) < 6


def test_copies_are_the_product_of_two_over_success() -> None:
    """M = prod_m 2 / p_succ^(m): the number of L-pairs actually used per
    purified pair, with failed steps repeated, averages to M."""
    samples, copies = [], []
    for s in range(600):
        ev = simulate(M, None, {**P, "n": 1}, seed=s).events
        samples.append(ev["sampled_copies"][0])
        copies.append(ev["copies"][0])
    assert np.ptp(copies) < 1e-12
    assert abs(np.mean(samples) / copies[0] - 1) < 0.08


def test_too_many_pairs_cannot_be_purified() -> None:
    """For a given working fidelity there is a largest number of pairs that
    can be connected before purification is impossible (F_L <= F_min)."""
    lo, _ = qr_purification_interval(0.995, 0.995)
    big = next(k for k in range(2, 200) if qr_connection_fidelity(0.96, k, 0.995, 0.995, 0.995) <= lo)
    ok = simulate(M, None, {**P, "L": big - 1, "n": 1}, seed=0)
    bad = simulate(M, None, {**P, "L": big, "n": 1}, seed=0)
    assert ok.scalars["success"] and not bad.scalars["success"]
