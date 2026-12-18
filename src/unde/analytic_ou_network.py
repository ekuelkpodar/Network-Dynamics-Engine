"""Linear stochastic network and its dominant patterns (R. F. Galan, 'On how
network architecture determines the dominant patterns of spontaneous neural
activity', PLoS ONE 3 (2008) e2148; results for PM-407).

Eq. (3): u(t + dt) = A u(t) + xi(t), A = (1 - alpha dt) E + W dt, with noise
covariance Q = (sigma dt)^2 E.  Eq. (5): the activity's covariance solves
C = A C A^T + Q; Eqs. (6)-(10): with A = L D L^-1, C = L P L^+ where
P_ij = Q~_ij / (1 - lambda_i lambda_j^*), Q~ = L^-1 Q L^-+.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["galan_covariance", "galan_kernel_matrix", "galan_matrix_a", "galan_modes", "galan_subspace_overlap"]

Floats = NDArray[np.float64]


def galan_kernel_matrix(side: int, period: float, width: float, variability: float, gain: float,
                        rng: np.random.Generator) -> Floats:
    """W for a side x side lattice with wrap-around boundaries: the kernel
    g(r) = exp(-r^2 / (2 width^2)) cos(2 pi r / period) centred on each unit
    (no self-coupling), plus normal noise with standard deviation
    ``variability`` times that of the kernel entries, divided by the matrix
    2-norm and multiplied by ``gain`` (Numerical details)."""
    xs = np.arange(side)
    x, y = np.meshgrid(xs, xs, indexing="ij")
    pos = np.column_stack([x.ravel(), y.ravel()])
    d = np.abs(pos[:, None, :] - pos[None, :, :])
    d = np.minimum(d, side - d)
    r = np.sqrt((d**2).sum(-1))
    w = np.exp(-(r**2) / (2 * width**2)) * np.cos(2 * np.pi * r / period)
    np.fill_diagonal(w, 0.0)
    w = w + rng.normal(0.0, variability * float(w.std()), w.shape)
    out: Floats = gain * w / float(np.linalg.norm(w, 2))
    return out


def galan_matrix_a(w: Floats, alpha: float, dt: float) -> Floats:
    """A = (1 - alpha dt) E + W dt (Eq. 3)."""
    out: Floats = (1.0 - alpha * dt) * np.eye(w.shape[0]) + w * dt
    return out


def galan_covariance(a: Floats, q: Floats) -> Floats:
    """C from Eq. (10): C = L P L^+ with P_ij = Q~_ij / (1 - lambda_i
    lambda_j^*), valid when every |lambda| < 1."""
    lam, lmat = np.linalg.eig(a)
    if float(np.abs(lam).max()) >= 1.0:
        raise ValueError("the noisy system is unstable: an eigenvalue of A has modulus 1 or more")
    linv = np.linalg.inv(lmat)
    qt = linv @ q @ linv.conj().T
    p = qt / (1.0 - lam[:, None] * lam[None, :].conj())
    out: Floats = np.real(lmat @ p @ lmat.conj().T)
    return 0.5 * (out + out.T)


def galan_modes(c: Floats) -> tuple[Floats, Floats]:
    """Eq. (11): eigenvalues (decreasing) and eigenvectors (columns) of C."""
    vals, vecs = np.linalg.eigh(c)
    order = np.argsort(-vals)
    return vals[order], vecs[:, order]


def galan_subspace_overlap(c_obs: Floats, c_pred: Floats, share: float = 0.5) -> tuple[int, float]:
    """The dominant modes of ``c_pred`` are those with eigenvalue at least
    ``share`` times the largest (k of them; on a lattice with wrap-around
    boundaries they come in near-degenerate groups, so single patterns are
    not comparable).  Returns k and the mean squared cosine of the principal
    angles between the top-k eigenvector spaces of the two matrices (1 when
    they span the same space)."""
    vp, ep = galan_modes(c_pred)
    k = int((vp >= share * vp[0]).sum())
    eo = galan_modes(c_obs)[1]
    return k, float(np.linalg.norm(ep[:, :k].T @ eo[:, :k]) ** 2 / k)
