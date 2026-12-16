"""NetLSD heat-trace signature (Tsitsulin, Mottin, Karras, Bronstein, Müller, KDD 2018).

* Normalized Laplacian ``L = I - D^-1/2 A D^-1/2`` of the undirected, unweighted view
  (Sec. 4.1); an isolated node has a zero row (the convention of networkx and of the
  ``netlsd`` package), so every connected component, isolated nodes included, contributes
  one zero eigenvalue.
* Heat trace ``h_t = sum_j exp(-t lambda_j)`` (Eq. 4) at 250 times log-spaced in
  ``[1e-2, 1e2]`` (Sec. 5, "Parameter settings").
* Normalisations (Sec. 4.3): by the empty graph, whose eigenvalues are all zero, so
  ``h_t(empty) = n``; and by the complete graph with the paper's formula
  ``h_t(K_n) = 1 + (n - 1) exp(-t)``. (The exact normalized-Laplacian eigenvalue of ``K_n``
  is ``n / (n - 1)``, not 1; the paper's formula is kept so that signatures stay comparable
  with the package and the paper.)
* Large graphs (Sec. 4.2): ``k`` eigenvalues from each end of the spectrum (``k = 150`` in
  the paper's experiments), the interior filled by linear interpolation between them. The
  zero eigenvalues are known from the number of components and set exactly.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from unde.substrates import StaticGraph

from ..schemas import HeatTrace

FloatArray = NDArray[np.float64]

#: the paper's time grid
TIMES: FloatArray = np.logspace(-2, 2, 250)
#: eigenvalues taken from each end of the spectrum for large graphs (the paper's default)
DEFAULT_K = 150
#: up to this many nodes the spectrum is computed exactly
EXACT_MAX_N = 2000


def undirected_adjacency(g: StaticGraph) -> sp.csr_array:
    """0/1 adjacency of the undirected, unweighted view of ``g`` (no self-loops)."""
    a = g.to_scipy()
    a = sp.csr_array((np.ones(a.nnz), a.indices, a.indptr), shape=a.shape)
    if g.directed:
        a = sp.csr_array(((a + a.T) > 0).astype(np.float64))
    a.setdiag(0)
    a.eliminate_zeros()
    return a


def normalized_laplacian(a: sp.csr_array) -> sp.csr_array:
    deg = np.asarray(a.sum(axis=1)).ravel()
    inv = np.zeros_like(deg)
    nz = deg > 0
    inv[nz] = 1.0 / np.sqrt(deg[nz])
    d = sp.diags_array(inv)
    eye = sp.diags_array(nz.astype(np.float64))
    return sp.csr_array(eye - d @ a @ d)


def spectrum(a: sp.csr_array, k: int = DEFAULT_K, exact_max_n: int = EXACT_MAX_N) -> tuple[FloatArray, str, int]:
    """Eigenvalues of the normalized Laplacian, sorted: exact, or interpolated from ``k`` at each end.

    Returns (eigenvalues, method, number of zero eigenvalues set from the component count).
    """
    n = a.shape[0]
    lap = normalized_laplacian(a)
    n_zero = int(csgraph.connected_components(a, directed=False)[0])
    if n <= exact_max_n or n <= 2 * k + 2:
        vals = np.linalg.eigvalsh(lap.toarray())
        vals = np.sort(vals)
        vals[:n_zero] = 0.0
        return np.clip(vals, 0.0, 2.0), "exact", n_zero
    v0 = np.ones(n) / np.sqrt(n)
    both = spla.eigsh(lap, k=2 * k, which="BE", v0=v0, return_eigenvectors=False, tol=1e-10)
    both = np.sort(both)
    lower, upper = both[:k], both[k:]
    lower[: min(n_zero, k)] = 0.0
    vals = np.empty(n)
    vals[:k] = lower
    vals[n - k:] = upper
    vals[k - 1:n - k + 1] = np.linspace(lower[-1], upper[0], n - 2 * k + 2)
    return np.clip(vals, 0.0, 2.0), f"interpolated-k={k}", n_zero


def trace(eigenvalues: FloatArray, times: FloatArray = TIMES) -> FloatArray:
    """``h_t = sum_j exp(-t lambda_j)`` for every ``t``."""
    return np.asarray(np.exp(-np.outer(times, eigenvalues)).sum(axis=1), dtype=np.float64)


def heat_trace(g: StaticGraph, *, times: FloatArray | None = None, k: int = DEFAULT_K,
               exact_max_n: int = EXACT_MAX_N, backend: str = "builtin") -> HeatTrace:
    """The heat-trace signature of ``g`` with both normalisations."""
    t = TIMES if times is None else np.asarray(times, dtype=np.float64)
    a = undirected_adjacency(g)
    n = a.shape[0]
    if n == 0:
        raise ValueError("the heat trace needs at least one node")
    if backend == "netlsd":
        try:
            import netlsd  # optional: the `structure` extra
        except ImportError as e:
            raise ValueError("the 'netlsd' heat-trace backend is unavailable: the netlsd package is not installed "
                             "(install the 'structure' extra); the builtin backend needs no extra") from e

        n_eig: int | str = "full" if n <= exact_max_n or n <= 2 * k + 2 else k
        h = np.asarray(netlsd.heat(a, timescales=t, eigenvalues=n_eig, normalization=None), dtype=np.float64)
        method, k_used, n_zero = f"netlsd-package {getattr(netlsd, '__version__', '')}".strip(), k, 0
    elif backend == "builtin":
        vals, method, n_zero = spectrum(a, k, exact_max_n)
        h = trace(vals, t)
        k_used = k
    else:
        raise ValueError(f"unknown heat-trace backend {backend!r}; use 'builtin' or 'netlsd'")
    return HeatTrace(times=t.tolist(), trace=h.tolist(), normalised_empty=(h / n).tolist(),
                     normalised_complete=(h / (1.0 + (n - 1) * np.exp(-t))).tolist(), method=method,
                     k=None if method == "exact" else k_used, n_zero_deflated=n_zero)
