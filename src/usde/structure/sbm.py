"""Stochastic block model fitting: Bernoulli likelihood, spectral start, greedy refinement, ICL.

The model (undirected, no self-loops): nodes in K blocks, an edge between a node of block
r and one of block s with probability ``p_rs``, independently. With hard labels the
maximum-likelihood block densities are ``p_rs = e_rs / N_rs`` (edges over node pairs), and
the classification log-likelihood is

    L = sum_{r <= s} [e_rs log p_rs + (N_rs - e_rs) log(1 - p_rs)] + sum_r n_r log(n_r / n).

K is chosen by the integrated classification likelihood of Daudin, Picard and Robin
("A mixture model for random graphs", Statistics and Computing 18, 2008):

    ICL(K) = L - (K (K + 1) / 4) log(n (n - 1) / 2) - ((K - 1) / 2) log n.

For each K the labels start from a seeded k-means (``scipy.cluster.vq.kmeans2``) of the
rows of the K leading adjacency eigenvectors (largest magnitude, so disassortative blocks
are seen too; ARPACK with a fixed start vector), then single nodes are moved to the block
that most increases L, in node order, until a sweep moves none (at most ``max_sweeps``).
Several k-means starts are tried and the best L kept. K is increased from 1 and the search
stops when ICL has fallen twice in a row or at ``k_max``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]

K_MAX = 8
N_INIT = 4
MAX_SWEEPS = 30


@dataclass
class SBMFit:
    k: int
    labels: IntArray
    sizes: list[int]
    p: FloatArray
    loglik: float
    icl: float
    icl_by_k: dict[int, float] = field(default_factory=dict)


def _xlogy(x: FloatArray, y: FloatArray) -> FloatArray:
    out = np.zeros_like(x, dtype=np.float64)
    mask = x > 0
    out[mask] = x[mask] * np.log(y[mask])
    return out


def _pairs(sizes: FloatArray) -> FloatArray:
    """N_rs for every pair of blocks (any leading batch dimensions)."""
    n = sizes[..., :, None] * sizes[..., None, :]
    diag = sizes * (sizes - 1) / 2
    idx = np.arange(sizes.shape[-1])
    n[..., idx, idx] = diag
    return n


def _edge_ll(e: FloatArray, n_pairs: FloatArray) -> FloatArray:
    """Sum over r <= s of e log p + (N - e) log(1 - p), p = e / N; batched over leading axes."""
    k = e.shape[-1]
    iu = np.triu_indices(k)
    ee, nn = e[..., iu[0], iu[1]], n_pairs[..., iu[0], iu[1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(nn > 0, ee / np.where(nn > 0, nn, 1.0), 0.0)
    return np.asarray((_xlogy(ee, p) + _xlogy(nn - ee, 1.0 - p)).sum(axis=-1), dtype=np.float64)


def _class_ll(sizes: FloatArray, n: int) -> FloatArray:
    return np.asarray(_xlogy(sizes, sizes / n).sum(axis=-1), dtype=np.float64)


def block_counts(a: sp.csr_array, labels: IntArray, k: int) -> tuple[FloatArray, FloatArray]:
    """(edge counts e_rs with e_rr counted once, block sizes)."""
    z = sp.csr_array((np.ones(labels.size), (np.arange(labels.size), labels)), shape=(labels.size, k))
    m = (z.T @ a @ z).toarray()
    e = m.copy()
    np.fill_diagonal(e, np.diag(m) / 2)
    return e, np.bincount(labels, minlength=k).astype(np.float64)


def loglik(a: sp.csr_array, labels: IntArray, k: int) -> float:
    """Classification log-likelihood L of the labels (module docstring)."""
    e, sizes = block_counts(a, labels, k)
    return float(_edge_ll(e, _pairs(sizes)) + _class_ll(sizes, labels.size))


def icl_penalty(k: int, n: int) -> float:
    return k * (k + 1) / 4 * math.log(n * (n - 1) / 2) + (k - 1) / 2 * math.log(n)


def refine(a: sp.csr_array, labels: IntArray, k: int, max_sweeps: int = MAX_SWEEPS) -> tuple[IntArray, float]:
    """Greedy single-node moves that raise L, in node order, until a sweep moves none."""
    labels = labels.copy()
    n = labels.size
    e, sizes = block_counts(a, labels, k)
    indptr, indices = a.indptr, a.indices
    cand = np.arange(k)
    for _ in range(max_sweeps):
        moved = 0
        for i in range(n):
            r = int(labels[i])
            if sizes[r] <= 1:
                continue
            c = np.bincount(labels[indices[indptr[i]:indptr[i + 1]]], minlength=k).astype(np.float64)
            # remove i from r
            e0 = e.copy()
            e0[r, :] -= c
            e0[:, r] -= c
            e0[r, r] += c[r]  # the diagonal was reduced twice; e_rr loses c_r once
            s0 = sizes.copy()
            s0[r] -= 1
            # add i to each candidate block s
            add = np.zeros((k, k, k))
            add[cand, cand, :] = c
            add[cand, :, cand] = c
            ee = e0[None] + add  # the diagonal entry add[s, s, s] is assigned once: e_ss gains c_s
            ss = np.repeat(s0[None], k, axis=0)
            ss[cand, cand] += 1
            ll = _edge_ll(ee, _pairs(ss)) + _class_ll(ss, n)
            best = int(np.argmax(ll))
            if best != r and ll[best] > ll[r] + 1e-9:
                labels[i], e, sizes = best, ee[best], ss[best]
                moved += 1
        if moved == 0:
            break
    return labels, float(_edge_ll(e, _pairs(sizes)) + _class_ll(sizes, n))


def _embedding(a: sp.csr_array, k: int) -> FloatArray:
    n = a.shape[0]
    if n <= 400:
        vals, vecs = np.linalg.eigh(a.toarray().astype(np.float64))
    else:
        vals, vecs = spla.eigsh(a.astype(np.float64), k=min(k, n - 2), which="LM", v0=np.ones(n) / math.sqrt(n),
                                tol=1e-10)
    order = np.argsort(-np.abs(vals))[:k]
    x = vecs[:, order]
    # fix each eigenvector's sign so the result does not depend on the solver
    signs = np.sign(x[np.argmax(np.abs(x), axis=0), np.arange(x.shape[1])])
    return np.asarray(x * np.where(signs == 0, 1.0, signs), dtype=np.float64)


def fit_k(a: sp.csr_array, k: int, seed: int, n_init: int = N_INIT) -> tuple[IntArray, float]:
    """Best labels found for K blocks: seeded k-means starts on the spectral embedding, refined."""
    n = a.shape[0]
    if k == 1:
        lab = np.zeros(n, dtype=np.int64)
        return lab, loglik(a, lab, 1)
    x = _embedding(a, k)
    best: tuple[IntArray, float] | None = None
    for j, s in enumerate(np.random.SeedSequence([seed, k]).generate_state(n_init)):
        _, raw = kmeans2(x, k, minit="++", seed=np.random.default_rng(int(s)), iter=50)
        lab = np.asarray(raw, dtype=np.int64)
        # make sure every block is used: give an empty block one node of the largest block
        counts = np.bincount(lab, minlength=k)
        for b in np.flatnonzero(counts == 0):
            big = int(np.argmax(np.bincount(lab, minlength=k)))
            members = np.flatnonzero(lab == big)
            lab[members[j % members.size]] = b
        lab, ll = refine(a, lab, k)
        if best is None or ll > best[1] + 1e-9:
            best = (lab, ll)
    assert best is not None
    return best


def fit(a: sp.csr_array, *, seed: int = 0, k_max: int = K_MAX, k_min: int = 1, n_init: int = N_INIT) -> SBMFit:
    """Fit the SBM, choosing K in ``[k_min, k_max]`` by ICL (``k_min == k_max`` fixes K)."""
    a = sp.csr_array(a).astype(np.float64)
    n = a.shape[0]
    if n < 4:
        raise ValueError("an SBM fit needs at least 4 nodes")
    k_max = max(1, min(k_max, n // 2))
    k_min = max(1, min(k_min, k_max))
    ks = list(range(k_min, k_max + 1))
    icl: dict[int, float] = {}
    found: dict[int, tuple[IntArray, float]] = {}
    falls = 0
    for kk in ks:
        found[kk] = fit_k(a, kk, seed, n_init)
        icl[kk] = found[kk][1] - icl_penalty(kk, n)
        if kk > k_min and icl[kk] < icl[kk - 1]:
            falls += 1
            if falls >= 2:
                break
        else:
            falls = 0
    k_best = max(icl, key=lambda q: (icl[q], -q))
    lab, ll = found[k_best]
    lab = canonical(lab)
    e, sizes = block_counts(a, lab, k_best)
    pairs = _pairs(sizes)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(pairs > 0, e / np.where(pairs > 0, pairs, 1.0), 0.0)
    return SBMFit(k=k_best, labels=lab, sizes=[int(x) for x in sizes], p=p, loglik=ll, icl=icl[k_best],
                  icl_by_k=icl)


def canonical(labels: IntArray) -> IntArray:
    """Relabel blocks in order of first appearance (node 0's block is 0)."""
    _, first = np.unique(labels, return_index=True)
    order = np.argsort(first)
    remap = np.empty(order.size, dtype=np.int64)
    remap[np.unique(labels)[order]] = np.arange(order.size)
    return np.asarray(remap[np.searchsorted(np.unique(labels), labels)], dtype=np.int64)


def match(true: IntArray, found: IntArray) -> tuple[float, IntArray]:
    """Share of nodes whose block agrees after the best matching, and found-block -> true-block map."""
    kt, kf = int(true.max()) + 1, int(found.max()) + 1
    conf = np.zeros((kf, kt))
    np.add.at(conf, (found, true), 1)
    rows, cols = linear_sum_assignment(-conf)
    mapping = np.full(kf, -1, dtype=np.int64)
    mapping[rows] = cols
    return float(conf[rows, cols].sum() / true.size), mapping
