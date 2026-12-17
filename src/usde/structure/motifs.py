"""Subgraph counts against a degree-preserving null: Z-scores and significance profiles.

Counts are of **induced** subgraphs on 3 or 4 nodes, connected classes only:

* directed graphs: the 13 connected triad classes of the triad census (Holland–Leinhardt
  MAN labels), from igraph's ``triad_census``;
* undirected graphs: open triads and triangles (exact, from degrees and triangle counts),
  and the 6 connected 4-node graphlets (igraph ``motifs_randesu``), the latter only within
  a work budget, because their count grows with the third moment of the degree.

The null model is degree-preserving rewiring (igraph ``rewire``, ``swaps_per_edge * m``
swaps keeping the graph simple; in- and out-degrees for directed graphs), seeded. The
significance profile is the vector of Z-scores divided by its Euclidean norm (Milo et al.,
"Superfamilies of evolved and designed networks", Science 303, 2004). The same rewired
graphs give the null of the rich-club coefficient (Colizza, Flammini, Serrano, Vespignani,
Nature Physics 2, 2006).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..schemas import SignificanceProfile
from ._graph import seeded_igraph

FloatArray = NDArray[np.float64]

#: the 16 triad classes in igraph's triad_census order; the first three are not connected
TRIAD_LABELS = ("003", "012", "102", "021D", "021U", "021C", "111D", "111U", "030T", "030C",
                "201", "120D", "120U", "120C", "210", "300")
CONNECTED_TRIADS = TRIAD_LABELS[3:]
UNDIRECTED_3 = ("open triad", "triangle")
#: igraph isoclass index of each connected 4-node graphlet, with its name
UNDIRECTED_4: tuple[tuple[int, str], ...] = (
    (4, "3-star"), (6, "path"), (7, "tailed triangle"), (8, "4-cycle"), (9, "diamond"), (10, "4-clique"))
#: degree percentiles at which the rich-club coefficient is reported
RICH_CLUB_PERCENTILES = (50, 75, 90, 95, 99)


def null_seeds(seed: int, n: int) -> list[int]:
    """Independent integer seeds for ``n`` null samples, derived from ``seed``."""
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(n)]


def rewired(graph: Any, swaps_per_edge: float, seed: int) -> Any:
    """A degree-preserving rewiring of ``graph`` (a copy), seeded."""
    h = graph.copy()
    with seeded_igraph(seed):
        h.rewire(n=round(swaps_per_edge * graph.ecount()), allowed_edge_types="simple")
    return h


def triad_counts(graph: Any) -> FloatArray:
    """Counts of the 13 connected triad classes of a directed graph."""
    tc = list(graph.triad_census())
    return np.asarray(tc[3:], dtype=np.float64)


def undirected3_counts(graph: Any) -> FloatArray:
    """(open triads, triangles) of an undirected simple graph, exactly."""
    deg = np.asarray(graph.degree(), dtype=np.float64)
    wedges = float((deg * (deg - 1) / 2).sum())
    tri = float(len(graph.list_triangles()))
    return np.array([wedges - 3.0 * tri, tri])


def graphlet4_work(graph: Any) -> float:
    """Estimated number of connected 4-node subgraphs visited: stars plus paths through each edge."""
    deg = np.asarray(graph.degree(), dtype=np.float64)
    stars = float((deg * (deg - 1) * (deg - 2) / 6).sum())
    if graph.ecount() == 0:
        return stars
    e = np.asarray(graph.get_edgelist(), dtype=np.int64)
    paths = float(((deg[e[:, 0]] - 1) * (deg[e[:, 1]] - 1)).sum())
    return stars + paths


def undirected4_counts(graph: Any) -> FloatArray:
    """Counts of the 6 connected 4-node graphlets (induced) of an undirected graph."""
    raw = graph.motifs_randesu(size=4)
    return np.asarray([raw[i] for i, _ in UNDIRECTED_4], dtype=np.float64)


def rich_club_phi(graph: Any, ks: Sequence[int]) -> list[float | None]:
    """phi(k) = 2 E_{>k} / (N_{>k} (N_{>k} - 1)) for each k; None when fewer than 2 nodes exceed k."""
    deg = np.asarray(graph.degree(), dtype=np.int64)
    e = np.asarray(graph.get_edgelist(), dtype=np.int64).reshape(-1, 2)
    out: list[float | None] = []
    for k in ks:
        big = deg > k
        nk = int(big.sum())
        if nk < 2:
            out.append(None)
            continue
        ek = int((big[e[:, 0]] & big[e[:, 1]]).sum())
        out.append(2.0 * ek / (nk * (nk - 1)))
    return out


def profile_from(kind: str, classes: Sequence[str], observed: FloatArray, nulls: FloatArray,
                 n_null: int, swaps_per_edge: float, seed: int) -> SignificanceProfile:
    """Z-scores and the unit-norm significance profile from observed and null counts."""
    mean = nulls.mean(axis=0)
    sd = nulls.std(axis=0, ddof=1) if n_null > 1 else np.zeros_like(mean)
    z: list[float | None] = [None if s <= 0 else float((o - m) / s) for o, m, s in zip(observed, mean, sd, strict=True)]
    defined = [v for v in z if v is not None]
    norm = math.sqrt(sum(v * v for v in defined))
    sp = [None if v is None or norm == 0 else v / norm for v in z]
    return SignificanceProfile(kind=kind,
                               classes=list(classes), counts=observed.tolist(), null_mean=mean.tolist(),
                               null_sd=sd.tolist(), z=z, sp=sp, n_null=n_null,
                               swaps_per_edge=swaps_per_edge, seed=seed)


def rich_club_thresholds(graph: Any) -> dict[str, int]:
    deg = np.asarray(graph.degree(), dtype=np.float64)
    return {f"p{p}": int(np.floor(np.percentile(deg, p))) for p in RICH_CLUB_PERCENTILES}


def null_ensemble(graph: Any, und: Any, *, n_null: int, swaps_per_edge: float, seed: int,
                  with_graphlets4: bool, check: Callable[[int], None] = lambda i: None
                  ) -> tuple[list[SignificanceProfile], dict[str, dict[str, float | None]]]:
    """Significance profiles and the rich-club coefficient from one set of rewired graphs.

    ``graph`` is the graph itself (directed or not); ``und`` its undirected view (the rich club
    is computed on it). ``check(i)`` is called before each null sample (progress, cancellation).
    """
    directed = graph.is_directed()
    thresholds = rich_club_thresholds(und)
    ks = list(thresholds.values())
    phi_obs = rich_club_phi(und, ks)
    obs: dict[str, FloatArray] = {}
    if directed:
        obs["directed-triads"] = triad_counts(graph)
    else:
        obs["undirected-3"] = undirected3_counts(graph)
        if with_graphlets4:
            obs["undirected-4"] = undirected4_counts(graph)
    rows: dict[str, list[FloatArray]] = {k: [] for k in obs}
    phis: list[list[float | None]] = []
    for i, s in enumerate(null_seeds(seed, n_null)):
        check(i)
        h = rewired(graph, swaps_per_edge, s)
        hu = h
        if directed:
            rows["directed-triads"].append(triad_counts(h))
            hu = h.copy()
            hu.to_undirected(mode="collapse")
        else:
            rows["undirected-3"].append(undirected3_counts(h))
            if with_graphlets4:
                rows["undirected-4"].append(undirected4_counts(h))
        phis.append(rich_club_phi(hu, ks))
    classes = {"directed-triads": CONNECTED_TRIADS, "undirected-3": UNDIRECTED_3,
               "undirected-4": tuple(name for _, name in UNDIRECTED_4)}
    profiles = [profile_from(kind, classes[kind], obs[kind], np.asarray(rows[kind]), n_null, swaps_per_edge, seed)
                for kind in obs]
    rich: dict[str, dict[str, float | None]] = {}
    for j, (label, k) in enumerate(thresholds.items()):
        vals = [float(v) for p in phis if (v := p[j]) is not None]
        null_mean = float(np.mean(vals)) if vals else None
        o = phi_obs[j]
        rich[label] = {"k": float(k), "phi": o, "phi_null": null_mean,
                       "rho": (o / null_mean) if (o is not None and null_mean) else None}
    return profiles, rich
