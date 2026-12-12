"""Temporal substrate: a time-ordered list of contacts.

A contact ``(u, v, t)`` means the edge u-v (or u -> v when directed) is present
at time ``t``.  The class offers the two operations dynamics need from it:
the static graph of a time window, and time-respecting reachability.

No registry model is verified on this substrate yet (see docs/STATUS.md); the
operations themselves are tested against brute force.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from .static import GraphSpec, StaticGraph


@dataclass(frozen=True, eq=False)
class TemporalGraph:
    """Contacts sorted by time (ties keep their input order)."""

    n_nodes: int
    src: NDArray[np.int64]
    dst: NDArray[np.int64]
    time: NDArray[np.float64]
    directed: bool = False
    spec: GraphSpec | None = None

    kind: ClassVar[str] = "temporal"

    @classmethod
    def from_contacts(cls, n_nodes: int, src: Any, dst: Any, time: Any, *, directed: bool = False,
                      spec: GraphSpec | None = None) -> TemporalGraph:
        s = np.asarray(src, np.int64).ravel()
        d = np.asarray(dst, np.int64).ravel()
        t = np.asarray(time, np.float64).ravel()
        if not (s.shape == d.shape == t.shape):
            raise ValueError("src, dst and time must have the same length")
        if s.size and (min(s.min(), d.min()) < 0 or max(s.max(), d.max()) >= n_nodes):
            raise ValueError("contact endpoint outside [0, n_nodes)")
        if not np.all(np.isfinite(t)):
            raise ValueError("contact times must be finite")
        keep = s != d
        order = np.argsort(t[keep], kind="stable")
        return cls(n_nodes, s[keep][order], d[keep][order], t[keep][order], directed, spec)

    @property
    def n_contacts(self) -> int:
        return int(self.time.size)

    @property
    def n_edges(self) -> int:
        """Number of distinct edges over the whole period."""
        return self.window().n_edges

    @property
    def span(self) -> tuple[float, float]:
        if not self.time.size:
            return (0.0, 0.0)
        return float(self.time[0]), float(self.time[-1])

    def window(self, start: float = -np.inf, end: float = np.inf, *, weighted: bool = False) -> StaticGraph:
        """The static graph of all contacts with ``start <= t < end``.

        With ``weighted`` each edge carries its number of contacts in the window.
        """
        lo = int(np.searchsorted(self.time, start, side="left"))
        hi = int(np.searchsorted(self.time, end, side="left"))
        w = np.ones(hi - lo) if weighted else None
        return StaticGraph.from_edges(self.n_nodes, self.src[lo:hi], self.dst[lo:hi], w,
                                      directed=self.directed)

    def earliest_arrival(self, source: int, start: float = -np.inf) -> NDArray[np.float64]:
        """Earliest time each node can be reached from ``source`` along a
        time-respecting path (contact times non-decreasing along the path, all
        at or after ``start``).  The source has arrival time ``start``;
        unreachable nodes have ``inf``.

        Contacts at the same instant may be chained in either order, so the
        pass over each group of simultaneous contacts is repeated until
        nothing changes.
        """
        if not 0 <= source < self.n_nodes:
            raise ValueError("source outside the graph")
        arrive = np.full(self.n_nodes, np.inf)
        arrive[source] = start
        i, m = int(np.searchsorted(self.time, start, side="left")), self.n_contacts
        while i < m:
            j = i
            while j < m and self.time[j] == self.time[i]:
                j += 1
            t = self.time[i]
            changed = True
            while changed:
                changed = False
                for k in range(i, j):
                    u, v = int(self.src[k]), int(self.dst[k])
                    if arrive[u] <= t < arrive[v]:
                        arrive[v] = t
                        changed = True
                    if not self.directed and arrive[v] <= t < arrive[u]:
                        arrive[u] = t
                        changed = True
            i = j
        return arrive

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(str((self.n_nodes, self.directed)).encode())
        for a in (self.src, self.dst, self.time):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()[:16]

    def __repr__(self) -> str:
        lo, hi = self.span
        return f"TemporalGraph({self.n_nodes} nodes, {self.n_contacts} contacts, t in [{lo:g}, {hi:g}])"
