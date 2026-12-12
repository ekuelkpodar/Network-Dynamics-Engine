"""Toppling kernels for the Bak-Tang-Wiesenfeld cellular automaton (engine E7).

Source of the rule: Bak, Tang, Wiesenfeld, Phys. Rev. Lett. 59, 381 (1987), the
update printed on p. 382: a site whose integer variable ``z`` exceeds the
critical value ``K`` loses ``quantum`` units (4 on the square lattice) and each
nearest neighbour gains one.  Units sent towards a missing neighbour (beyond the
edge of an open lattice) leave the system: that is how the paper's fixed
boundary, where ``z`` is held at 0, is represented here.

Two kernels do the same relaxation in deliberately different ways:

* :func:`sweep` performs one synchronous update of all unstable sites, as the
  paper prescribes, and is what defines an avalanche's lifetime;
* :func:`relax` empties a stack of unstable sites one site at a time, toppling a
  site as many times as it can in one visit.  It is faster for the long
  relaxation that prepares a pile and reaches the same final configuration,
  because the result of toppling does not depend on the order
  (checked in ``tests/verification/test_e7_sandpile.py``).
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def sweep(z, indptr, indices, threshold, quantum, active, n_active, nxt, stamp, tick, toppled):  # type: ignore[no-untyped-def]
    """One synchronous update: every site listed in ``active[:n_active]`` topples once.

    ``active`` must hold exactly the sites with ``z > threshold``.  Writes the
    sites that are unstable after the update to ``nxt`` and returns
    ``(number of them, units that left the system, sites toppled for the first time)``.
    ``stamp`` is scratch space (``stamp[i] == tick`` marks a site already listed);
    ``toppled[i]`` counts the topplings of site ``i``.
    """
    lost = 0
    fresh = 0
    for a in range(n_active):
        i = active[a]
        z[i] -= quantum
        lo, hi = indptr[i], indptr[i + 1]
        lost += quantum - (hi - lo)
        for j in range(lo, hi):
            z[indices[j]] += 1
        if toppled[i] == 0:
            fresh += 1
        toppled[i] += 1
    m = 0
    for a in range(n_active):
        i = active[a]
        if z[i] > threshold and stamp[i] != tick:
            stamp[i] = tick
            nxt[m] = i
            m += 1
        for j in range(indptr[i], indptr[i + 1]):
            v = indices[j]
            if z[v] > threshold and stamp[v] != tick:
                stamp[v] = tick
                nxt[m] = v
                m += 1
    return m, lost, fresh


@njit(cache=True, nogil=True)
def avalanche(z, indptr, indices, threshold, quantum, site, toppled):  # type: ignore[no-untyped-def]
    """Add one unit at ``site`` and apply synchronous updates until nothing is unstable.

    ``z`` is changed in place and ``toppled`` (zero on entry) receives the number
    of topplings of every site.  Returns ``(sites, topplings, updates, lost)``:
    distinct sites that toppled, topplings in total, number of synchronous
    updates, and units that left the system.
    """
    n = indptr.shape[0] - 1
    active = np.empty(n, np.int64)
    nxt = np.empty(n, np.int64)
    stamp = np.zeros(n, np.int64)
    z[site] += 1
    m = 0
    if z[site] > threshold:
        active[0] = site
        m = 1
    sites = 0
    topplings = 0
    updates = 0
    lost = 0
    while m > 0:
        updates += 1
        topplings += m
        m, gone, fresh = sweep(z, indptr, indices, threshold, quantum, active, m, nxt, stamp,
                               updates, toppled)
        lost += gone
        sites += fresh
        active, nxt = nxt, active
    return sites, topplings, updates, lost


@njit(cache=True, nogil=True)
def relax(z, indptr, indices, threshold, quantum):  # type: ignore[no-untyped-def]
    """Topple until no site exceeds ``threshold``; ``z`` is changed in place.

    Sites are taken from a stack and toppled as often as they can in one visit.
    Returns ``(topplings, lost)``.
    """
    n = indptr.shape[0] - 1
    stack = np.empty(n, np.int64)
    queued = np.zeros(n, np.bool_)
    top = 0
    for i in range(n):
        if z[i] > threshold:
            stack[top] = i
            top += 1
            queued[i] = True
    topplings = 0
    lost = 0
    while top > 0:
        top -= 1
        i = stack[top]
        queued[i] = False
        k = (z[i] - threshold + quantum - 1) // quantum  # topplings until z <= threshold
        if k <= 0:
            continue
        z[i] -= k * quantum
        lo, hi = indptr[i], indptr[i + 1]
        topplings += k
        lost += k * (quantum - (hi - lo))
        for j in range(lo, hi):
            v = indices[j]
            z[v] += k
            if z[v] > threshold and not queued[v]:
                queued[v] = True
                stack[top] = v
                top += 1
    return topplings, lost
