"""Results for Schumpeterian creative destruction (PM-571, Thurner, Klimek,
Hanel, New J. Phys. 12, 075029 (2010), read as arXiv:0909.3482v1,
'Schumpeterian economic dynamics as a quantifiable minimum model of
evolution').

* :func:`schumpeter_closure`: without destructive rules and without
  spontaneous events (r- = 0, p = 0) a good is never removed, and the
  dynamics ends in the closure of the starting set: the smallest set
  containing it in which no further good has a productive pair present.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["schumpeter_closure"]


def schumpeter_closure(start: NDArray[np.int64], ptr: NDArray[np.int64], a: NDArray[np.int64],
                       b: NDArray[np.int64]) -> NDArray[np.int64]:
    """The closure of the 0/1 vector ``start`` under the productive rules (CSR)."""
    s = np.asarray(start, np.int64).copy()
    grew = True
    while grew:
        grew = False
        for k in range(s.size):
            if not s[k] and np.any(s[a[ptr[k]:ptr[k + 1]]] * s[b[ptr[k]:ptr[k + 1]]]):
                s[k] = 1
                grew = True
    return s
