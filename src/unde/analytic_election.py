"""Results for the word-of-mouth election model (PM-447; Fortunato and
Castellano, Phys. Rev. Lett. 99 (2007) 138701)."""

from __future__ import annotations

import math

__all__ = ["ELECTION_MU", "ELECTION_SIGMA2", "election_lognormal_sf"]

#: the lognormal fit of Eq. 2 to the universal curve (fitted on the Polish data)
ELECTION_MU = -0.54
ELECTION_SIGMA2 = 1.08


def election_lognormal_sf(x: float, mu: float = ELECTION_MU, sigma2: float = ELECTION_SIGMA2) -> float:
    """Share of candidates with vQ/N above ``x`` under the lognormal of Eq. 2; sigma^2 =
    -2 mu makes the mean of vQ/N exactly 1."""
    return 0.5 * math.erfc((math.log(x) - mu) / math.sqrt(2.0 * sigma2))
