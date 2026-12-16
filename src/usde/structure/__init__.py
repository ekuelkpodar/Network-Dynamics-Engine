"""Structure discovery: the structure fingerprint of a graph (WP-S1).

Nothing here proposes a model or touches UNDE's catalogue; the fingerprint is a set of
tested patterns that later packages compare (see ``docs/USDE_DECISIONS.md``, D-21).
"""

from ..schemas import FINGERPRINT_VERSION, StructureFingerprint
from .fingerprint import compute_fingerprint, ensemble_spread, fingerprint_distance, pattern_vector

__all__ = ["FINGERPRINT_VERSION", "StructureFingerprint", "compute_fingerprint", "ensemble_spread",
           "fingerprint_distance", "pattern_vector"]
