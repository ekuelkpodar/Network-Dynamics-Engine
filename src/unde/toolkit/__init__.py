"""Expansion toolkit: reusable, independently derived capabilities and benchmarks.

Nothing in this package is a registered model. The modules implement the work packages of
``docs/EXPANSION.md`` (A2-A4, B1-B3, C1-C3, C6 and the two-hub freight experiment), each with
an analytic or exhaustive oracle in ``tests/toolkit``. They never change the registry or the
verification status of a PM model. Examples that share a topic with a Wolfram Example
Repository entry are *independently specified* synthetic benchmarks; the crosswalk in
``data/expansion/wolfram_crosswalk.csv`` records how far each correspondence is resolved.
"""

from .result import ToolResult, digest

__all__ = ["ToolResult", "digest"]
