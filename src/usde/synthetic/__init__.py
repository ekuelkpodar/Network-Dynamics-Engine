"""Synthetic datasets with known answers (ground truth kept apart from the data)."""

from .generator import (
    GraphRecipe,
    Manifest,
    SyntheticSpec,
    TriangleRecipe,
    generate,
    manifest_dir,
    read_manifest,
)

__all__ = ["GraphRecipe", "Manifest", "SyntheticSpec", "TriangleRecipe", "generate", "manifest_dir", "read_manifest"]
