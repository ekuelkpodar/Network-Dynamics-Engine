"""Synthetic datasets with known answers (ground truth kept apart from the data)."""

from .generator import (
    GraphRecipe,
    HideRecipe,
    Manifest,
    SyntheticSpec,
    TriangleRecipe,
    generate,
    manifest_dir,
    read_manifest,
)

__all__ = ["GraphRecipe", "HideRecipe", "Manifest", "SyntheticSpec", "TriangleRecipe", "generate", "manifest_dir", "read_manifest"]
