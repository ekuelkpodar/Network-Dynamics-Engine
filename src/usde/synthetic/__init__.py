"""Synthetic datasets with known answers (ground truth kept apart from the data)."""

from .generator import GraphRecipe, Manifest, SyntheticSpec, generate, manifest_dir, read_manifest

__all__ = ["GraphRecipe", "Manifest", "SyntheticSpec", "generate", "manifest_dir", "read_manifest"]
