"""Read-only access to the propagation model registry workbook."""

from .loader import Registry, RegistryRow, default_path, load_registry

__all__ = ["Registry", "RegistryRow", "default_path", "load_registry"]
