"""HTTP and WebSocket service (needs the ``api`` extra)."""

from .app import create_app

__all__ = ["create_app"]
