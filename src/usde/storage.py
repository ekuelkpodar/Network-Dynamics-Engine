"""Where USDE keeps its files, and how it writes them.

The data root is ``$USDE_DATA_DIR`` if set, else ``$UNDE_DATA_DIR/usde``, else
``~/.unde/usde``. Every write goes to a temporary file in the same directory and is
then renamed into place, so a crash never leaves a half-written file behind.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel

#: identifiers of datasets, experiments and candidates: short, no path separators
ID_PATTERN = re.compile(r"^[a-z][a-z0-9-]{2,63}$")
#: a full or abbreviated SHA-256 hex digest
VERSION_PATTERN = re.compile(r"^[0-9a-f]{6,64}$")


def data_root(override: str | os.PathLike[str] | None = None) -> Path:
    """The USDE data directory (created if missing)."""
    if override is not None:
        root = Path(override)
    elif os.environ.get("USDE_DATA_DIR"):
        root = Path(os.environ["USDE_DATA_DIR"])
    elif os.environ.get("UNDE_DATA_DIR"):
        root = Path(os.environ["UNDE_DATA_DIR"]) / "usde"
    else:
        root = Path.home() / ".unde" / "usde"
    root.mkdir(parents=True, exist_ok=True)
    return root


def check_id(value: str, what: str = "identifier") -> str:
    """Return ``value`` if it is a valid identifier, else raise ``ValueError``."""
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ValueError(f"invalid {what}: {value!r} (lower-case letters, digits and '-', 3 to 64 characters)")
    return value


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically (write a temporary file, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def dumps(obj: BaseModel | dict[str, Any] | list[Any]) -> bytes:
    """Serialise a record (or plain JSON data) to UTF-8 JSON bytes, deterministically."""
    data: Any = obj.model_dump(mode="json") if isinstance(obj, BaseModel) else obj
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def atomic_write_json(path: Path, obj: BaseModel | dict[str, Any] | list[Any]) -> str:
    """Write a record as JSON atomically; return the SHA-256 of the bytes written."""
    data = dumps(obj)
    atomic_write_bytes(path, data)
    return sha256_bytes(data)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
