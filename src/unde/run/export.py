"""Reproduce: export a run's configuration as JSON or as a runnable Python snippet."""

from __future__ import annotations

import json

from .config import RunConfig


def to_json(config: RunConfig) -> str:
    return config.model_dump_json(indent=2)


def to_python(config: RunConfig) -> str:
    """A self-contained script that repeats the run."""
    cfg = json.dumps(config.model_dump(), indent=4)
    cfg = cfg.replace(": null", ": None").replace(": true", ": True").replace(": false", ": False")
    lines = [
        "import unde",
        "",
        f"config = {cfg}",
        "",
    ]
    if config.graph is None:
        lines += [
            "# The graph was supplied directly, so it cannot be rebuilt from the configuration.",
            "# Load it here; rerun() checks it against the stored fingerprint.",
            "graph = ...",
            "result = unde.rerun(config, graph)",
        ]
    else:
        lines += ["result = unde.rerun(config)"]
    lines += ["print(result)", ""]
    return "\n".join(lines)
