"""Why a registry model has not been started.

Every row that is neither implemented nor blocked gets a reason made of three
parts: what is known about access to its source, any engine-fit finding from
``docs/REGISTRY_ISSUES.md`` section 4, and where it stood in the build order.
Nothing here says a model *cannot* be built; it says what stands between the
row and an implementation under the project's rule that a model is built from
a source that was actually read.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

ACCESS_FILE = Path(__file__).parent / "registry" / "data" / "source_access.json"

#: REGISTRY_ISSUES 4.1: a solver from one engine has to run inside another engine's loop
NEEDS_COMPOSITION = {"PM-081", "PM-101", "PM-127", "PM-128", "PM-130", "PM-188", "PM-249"}

#: REGISTRY_ISSUES 4.2: fits its engine only under a broader reading of the engine's name
BROADER_READING: dict[str, str] = {
    **dict.fromkeys(("PM-132", "PM-230", "PM-231", "PM-257", "PM-291", "PM-313", "PM-314", "PM-320"),
                    "continuous node state on the discrete-state engine"),
    **dict.fromkeys(("PM-154", "PM-168", "PM-233", "PM-246", "PM-247", "PM-286", "PM-321", "PM-322"),
                    "a walker or particle, not node states, on the discrete-state engine"),
    **dict.fromkeys(("PM-295", "PM-299", "PM-301", "PM-302", "PM-303"),
                    "structured per-node state on the discrete-state engine"),
    "PM-248": "max-plus algebra on the linear engine",
    "PM-300": "min-plus algebra on the linear engine",
    "PM-148": "complex amplitudes on the linear engine",
    "PM-276": "a firing threshold on the linear engine",
    "PM-290": "a gradient step on the linear engine",
    "PM-167": "a state space of directed edges on the linear engine",
    **dict.fromkeys(("PM-062", "PM-071", "PM-121"),
                    "deterministic hybrid dynamics on the point-process engine"),
}

#: REGISTRY_ISSUES 4.3: the engine assignment itself is questioned
ASSIGNMENT_QUESTIONED = {"PM-145", "PM-159", "PM-164", "PM-195", "PM-253", "PM-259"}

_OPEN = {"green": "in a repository", "gold": "at the publisher (open-access journal)",
         "diamond": "at the publisher (open-access journal)", "hybrid": "at the publisher (open article)",
         "bronze": "at the publisher (free to read)"}
_VERSION = {"submittedVersion": "a preprint", "acceptedVersion": "the accepted manuscript",
            "publishedVersion": "the published version"}


@cache
def _access() -> dict[str, Any]:
    if not ACCESS_FILE.exists():
        return {"dois": {}, "retrieved": ""}
    data: dict[str, Any] = json.loads(ACCESS_FILE.read_text())
    return data


def source_access(source: str | None) -> tuple[str, str]:
    """(class, sentence) for a registry source link.

    Classes: ``open`` (an open copy is listed), ``closed`` (none listed),
    ``unknown`` (no DOI, or the DOI is not in the lookup).
    """
    s = (source or "").strip()
    if not s:
        return "unknown", "The registry row names no source."
    if "doi.org/" not in s:
        return "unknown", "The registry source is not a DOI; access was not checked."
    doi = s.split("doi.org/", 1)[1].lower()
    if doi.startswith("10.48550/arxiv."):
        return "open", "The source is an arXiv paper (open)."
    rec = _access()["dois"].get(doi)
    if rec is None:
        return "unknown", "The source's DOI was not found in the access lookup."
    if rec["is_oa"]:
        where = _OPEN.get(rec["oa_status"], "online")
        version = _VERSION.get(rec.get("version") or "", "a copy")
        return "open", f"An open copy is listed {where} ({version}); it has not been read yet."
    return "closed", ("No open copy of the source is listed: unless one is found, building it "
                      "needs the paper from the owner or an approved substitute.")


def reason(row_id: str, engine: str, source: str | None, engine_has_models: bool) -> str:
    """One or two sentences on why a row is not started."""
    parts = [source_access(source)[1]]
    if row_id in NEEDS_COMPOSITION:
        parts.append("Needs a solver from a second engine inside its loop.")
    if row_id in BROADER_READING:
        parts.append(f"Engine fit: needs {BROADER_READING[row_id]}.")
    if row_id in ASSIGNMENT_QUESTIONED:
        parts.append("Its engine assignment is questioned (REGISTRY_ISSUES 4.3) and awaits review.")
    if not engine_has_models:
        parts.append(f"Engine {engine} has no verified model yet.")
    return " ".join(parts)
