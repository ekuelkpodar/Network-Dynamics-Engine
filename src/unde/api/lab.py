"""``/api/lab``: the expansion toolkit's freight-hub experiment over HTTP.

Runs are small and bounded (``FreightConfig.max_steps``; a 48-hour run at the default step
takes well under a second), so the endpoints answer synchronously instead of going through
the run store. Every response is a toolkit ``ToolResult`` dictionary or a list of rows.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ..toolkit import freight as fr
from ..toolkit.result import ToolResult

router = APIRouter(prefix="/api/lab", tags=["lab"])
#: hard bound on steps for one request (the config's own default is larger)
MAX_API_STEPS = 200_000


class FreightRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    config: dict[str, Any] = Field(default_factory=dict)
    policy: str | None = None
    keep_series: bool = False


class ReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    result: dict[str, Any]


def _config(req: FreightRequest) -> fr.FreightConfig:
    d = dict(req.config)
    if req.policy is not None:
        if req.policy not in fr.POLICIES:
            raise HTTPException(422, f"unknown policy {req.policy!r}; choose from {sorted(fr.POLICIES)}")
        if "transfer" in d:
            raise HTTPException(422, "give either policy or config.transfer, not both")
        d["transfer"] = vars(fr.POLICIES[req.policy])
    d["max_steps"] = min(int(d.get("max_steps", MAX_API_STEPS)), MAX_API_STEPS)
    try:
        return fr.FreightConfig.from_dict(d)
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, f"invalid freight configuration: {exc}") from None


@router.get("/freight/policies")
def policies() -> dict[str, Any]:
    return {name: vars(p) for name, p in fr.POLICIES.items()}


@router.post("/freight")
def run_freight(req: FreightRequest) -> dict[str, Any]:
    try:
        return fr.run(_config(req), keep_series=req.keep_series).to_dict()
    except fr.ConservationError as exc:
        raise HTTPException(422, f"rejected: {exc}") from None


@router.get("/freight/compare")
def compare(capacity2: float = 100.0, dt: float = 0.125) -> list[dict[str, Any]]:
    try:
        fr.FreightConfig(capacity=(100.0, capacity2), dt=dt, max_steps=MAX_API_STEPS)
        return fr.compare_policies(capacity2, dt)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.post("/freight/replay")
def replay(req: ReplayRequest) -> dict[str, Any]:
    try:
        old = ToolResult(**{k: v for k, v in req.result.items() if k != "format_version"})
        new = fr.rerun(old)
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, f"not a replayable freight result: {exc}") from None
    return {"identical": new.to_dict()["values"] == old.values, "input_digest": new.input_digest,
            "result": new.to_dict()}
