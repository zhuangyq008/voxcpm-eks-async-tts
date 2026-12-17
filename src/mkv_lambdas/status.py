"""GET /jobs/{job_id} — return the public view of a job record."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import boto3

from mkv_common.envelope import error_response, ok_response
from mkv_common.schema import ValidationError, validate_job_id
from mkv_lambdas._common import path_param, to_jsonable

PUBLIC_FIELDS = (
    "job_id",
    "job_type",
    "status",
    "created_at",
    "updated_at",
    "timings",
    "result_key",
    "result_duration_s",
    "transcript",
    "voice_id",
    "error",
    "instance_type",
)


@lru_cache(maxsize=1)
def _clients() -> Any:
    return boto3.resource("dynamodb").Table(os.environ["TABLE_NAME"])


def handler(event: dict[str, Any], _context: Any) -> dict[str, Any]:
    try:
        job_id = validate_job_id(path_param(event, "job_id"))
    except ValidationError as exc:
        return error_response(str(exc), 400)
    item = _clients().get_item(Key={"job_id": job_id}).get("Item")
    if not item:
        return error_response("job not found", 404)
    return ok_response(to_jsonable({k: item[k] for k in PUBLIC_FIELDS if k in item}))
