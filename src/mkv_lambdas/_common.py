"""Helpers shared by the API Lambda handlers."""

from __future__ import annotations

import base64
import binascii
import json
import logging
from decimal import Decimal
from typing import Any

logger = logging.getLogger("mkv")
logger.setLevel(logging.INFO)

MAX_BODY_BYTES = 16 * 1024
JOB_TTL_S = 30 * 24 * 3600


class BadRequest(ValueError):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def parse_json_body(event: dict[str, Any]) -> Any:
    raw = event.get("body")
    if raw is None:
        raise BadRequest("request body is required")
    if event.get("isBase64Encoded"):
        try:
            raw = base64.b64decode(raw, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError) as exc:
            raise BadRequest("request body is not valid base64/UTF-8") from exc
    if len(raw.encode("utf-8")) > MAX_BODY_BYTES:
        raise BadRequest("request body too large", status=413)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BadRequest("request body must be valid JSON") from exc


def path_param(event: dict[str, Any], name: str) -> str | None:
    value = (event.get("pathParameters") or {}).get(name)
    return value if isinstance(value, str) else None


def caller_arn(event: dict[str, Any]) -> str:
    iam = ((event.get("requestContext") or {}).get("authorizer") or {}).get("iam") or {}
    return str(iam.get("userArn") or "unknown")


def to_jsonable(value: Any) -> Any:
    """Convert DynamoDB Decimals (recursively) into int/float."""
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    return value
