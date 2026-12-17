"""Consistent API Gateway response envelope: {success, data, error}."""

from __future__ import annotations

import json
from typing import Any

_JSON_HEADERS = {"Content-Type": "application/json", "Cache-Control": "no-store"}


def ok_response(data: Any, status: int = 200) -> dict[str, Any]:
    return _response(status, {"success": True, "data": data, "error": None})


def error_response(message: str, status: int) -> dict[str, Any]:
    return _response(status, {"success": False, "data": None, "error": message})


def redirect_response(location: str) -> dict[str, Any]:
    return {"statusCode": 302, "headers": {"Location": location, "Cache-Control": "no-store"}, "body": ""}


def _response(status: int, body: dict[str, Any]) -> dict[str, Any]:
    return {"statusCode": status, "headers": dict(_JSON_HEADERS), "body": json.dumps(body, ensure_ascii=False)}
