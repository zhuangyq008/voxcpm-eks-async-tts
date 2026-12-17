"""SigV4-signed client for the make-your-voice HTTP API (IAM auth)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest


class ApiError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


class ApiClient:
    def __init__(self, base_url: str, region: str, credentials: Any, opener: Any = urllib.request.urlopen) -> None:
        if not base_url.startswith("https://"):
            raise ValueError("API URL must be https")
        self._base, self._region, self._creds, self._open = base_url.rstrip("/"), region, credentials, opener

    def submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "/jobs", payload)

    def status(self, job_id: str) -> dict[str, Any]:
        return self._call("GET", f"/jobs/{job_id}")

    def _call(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = self._base + path
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if body else {}
        aws_req = AWSRequest(method=method, url=url, data=body, headers=headers)
        SigV4Auth(self._creds.get_frozen_credentials(), "execute-api", self._region).add_auth(aws_req)
        req = urllib.request.Request(url, data=body, headers=dict(aws_req.headers.items()), method=method)
        try:
            with self._open(req, timeout=30) as resp:
                envelope = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise ApiError(exc.code, _error_message(exc)) from exc
        if not envelope.get("success"):
            raise ApiError(200, envelope.get("error") or "unknown error")
        return envelope["data"]


def _error_message(exc: urllib.error.HTTPError) -> str:
    try:
        data = json.loads(exc.read().decode("utf-8"))
        return data.get("error") or data.get("message") or str(data)
    except Exception:  # noqa: BLE001 - best effort
        return exc.reason or "request failed"
