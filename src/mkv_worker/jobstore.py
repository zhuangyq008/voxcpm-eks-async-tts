"""Job state transitions in DynamoDB.

Every transition is conditional so duplicate SQS deliveries / concurrent runs can never move a job
backwards (e.g. DONE -> FAILED) or overwrite the download token of an e-mail already sent.
"""

from __future__ import annotations

import time
from decimal import Decimal
from typing import Any

from botocore.exceptions import ClientError


def _dec(value: float) -> Decimal:
    return Decimal(str(round(value, 3)))


class JobStore:
    def __init__(self, table: Any) -> None:
        self._table = table

    def get(self, job_id: str) -> dict[str, Any] | None:
        return self._table.get_item(Key={"job_id": job_id}).get("Item")

    def mark_running(self, job_id: str, attempt: int, node: dict[str, str]) -> bool:
        """PENDING|RUNNING -> RUNNING. False when terminal (duplicate delivery) or unknown."""
        return self._update(
            job_id,
            "SET #s = :r, attempt = :a, node = :n, updated_at = :t",
            "attribute_exists(job_id) AND NOT #s IN (:d, :f)",
            {":r": "RUNNING", ":a": attempt, ":n": node, ":d": "DONE", ":f": "FAILED"},
        )

    def mark_done(self, job_id: str, fields: dict[str, Any], timings: dict[str, float]) -> bool:
        """RUNNING -> DONE. False if another run already finished the job."""
        values = {f":{k}": (_dec(v) if isinstance(v, float) else v) for k, v in fields.items()}
        sets = "".join(f", {k} = :{k}" for k in fields)
        return self._update(
            job_id,
            f"SET #s = :done, timings = :tm, updated_at = :t{sets}",
            "#s = :running",
            {":done": "DONE", ":running": "RUNNING", ":tm": _timings(timings), **values},
        )

    def mark_failed(self, job_id: str, error: str, timings: dict[str, float]) -> bool:
        """PENDING|RUNNING -> FAILED. False if already terminal (never overwrites DONE)."""
        return self._update(
            job_id,
            "SET #s = :f, #e = :e, timings = :tm, updated_at = :t",
            "attribute_exists(job_id) AND NOT #s IN (:d, :f)",
            {":f": "FAILED", ":d": "DONE", ":e": error[:500], ":tm": _timings(timings)},
            names={"#e": "error"},
        )

    def _update(self, job_id: str, expr: str, condition: str, values: dict[str, Any],
                names: dict[str, str] | None = None) -> bool:
        try:
            self._table.update_item(
                Key={"job_id": job_id},
                UpdateExpression=expr,
                ConditionExpression=condition,
                ExpressionAttributeNames={"#s": "status", **(names or {})},
                ExpressionAttributeValues={":t": _dec(time.time()), **values},
            )
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "ConditionalCheckFailedException":
                return False
            raise
        return True


def _timings(timings: dict[str, float]) -> dict[str, Decimal]:
    return {k: _dec(v) for k, v in timings.items()}
