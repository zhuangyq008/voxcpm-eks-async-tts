"""SQS DLQ consumer: jobs that SQS redrove (e.g. the worker crashed mid-job 3x) are marked FAILED + e-mailed.

Idempotent with the worker's own give-up path: the conditional update only succeeds for PENDING/RUNNING jobs,
so a job the worker already marked FAILED is not notified twice.
"""

from __future__ import annotations

import os
import time
from decimal import Decimal
from functools import lru_cache
from typing import Any

import boto3
from botocore.exceptions import ClientError

from mkv_common.messages import job_failed
from mkv_common.schema import JobMessage, ValidationError
from mkv_lambdas._common import logger

ERROR_TEXT = "job could not be completed after repeated attempts (moved to dead-letter queue)"


@lru_cache(maxsize=1)
def _clients() -> tuple[Any, Any]:
    return boto3.resource("dynamodb").Table(os.environ["TABLE_NAME"]), boto3.client("sns")


def handler(event: dict[str, Any], _context: Any) -> dict[str, Any]:
    failures = []
    for record in event.get("Records", []):
        try:
            _handle(record)
        except Exception:  # noqa: BLE001 - report per-record so only this record is retried
            logger.exception("failed to process DLQ record %s", record.get("messageId"))
            failures.append({"itemIdentifier": record["messageId"]})
    return {"batchItemFailures": failures}


def _handle(record: dict[str, Any]) -> None:
    try:
        msg = JobMessage.from_json(record["body"])
    except ValidationError:
        logger.warning("dropping unparseable DLQ message %s", record.get("messageId"))
        return
    table, sns = _clients()
    try:
        table.update_item(
            Key={"job_id": msg.job_id},
            UpdateExpression="SET #s = :f, #e = :e, updated_at = :t",
            ConditionExpression="attribute_exists(job_id) AND NOT #s IN (:d, :f)",
            ExpressionAttributeNames={"#s": "status", "#e": "error"},
            ExpressionAttributeValues={":f": "FAILED", ":d": "DONE", ":e": ERROR_TEXT,
                                       ":t": Decimal(str(round(time.time(), 3)))},
        )
    except ClientError as exc:
        if exc.response["Error"]["Code"] == "ConditionalCheckFailedException":
            logger.info("job_id=%s already terminal; nothing to do", msg.job_id)
            return
        raise
    note = job_failed(msg.job_id, msg.request.type, ERROR_TEXT)
    sns.publish(TopicArn=os.environ["TOPIC_ARN"], Subject=note.subject[:100], Message=note.body)
    logger.info("job_id=%s marked FAILED from DLQ", msg.job_id)
