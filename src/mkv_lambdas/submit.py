"""POST /jobs — validate, persist (PENDING) and enqueue a TTS / enroll job."""

from __future__ import annotations

import os
import time
from decimal import Decimal
from functools import lru_cache
from typing import Any

import boto3

from mkv_common.envelope import error_response, ok_response
from mkv_common.schema import JobMessage, ValidationError, new_job_id, parse_job_request
from mkv_lambdas._common import JOB_TTL_S, BadRequest, caller_arn, logger, parse_json_body


@lru_cache(maxsize=1)
def _clients() -> tuple[Any, Any]:
    table = boto3.resource("dynamodb").Table(os.environ["TABLE_NAME"])
    return table, boto3.client("sqs")


def handler(event: dict[str, Any], _context: Any) -> dict[str, Any]:
    try:
        request = parse_job_request(parse_json_body(event))
    except BadRequest as exc:
        return error_response(str(exc), exc.status)
    except ValidationError as exc:
        return error_response(str(exc), 400)

    table, sqs = _clients()
    now = time.time()
    message = JobMessage(job_id=new_job_id(), request=request, submitted_at=now)
    table.put_item(
        Item={
            "job_id": message.job_id,
            "job_type": request.type,
            "status": "PENDING",
            "request_json": message.to_json(),
            "caller": caller_arn(event),
            "created_at": Decimal(str(now)),
            "updated_at": Decimal(str(now)),
            "ttl": int(now) + JOB_TTL_S,
        },
        ConditionExpression="attribute_not_exists(job_id)",
    )
    try:
        sqs.send_message(QueueUrl=os.environ["QUEUE_URL"], MessageBody=message.to_json())
    except Exception:  # noqa: BLE001 - surface any enqueue failure to the caller
        logger.exception("enqueue failed job_id=%s", message.job_id)
        table.update_item(
            Key={"job_id": message.job_id},
            UpdateExpression="SET #s = :f, #e = :e",
            ExpressionAttributeNames={"#s": "status", "#e": "error"},
            ExpressionAttributeValues={":f": "FAILED", ":e": "enqueue failed"},
        )
        return error_response("job could not be queued, please retry", 503)

    logger.info("queued job_id=%s type=%s", message.job_id, request.type)
    return ok_response({"job_id": message.job_id, "status": "PENDING"}, status=202)
