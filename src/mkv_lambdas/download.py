"""GET /dl/{job_id}/{token} — e-mail link: verify the per-job token, 302 to a short-lived presigned URL.

Every failure returns the same 404 so the endpoint does not leak job existence.
"""

from __future__ import annotations

import os
import time
from functools import lru_cache
from typing import Any

import boto3
from botocore.config import Config

from mkv_common.envelope import error_response, redirect_response
from mkv_common.schema import JOB_ID_RE
from mkv_common.tokens import verify_token
from mkv_lambdas._common import logger, path_param

PRESIGN_TTL_S = 300
OUTPUT_PREFIX = "outputs/"


@lru_cache(maxsize=1)
def _clients() -> tuple[Any, Any]:
    table = boto3.resource("dynamodb").Table(os.environ["TABLE_NAME"])
    region = os.environ["AWS_REGION"]
    # Presign against the regional virtual-host endpoint: the default global host routes to us-east-1,
    # which rejects an ap-southeast-5 (opt-in region) credential scope.
    s3 = boto3.client(
        "s3",
        region_name=region,
        endpoint_url=f"https://s3.{region}.amazonaws.com",
        config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}),
    )
    return table, s3


def handler(event: dict[str, Any], _context: Any) -> dict[str, Any]:
    not_found = error_response("not found", 404)
    job_id, token = path_param(event, "job_id"), path_param(event, "token")
    if not job_id or not JOB_ID_RE.fullmatch(job_id):
        return not_found

    table, s3 = _clients()
    try:
        item = table.get_item(Key={"job_id": job_id}).get("Item")
    except Exception:  # noqa: BLE001 - any backend failure must look like every other failure
        logger.exception("job lookup failed job_id=%s", job_id)
        return not_found
    if not item or item.get("status") != "DONE" or not str(item.get("result_key", "")).startswith(OUTPUT_PREFIX):
        return not_found
    if float(item.get("dl_expires_at", 0)) < time.time() or not verify_token(token, item.get("dl_token_hash")):
        logger.warning("rejected download job_id=%s", job_id)
        return not_found

    url = s3.generate_presigned_url(
        "get_object",
        Params={
            "Bucket": os.environ["BUCKET_NAME"],
            "Key": item["result_key"],
            "ResponseContentDisposition": f'attachment; filename="{job_id}.wav"',
        },
        ExpiresIn=PRESIGN_TTL_S,
    )
    return redirect_response(url)
