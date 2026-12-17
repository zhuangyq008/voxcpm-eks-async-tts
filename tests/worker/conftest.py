import time
from decimal import Decimal

import pytest

from mkv_common.schema import JobMessage, new_job_id, parse_job_request
from mkv_worker.config import WorkerConfig


@pytest.fixture
def cfg(aws, tmp_path):
    return WorkerConfig(
        queue_url=aws["QUEUE_URL"],
        dlq_url=aws["QUEUE_URL"] + "-dlq",
        table_name=aws["TABLE_NAME"],
        bucket=aws["BUCKET_NAME"],
        topic_arn=aws["TOPIC_ARN"],
        api_base_url="https://api.example.com",
        model_prefix="models/voxcpm2/rev",
        asr_prefix="models/sensevoice/rev",
        model_root=tmp_path / "models",
        idle_timeout_s=0,
        first_message_wait_s=0,
        wait_time_s=0,
        compile_cache_key="compile-cache/l4/test.tar.gz",
    )


@pytest.fixture
def make_job(aws):
    def _make(payload: dict, submitted_at: float | None = None) -> JobMessage:
        msg = JobMessage(job_id=new_job_id(), request=parse_job_request(payload),
                         submitted_at=submitted_at if submitted_at is not None else time.time())
        aws["table"].put_item(Item={"job_id": msg.job_id, "status": "PENDING", "job_type": msg.request.type,
                                    "created_at": Decimal(str(msg.submitted_at))})
        return msg

    return _make
