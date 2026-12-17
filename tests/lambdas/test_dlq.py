import time
from decimal import Decimal

import pytest

from mkv_common.schema import JobMessage, new_job_id, parse_job_request
from mkv_lambdas import _common, dlq


@pytest.fixture(autouse=True)
def _reset():
    dlq._clients.cache_clear()
    yield


def _record(body, mid="m1"):
    return {"messageId": mid, "body": body}


def _seed(aws, status="RUNNING"):
    msg = JobMessage(job_id=new_job_id(), request=parse_job_request({"type": "tts", "text": "hi"}),
                     submitted_at=time.time())
    aws["table"].put_item(Item={"job_id": msg.job_id, "status": status, "created_at": Decimal(1)})
    return msg


def test_marks_stuck_job_failed_and_notifies(aws, monkeypatch):
    published = []
    msg = _seed(aws)
    table, _sns = dlq._clients()
    monkeypatch.setattr(dlq, "_clients", lambda: (table, type("S", (), {"publish": lambda s, **k: published.append(k)})()))
    assert dlq.handler({"Records": [_record(msg.to_json())]}, None) == {"batchItemFailures": []}
    item = aws["table"].get_item(Key={"job_id": msg.job_id})["Item"]
    assert item["status"] == "FAILED" and "dead-letter" in item["error"]
    assert published and "任务失败" in published[0]["Message"]


@pytest.mark.parametrize("status", ["DONE", "FAILED"])
def test_terminal_jobs_untouched_and_not_renotified(aws, monkeypatch, status):
    published = []
    msg = _seed(aws, status)
    table, _ = dlq._clients()
    monkeypatch.setattr(dlq, "_clients", lambda: (table, type("S", (), {"publish": lambda s, **k: published.append(k)})()))
    dlq.handler({"Records": [_record(msg.to_json())]}, None)
    assert aws["table"].get_item(Key={"job_id": msg.job_id})["Item"]["status"] == status
    assert published == []


def test_unparseable_message_dropped(aws):
    assert dlq.handler({"Records": [_record("{garbage")]}, None) == {"batchItemFailures": []}


def test_partial_batch_failure_reported(aws, monkeypatch):
    msg = _seed(aws)

    class BrokenTable:
        def update_item(self, **_):
            raise RuntimeError("throttled")

    monkeypatch.setattr(dlq, "_clients", lambda: (BrokenTable(), None))
    resp = dlq.handler({"Records": [_record(msg.to_json(), "bad")]}, None)
    assert resp == {"batchItemFailures": [{"itemIdentifier": "bad"}]}


def test_invalid_base64_body_is_bad_request():
    with pytest.raises(_common.BadRequest):
        _common.parse_json_body({"body": "%%%not-base64", "isBase64Encoded": True})
