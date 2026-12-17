import base64
import json
import time
from decimal import Decimal

import pytest

from mkv_common.schema import JobMessage
from mkv_common.tokens import generate_download_token
from mkv_lambdas import download, status, submit

CALLER = "arn:aws:sts::123456789012:assumed-role/dev/me"


def _event(body=None, path=None, b64=False):
    raw = json.dumps(body, ensure_ascii=False) if not isinstance(body, str) else body
    if b64 and raw is not None:
        raw = base64.b64encode(raw.encode()).decode()
    return {
        "body": raw,
        "isBase64Encoded": b64,
        "pathParameters": path or {},
        "requestContext": {"authorizer": {"iam": {"userArn": CALLER}}},
    }


def _body(resp):
    return json.loads(resp["body"])


@pytest.fixture(autouse=True)
def _reset_clients():
    for mod in (submit, status, download):
        mod._clients.cache_clear()
    yield


class TestSubmit:
    def test_accepts_tts_job_and_enqueues(self, aws):
        resp = submit.handler(_event({"type": "tts", "text": "你好 Lambda", "voice_id": "me"}), None)
        assert resp["statusCode"] == 202
        job_id = _body(resp)["data"]["job_id"]

        item = aws["table"].get_item(Key={"job_id": job_id})["Item"]
        assert item["status"] == "PENDING" and item["job_type"] == "tts"
        assert item["caller"] == CALLER
        assert int(item["ttl"]) > time.time()

        msgs = aws["sqs"].receive_message(QueueUrl=aws["queue_url"])["Messages"]
        msg = JobMessage.from_json(msgs[0]["Body"])
        assert msg.job_id == job_id and msg.request.params.text == "你好 Lambda"

    def test_base64_body(self, aws):
        resp = submit.handler(_event({"type": "tts", "text": "hi"}, b64=True), None)
        assert resp["statusCode"] == 202

    @pytest.mark.parametrize(
        "body",
        [None, "{not json", {"type": "tts"}, {"type": "tts", "text": "hi", "cfg_value": 9}],
    )
    def test_rejects_invalid(self, aws, body):
        resp = submit.handler(_event(body), None)
        assert resp["statusCode"] == 400
        assert _body(resp)["success"] is False
        assert "Messages" not in aws["sqs"].receive_message(QueueUrl=aws["queue_url"])

    def test_rejects_oversized_body(self, aws):
        resp = submit.handler(_event({"type": "tts", "text": "x" * 20000}), None)
        assert resp["statusCode"] == 413

    def test_marks_failed_when_enqueue_fails(self, aws, monkeypatch):
        table, _sqs = submit._clients()

        class Boom:
            def send_message(self, **_):
                raise RuntimeError("sqs down")

        monkeypatch.setattr(submit, "_clients", lambda: (table, Boom()))
        resp = submit.handler(_event({"type": "tts", "text": "hi"}), None)
        assert resp["statusCode"] == 503
        items = aws["table"].scan()["Items"]
        assert items[0]["status"] == "FAILED"


class TestStatus:
    def test_returns_public_fields_only(self, aws):
        aws["table"].put_item(
            Item={
                "job_id": "a" * 32,
                "job_type": "tts",
                "status": "DONE",
                "created_at": Decimal("1700000000.5"),
                "timings": {"total_s": Decimal("12.3")},
                "result_key": "outputs/" + "a" * 32 + ".wav",
                "dl_token_hash": "secret",
                "caller": CALLER,
            }
        )
        resp = status.handler(_event(path={"job_id": "a" * 32}), None)
        data = _body(resp)["data"]
        assert resp["statusCode"] == 200
        assert data["status"] == "DONE" and data["timings"]["total_s"] == 12.3
        assert "dl_token_hash" not in data and "caller" not in data

    def test_not_found(self, aws):
        assert status.handler(_event(path={"job_id": "b" * 32}), None)["statusCode"] == 404

    def test_bad_id(self, aws):
        assert status.handler(_event(path={"job_id": "../x"}), None)["statusCode"] == 400


class TestDownload:
    def _seed(self, aws, *, status_="DONE", expires_in=3600):
        token, digest = generate_download_token()
        key = "outputs/" + "c" * 32 + ".wav"
        aws["s3"].put_object(Bucket=aws["BUCKET_NAME"], Key=key, Body=b"RIFF")
        aws["table"].put_item(
            Item={
                "job_id": "c" * 32,
                "status": status_,
                "result_key": key,
                "dl_token_hash": digest,
                "dl_expires_at": Decimal(int(time.time()) + expires_in),
            }
        )
        return token

    def test_valid_token_redirects_to_presigned_url(self, aws):
        token = self._seed(aws)
        resp = download.handler(_event(path={"job_id": "c" * 32, "token": token}), None)
        assert resp["statusCode"] == 302
        loc = resp["headers"]["Location"]
        assert aws["BUCKET_NAME"] in loc and "X-Amz-Expires=300" in loc
        # opt-in region: the URL host must be the regional endpoint matching the SigV4 credential scope,
        # otherwise S3 answers "the region 'ap-southeast-5' is wrong; expecting 'us-east-1'".
        host = loc.split("/")[2]
        assert host == f"{aws['BUCKET_NAME']}.s3.ap-southeast-5.amazonaws.com"
        assert "ap-southeast-5%2Fs3%2Faws4_request" in loc

    @pytest.mark.parametrize("token", ["wrong" * 9 + "abcdefgh", "short", ""])
    def test_bad_token_is_404(self, aws, token):
        self._seed(aws)
        resp = download.handler(_event(path={"job_id": "c" * 32, "token": token}), None)
        assert resp["statusCode"] == 404

    def test_expired_token_is_404(self, aws):
        token = self._seed(aws, expires_in=-1)
        assert download.handler(_event(path={"job_id": "c" * 32, "token": token}), None)["statusCode"] == 404

    def test_not_done_is_404(self, aws):
        token = self._seed(aws, status_="RUNNING")
        assert download.handler(_event(path={"job_id": "c" * 32, "token": token}), None)["statusCode"] == 404

    def test_dynamodb_error_is_uniform_404(self, aws, monkeypatch):
        class BrokenTable:
            def get_item(self, **_):
                raise RuntimeError("ProvisionedThroughputExceededException")

        monkeypatch.setattr(download, "_clients", lambda: (BrokenTable(), None))
        token, _ = generate_download_token()
        assert download.handler(_event(path={"job_id": "c" * 32, "token": token}), None)["statusCode"] == 404

    def test_result_key_outside_outputs_is_404(self, aws):
        token = self._seed(aws)
        aws["table"].update_item(
            Key={"job_id": "c" * 32},
            UpdateExpression="SET result_key = :k",
            ExpressionAttributeValues={":k": "voices/me/prompt.wav"},
        )
        assert download.handler(_event(path={"job_id": "c" * 32, "token": token}), None)["statusCode"] == 404

    def test_unknown_job_is_404(self, aws):
        token, _ = generate_download_token()
        assert download.handler(_event(path={"job_id": "d" * 32, "token": token}), None)["statusCode"] == 404
