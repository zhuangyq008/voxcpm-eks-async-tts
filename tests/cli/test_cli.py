import io
import json
import urllib.error

import boto3
import pytest
from click.testing import CliRunner

from mkv_cli import main as cli_main
from mkv_cli import settings as settings_mod
from mkv_cli.api import ApiClient, ApiError

REGION = "ap-southeast-5"


class FakeApi:
    def __init__(self, statuses=None):
        self.submitted = []
        self.statuses = list(statuses or [])

    def submit(self, payload):
        self.submitted.append(payload)
        return {"job_id": "a" * 32, "status": "PENDING"}

    def status(self, job_id):
        return self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]


@pytest.fixture
def ctx(aws, monkeypatch):
    s = settings_mod.Settings(region=REGION, api_url="https://api.example.com", bucket=aws["BUCKET_NAME"])
    api = FakeApi()
    c = cli_main.Ctx(settings=s, api=api, s3=aws["s3"])
    monkeypatch.setattr(cli_main, "_build_ctx", lambda refresh=False: c)
    monkeypatch.setattr(cli_main.time, "sleep", lambda _: None)
    monkeypatch.setattr(cli_main, "POLL_INTERVAL_S", 0)
    return c


def run(*args):
    return CliRunner().invoke(cli_main.cli, list(args), catch_exceptions=False)


class TestSay:
    def test_submits_payload(self, ctx):
        r = run("say", "你好 Lambda", "--voice", "me", "--style", "轻松", "--pause-ms", "500")
        assert r.exit_code == 0 and "queued job" in r.output
        p = ctx.api.submitted[0]
        assert p == {"type": "tts", "text": "你好 Lambda", "voice_id": "me", "style": "轻松", "cfg_value": 2.0,
                     "inference_timesteps": 10, "sentence_pause_ms": 500, "normalize": True}

    def test_from_file(self, ctx, tmp_path):
        f = tmp_path / "t.txt"
        f.write_text("文件内容", encoding="utf-8")
        assert run("say", "-f", str(f)).exit_code == 0
        assert ctx.api.submitted[0]["text"] == "文件内容"

    def test_requires_exactly_one_text_source(self, ctx):
        assert CliRunner().invoke(cli_main.cli, ["say"]).exit_code != 0

    def test_client_side_validation(self, ctx):
        r = CliRunner().invoke(cli_main.cli, ["say", "hi", "--cfg", "9"])
        assert r.exit_code != 0 and ctx.api.submitted == []

    def test_wait_downloads_result(self, ctx, aws, tmp_path):
        key = "outputs/" + "a" * 32 + ".wav"
        aws["s3"].put_object(Bucket=aws["BUCKET_NAME"], Key=key, Body=b"RIFF")
        ctx.api.statuses = [{"job_id": "a" * 32, "status": "PENDING"},
                            {"job_id": "a" * 32, "status": "DONE", "result_key": key, "result_duration_s": 2.0,
                             "timings": {"total_s": 150.0}, "instance_type": "g6.2xlarge / L4"}]
        out = tmp_path / "o.wav"
        r = run("say", "hi", "--wait", "-o", str(out))
        assert out.read_bytes() == b"RIFF" and "end-to-end 150.0s" in r.output

    def test_wait_reports_failure(self, ctx):
        ctx.api.statuses = [{"job_id": "a" * 32, "status": "FAILED", "error": "voice missing"}]
        r = CliRunner().invoke(cli_main.cli, ["say", "hi", "--wait"])
        assert r.exit_code == 1 and "voice missing" in r.output


class TestStatusGet:
    def test_status(self, ctx):
        ctx.api.statuses = [{"job_id": "a" * 32, "status": "RUNNING"}]
        assert '"RUNNING"' in run("status", "a" * 32).output

    def test_status_bad_id(self, ctx):
        assert CliRunner().invoke(cli_main.cli, ["status", "../etc"]).exit_code != 0

    def test_get_not_done(self, ctx):
        ctx.api.statuses = [{"job_id": "a" * 32, "status": "RUNNING"}]
        r = CliRunner().invoke(cli_main.cli, ["get", "a" * 32])
        assert r.exit_code == 1 and "nothing to download" in r.output


class TestVoice:
    def test_enroll_from_s3_copies_into_uploads(self, ctx, aws):
        src = boto3.client("s3", region_name=REGION)
        src.create_bucket(Bucket="src-bucket", CreateBucketConfiguration={"LocationConstraint": REGION})
        src.put_object(Bucket="src-bucket", Key="my-record.m4a", Body=b"audio")
        r = run("voice", "enroll", "me", "--from", "s3://src-bucket/my-record.m4a")
        assert r.exit_code == 0
        payload = ctx.api.submitted[0]
        assert payload["type"] == "enroll" and payload["voice_id"] == "me"
        obj = aws["s3"].get_object(Bucket=aws["BUCKET_NAME"], Key=payload["source_key"])
        assert obj["Body"].read() == b"audio"

    def test_enroll_local_with_segment(self, ctx, aws, tmp_path):
        f = tmp_path / "a.wav"
        f.write_bytes(b"wav")
        r = run("voice", "enroll", "me", "--from", str(f), "--start", "1", "--end", "12", "--transcript", "你好")
        assert r.exit_code == 0
        p = ctx.api.submitted[0]
        assert (p["start_s"], p["end_s"], p["transcript"]) == (1.0, 12.0, "你好")

    @pytest.mark.parametrize("src", ["a.exe", "s3://only-bucket.m4a", "/nope/missing.wav"])
    def test_enroll_rejects_bad_sources(self, ctx, src):
        assert CliRunner().invoke(cli_main.cli, ["voice", "enroll", "me", "--from", src]).exit_code != 0

    def test_enroll_rejects_bad_voice_id(self, ctx):
        assert CliRunner().invoke(cli_main.cli, ["voice", "enroll", "Bad/ID", "--from", "x.wav"]).exit_code != 0

    def test_list_show_set_transcript(self, ctx, aws):
        profile = {"voice_id": "me", "transcript": "旧", "segment": [0, 10], "source_key": "k", "created_at": 1}
        aws["s3"].put_object(Bucket=aws["BUCKET_NAME"], Key="voices/me/profile.json", Body=json.dumps(profile))
        assert run("voice", "list").output.strip() == "me"
        assert '"旧"' in run("voice", "show", "me").output
        assert run("voice", "set-transcript", "me", "新的逐字稿").exit_code == 0
        raw = aws["s3"].get_object(Bucket=aws["BUCKET_NAME"], Key="voices/me/profile.json")["Body"].read()
        assert json.loads(raw)["transcript"] == "新的逐字稿"

    def test_show_missing(self, ctx):
        r = CliRunner().invoke(cli_main.cli, ["voice", "show", "ghost"])
        assert r.exit_code == 1 and "not found" in r.output


class TestSettings:
    def test_discover_and_cache(self, aws, tmp_path):
        class Cfn:
            def describe_stacks(self, StackName):
                return {"Stacks": [{"Outputs": [{"OutputKey": "ApiUrl", "OutputValue": "https://a/"},
                                                {"OutputKey": "BucketName", "OutputValue": "b"},
                                                {"OutputKey": "Other", "OutputValue": "x"}]}]}

        s = settings_mod.discover(Cfn(), "MakeYourVoice", REGION)
        assert s.api_url == "https://a" and s.bucket == "b"
        path = tmp_path / "c.json"
        settings_mod.save(s, path)
        assert settings_mod.load(path) == s and oct(path.stat().st_mode)[-3:] == "600"
        assert settings_mod.load(tmp_path / "none.json") is None

    def test_discover_errors(self):
        class Missing:
            def describe_stacks(self, StackName):
                return {"Stacks": [{"Outputs": []}]}

        class Boom:
            def describe_stacks(self, StackName):
                raise RuntimeError("denied")

        with pytest.raises(settings_mod.SettingsError, match="missing outputs"):
            settings_mod.discover(Missing(), "s", REGION)
        with pytest.raises(settings_mod.SettingsError, match="denied"):
            settings_mod.discover(Boom(), "s", REGION)


class TestApiClient:
    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def _client(self, opener):
        creds = boto3.Session(region_name=REGION).get_credentials()
        return ApiClient("https://api.example.com", REGION, creds, opener=opener)

    def test_signs_requests(self):
        seen = {}

        def opener(req, timeout):
            seen["req"] = req
            return self.Resp(json.dumps({"success": True, "data": {"job_id": "x"}, "error": None}).encode())

        assert self._client(opener).submit({"type": "tts", "text": "hi"}) == {"job_id": "x"}
        headers = {k.lower(): v for k, v in seen["req"].header_items()}
        assert headers["authorization"].startswith("AWS4-HMAC-SHA256") and "execute-api" in headers["authorization"]

    def test_http_error(self):
        def opener(req, timeout):
            raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {},
                                         io.BytesIO(b'{"message":"Forbidden"}'))

        with pytest.raises(ApiError, match="403: Forbidden"):
            self._client(opener).status("a" * 32)

    def test_envelope_error(self):
        def opener(req, timeout):
            return self.Resp(b'{"success": false, "error": "nope"}')

        with pytest.raises(ApiError, match="nope"):
            self._client(opener).status("a" * 32)

    def test_rejects_http(self):
        with pytest.raises(ValueError):
            ApiClient("http://x", REGION, None)
