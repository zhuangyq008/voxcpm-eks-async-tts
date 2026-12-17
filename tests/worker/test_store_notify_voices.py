import io
import json
import tarfile

import pytest

from mkv_worker import compile_cache, notifier
from mkv_worker.jobstore import JobStore
from mkv_worker.voices import VoiceNotFound, VoiceStore


class TestJobStore:
    def test_lifecycle(self, aws, make_job):
        msg = make_job({"type": "tts", "text": "hi"})
        store = JobStore(aws["table"])
        assert store.mark_running(msg.job_id, 1, {"gpu": "L4"})
        assert store.get(msg.job_id)["status"] == "RUNNING"
        store.mark_done(msg.job_id, {"result_key": "outputs/x.wav", "result_duration_s": 1.5}, {"total_s": 3.25})
        item = store.get(msg.job_id)
        assert item["status"] == "DONE" and float(item["timings"]["total_s"]) == 3.25
        assert float(item["result_duration_s"]) == 1.5
        # duplicate delivery after completion is skipped
        assert store.mark_running(msg.job_id, 2, {}) is False

    def test_unknown_job_not_started(self, aws):
        assert JobStore(aws["table"]).mark_running("f" * 32, 1, {}) is False

    def test_mark_failed(self, aws, make_job):
        msg = make_job({"type": "tts", "text": "hi"})
        store = JobStore(aws["table"])
        store.mark_failed(msg.job_id, "x" * 900, {"inference_s": 1.0})
        item = store.get(msg.job_id)
        assert item["status"] == "FAILED" and len(item["error"]) == 500

    def test_other_client_errors_propagate(self):
        from botocore.exceptions import ClientError

        class T:
            def update_item(self, **_):
                raise ClientError({"Error": {"Code": "ProvisionedThroughputExceededException"}}, "UpdateItem")

        with pytest.raises(ClientError):
            JobStore(T()).mark_running("a" * 32, 1, {})


class TestNotifier:
    def test_tts_done_contains_link_and_timings(self):
        n = notifier.tts_done("a" * 32, "你好" * 50, 3.2, "https://x/dl/a/b",
                              {"queue_to_worker_s": 120.0, "inference_s": 2.0, "total_s": 130.0}, "g6.2xlarge / L4",
                              cold=True)
        assert "https://x/dl/a/b" in n.body and "冷启动" in n.body and "120.0s" in n.body
        assert "…" in n.body and n.subject.endswith("aaaaaaaa")

    def test_enroll_and_failed(self):
        e = notifier.enroll_done("b" * 32, "me", (1.0, 13.5), "大家好", "https://l", {})
        assert "mkv voice set-transcript me" in e.body and "(n/a)" in e.body
        f = notifier.job_failed("c" * 32, "tts", "voice 'x' is not enrolled")
        assert "not enrolled" in f.body

    def test_publish(self, aws):
        n = notifier.Notifier(aws["sns"], aws["TOPIC_ARN"])
        n.send(notifier.Notification(subject="s" * 150, body="b"))  # subject truncated, no error


class TestVoiceStore:
    def test_save_and_load(self, aws, tmp_path):
        wav = tmp_path / "p.wav"
        wav.write_bytes(b"RIFFdata")
        store = VoiceStore(aws["s3"], aws["BUCKET_NAME"], tmp_path / "cache")
        store.save("me", wav, "大家好", (1.0, 12.0), "uploads/x/source.m4a")
        loaded = store.load("me")
        assert loaded.profile.transcript == "大家好" and loaded.profile.segment == (1.0, 12.0)
        assert loaded.prompt_wav.read_bytes() == b"RIFFdata"
        raw = aws["s3"].get_object(Bucket=aws["BUCKET_NAME"], Key="voices/me/profile.json")["Body"].read()
        assert json.loads(raw)["voice_id"] == "me"

    @pytest.mark.parametrize("body", [b"not json", b"{}", b'{"voice_id": "me", "transcript": "x", "segment": "bad"}'])
    def test_corrupt_profile_is_permanent_failure(self, aws, tmp_path, body):
        aws["s3"].put_object(Bucket=aws["BUCKET_NAME"], Key="voices/me/profile.json", Body=body)
        with pytest.raises(VoiceNotFound, match="corrupt"):
            VoiceStore(aws["s3"], aws["BUCKET_NAME"], tmp_path).load("me")

    def test_missing_voice(self, aws, tmp_path):
        with pytest.raises(VoiceNotFound):
            VoiceStore(aws["s3"], aws["BUCKET_NAME"], tmp_path).load("ghost")

    def test_other_s3_errors_propagate(self, tmp_path):
        from botocore.exceptions import ClientError

        class S3:
            def get_object(self, **_):
                raise ClientError({"Error": {"Code": "AccessDenied"}}, "GetObject")

        with pytest.raises(ClientError):
            VoiceStore(S3(), "b", tmp_path).load("me")


class TestCompileCache:
    def test_roundtrip(self, aws, tmp_path):
        src = tmp_path / "a" / "inductor"
        (src / "sub").mkdir(parents=True)
        (src / "sub" / "kernel.py").write_text("k")
        assert compile_cache.save(aws["s3"], aws["BUCKET_NAME"], "cc/k.tar.gz", src)
        dst = tmp_path / "b" / "inductor"
        dst.parent.mkdir()
        assert compile_cache.restore(aws["s3"], aws["BUCKET_NAME"], "cc/k.tar.gz", dst)
        assert (dst / "sub" / "kernel.py").read_text() == "k"

    def test_restore_missing_returns_false(self, aws, tmp_path):
        assert compile_cache.restore(aws["s3"], aws["BUCKET_NAME"], "cc/none.tar.gz", tmp_path / "c") is False

    def test_save_empty_returns_false(self, aws, tmp_path):
        (tmp_path / "empty").mkdir()
        assert compile_cache.save(aws["s3"], aws["BUCKET_NAME"], "k", tmp_path / "empty") is False
        assert compile_cache.save(aws["s3"], aws["BUCKET_NAME"], "k", tmp_path / "missing") is False

    def test_restore_blocks_path_traversal(self, aws, tmp_path):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            info = tarfile.TarInfo("../escape.txt")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        aws["s3"].put_object(Bucket=aws["BUCKET_NAME"], Key="cc/evil.tar.gz", Body=buf.getvalue())
        (tmp_path / "d").mkdir()
        with pytest.raises(tarfile.OutsideDestinationError):
            compile_cache.restore(aws["s3"], aws["BUCKET_NAME"], "cc/evil.tar.gz", tmp_path / "d" / "cache")
        assert not (tmp_path / "d" / "escape.txt").exists()

    def test_oversized_archive_not_uploaded(self, aws, tmp_path, monkeypatch):
        src = tmp_path / "x"
        src.mkdir()
        (src / "f").write_text("data")
        monkeypatch.setattr(compile_cache, "MAX_ARCHIVE_BYTES", 1)
        assert compile_cache.save(aws["s3"], aws["BUCKET_NAME"], "k", src) is False
