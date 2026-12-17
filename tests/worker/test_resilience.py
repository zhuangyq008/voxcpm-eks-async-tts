"""Failure-path behaviour raised in code review: warm-up crash, fatal GPU errors, SIGTERM, heartbeat, idempotency."""

import io
import tarfile
import threading
import time

import pytest

from mkv_worker import compile_cache, weights
from mkv_worker.jobstore import JobStore
from mkv_worker.main import Clients, Loaders, VisibilityHeartbeat, Worker, is_fatal_gpu_error
from mkv_worker.notifier import Notifier
from mkv_worker.processor import JobProcessor

from .fakes import FakeAsr, FakeEngine, FakeSqs
from .test_processor_and_main import _boot, _deps


def _worker(aws, cfg, sqs, engine_factory=None):
    loaders = Loaders(
        engine=engine_factory or (lambda d, o: FakeEngine()),
        asr=lambda d: FakeAsr(),
        gpu_name=lambda: "NVIDIA L4",
        fetch=lambda bucket, prefix, dest, check_hash=False: 1.0,
    )
    return Worker(cfg, Clients(sqs=sqs, s3=aws["s3"], table=aws["table"], sns=aws["sns"]), loaders)


class TestWorkerFailurePaths:
    def test_warm_up_failure_releases_message_with_backoff_and_exits_nonzero(self, aws, cfg, make_job):
        m = make_job({"type": "tts", "text": "hi"})
        sqs = FakeSqs([m.to_json()], receive_counts=[2])

        def broken(d, o):
            raise RuntimeError("CUDA driver mismatch")

        assert _worker(aws, cfg, sqs, broken).run() == 1
        assert sqs.visibility == [("r0", 60)] and sqs.deleted == []
        assert aws["table"].get_item(Key={"job_id": m.job_id})["Item"]["status"] == "PENDING"

    def test_fatal_gpu_error_releases_and_stops_processing(self, aws, cfg, make_job):
        m1, m2 = make_job({"type": "tts", "text": "one"}), make_job({"type": "tts", "text": "two"})
        sqs = FakeSqs([m1.to_json(), m2.to_json()])
        engine = FakeEngine(fail_with=RuntimeError("CUDA error: an illegal memory access was encountered"))
        w = _worker(aws, cfg, sqs, lambda d, o: engine)
        assert w.run() == 1
        assert sqs.visibility == [("r0", 30)]
        assert len(sqs.queue) == 1  # second job left for a fresh pod, not burned on a poisoned GPU context

    def test_message_received_after_sigterm_is_released_immediately(self, aws, cfg, make_job):
        m = make_job({"type": "tts", "text": "hi"})
        sqs = FakeSqs([m.to_json()])
        w = _worker(aws, cfg, sqs)
        w.stop.set()
        assert w.run() == 0
        assert sqs.visibility == [("r0", 0)] and sqs.deleted == []

    def test_lifetime_limit_stops_claiming(self, aws, cfg, make_job):
        m1, m2 = make_job({"type": "tts", "text": "one"}), make_job({"type": "tts", "text": "two"})
        sqs = FakeSqs([m1.to_json(), m2.to_json()])
        w = _worker(aws, cfg, sqs)
        w.started_at = time.time() - cfg.max_lifetime_s - 1
        w.run()
        assert sqs.deleted == ["r0"] and len(sqs.queue) == 1

    @pytest.mark.parametrize("exc,fatal", [
        (RuntimeError("CUDA out of memory. Tried to allocate"), True),
        (type("OutOfMemoryError", (RuntimeError,), {})("x"), True),
        (RuntimeError("CUBLAS_STATUS_EXECUTION_FAILED"), True),
        (ValueError("bad"), False),
        (TimeoutError("s3"), False),
    ])
    def test_fatal_gpu_classification(self, exc, fatal):
        assert is_fatal_gpu_error(exc) is fatal


class TestHeartbeat:
    def test_rearms_visibility_until_exit(self):
        sqs = FakeSqs()
        with VisibilityHeartbeat(sqs, "q", "r9", interval_s=0.02, visibility_s=900):
            time.sleep(0.12)
        beats = len(sqs.visibility)
        assert beats >= 2 and all(v == ("r9", 900) for v in sqs.visibility)
        time.sleep(0.06)
        assert len(sqs.visibility) == beats  # stopped

    def test_heartbeat_errors_are_swallowed(self):
        class Boom(FakeSqs):
            def change_message_visibility(self, **_):
                raise RuntimeError("throttled")

        with VisibilityHeartbeat(Boom(), "q", "r", interval_s=0.01, visibility_s=900):
            time.sleep(0.05)
        assert threading.active_count() >= 1  # no crash


class TestIdempotencyAndBestEffort:
    def test_sns_failure_after_done_does_not_fail_job(self, aws, cfg, make_job, monkeypatch):
        monkeypatch.setattr(Notifier, "send", lambda self, note: (_ for _ in ()).throw(RuntimeError("SNS down")))
        msg = make_job({"type": "tts", "text": "hi"})
        assert JobProcessor(_deps(aws, cfg, FakeEngine()), _boot()).handle(msg, 1) == "done"
        assert aws["table"].get_item(Key={"job_id": msg.job_id})["Item"]["status"] == "DONE"

    def test_fail_never_overwrites_done(self, aws, cfg, make_job):
        msg = make_job({"type": "tts", "text": "hi"})
        proc = JobProcessor(_deps(aws, cfg, FakeEngine()), _boot())
        proc.handle(msg, 1)
        proc.fail(msg, "late failure", {})
        assert aws["table"].get_item(Key={"job_id": msg.job_id})["Item"]["status"] == "DONE"

    def test_fail_is_best_effort_when_dynamodb_errors(self, aws, cfg, make_job, monkeypatch):
        msg = make_job({"type": "tts", "text": "hi"})
        monkeypatch.setattr(JobStore, "mark_failed", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("ddb")))
        JobProcessor(_deps(aws, cfg, FakeEngine()), _boot()).fail(msg, "x", {})  # must not raise

    def test_concurrent_completion_is_skipped_without_second_email(self, aws, cfg, make_job, monkeypatch):
        sent = []
        monkeypatch.setattr(Notifier, "send", lambda self, note: sent.append(note))
        msg = make_job({"type": "tts", "text": "hi"})
        monkeypatch.setattr(JobStore, "mark_done", lambda *a, **k: False)  # another run finished first
        assert JobProcessor(_deps(aws, cfg, FakeEngine()), _boot()).handle(msg, 1) == "skipped"
        assert sent == []

    def test_punctuation_only_text_is_permanent_failure(self, aws, cfg, make_job):
        msg = make_job({"type": "tts", "text": "？！……", "sentence_pause_ms": 300})
        engine = FakeEngine()
        assert JobProcessor(_deps(aws, cfg, engine), _boot()).handle(msg, 1) == "failed"
        assert engine.calls == []

    def test_work_dir_cleaned_even_on_failure(self, aws, cfg, make_job):
        msg = make_job({"type": "tts", "text": "hi"})
        with pytest.raises(RuntimeError):
            JobProcessor(_deps(aws, cfg, FakeEngine(fail_with=RuntimeError("boom"))), _boot()).handle(msg, 1)
        assert not (cfg.work_dir / msg.job_id).exists()

    def test_only_first_job_counts_as_cold(self, aws, cfg, make_job):
        boot = _boot(started_at=time.time())
        m1 = make_job({"type": "tts", "text": "one"}, submitted_at=time.time() - 300)
        m2 = make_job({"type": "tts", "text": "two"}, submitted_at=time.time() - 200)  # queued behind m1
        proc = JobProcessor(_deps(aws, cfg, FakeEngine()), boot)
        proc.handle(m1, 1)
        proc.handle(m2, 1)
        t1 = aws["table"].get_item(Key={"job_id": m1.job_id})["Item"]["timings"]
        t2 = aws["table"].get_item(Key={"job_id": m2.job_id})["Item"]["timings"]
        assert "queue_to_worker_s" in t1 and "queue_to_worker_s" not in t2

    def test_mark_done_requires_running(self, aws, make_job):
        msg = make_job({"type": "tts", "text": "hi"})
        assert JobStore(aws["table"]).mark_done(msg.job_id, {}, {}) is False  # still PENDING


class TestWeightsAndCacheHardening:
    def test_sha256_verification(self, tmp_path):
        import hashlib
        import json

        (tmp_path / "model.pt").write_bytes(b"weights")
        digest = hashlib.sha256(b"weights").hexdigest()
        (tmp_path / "manifest.json").write_text(json.dumps({"files": {"model.pt": {"size": 7, "sha256": digest}}}))
        weights.verify_manifest(tmp_path, check_hash=True)
        (tmp_path / "model.pt").write_bytes(b"evilwgt")  # same size, different content
        weights.verify_manifest(tmp_path)  # size-only check passes
        with pytest.raises(weights.WeightsError, match="sha256"):
            weights.verify_manifest(tmp_path, check_hash=True)

    def test_cache_extraction_limits(self, aws, tmp_path, monkeypatch):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            info = tarfile.TarInfo("big.bin")
            info.size = 10
            tar.addfile(info, io.BytesIO(b"x" * 10))
        aws["s3"].put_object(Bucket=aws["BUCKET_NAME"], Key="compile-cache/x.tar.gz", Body=buf.getvalue())
        monkeypatch.setattr(compile_cache, "MAX_EXTRACTED_BYTES", 5)
        (tmp_path / "m").mkdir()
        with pytest.raises(compile_cache.CacheError):
            compile_cache.restore(aws["s3"], aws["BUCKET_NAME"], "compile-cache/x.tar.gz", tmp_path / "m" / "c")

    def test_staging_key_derivation(self, cfg):
        assert cfg.compile_cache_staging_key == "compile-cache-staging/l4/test.tar.gz"
