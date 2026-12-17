import json
import time
from typing import ClassVar

import numpy as np
import pytest

from mkv_worker import audio
from mkv_worker.config import ConfigError, WorkerConfig
from mkv_worker.jobstore import JobStore
from mkv_worker.main import Clients, Loaders, Worker
from mkv_worker.notifier import Notifier
from mkv_worker.processor import PREVIEW_TEXT, BootInfo, Deps, JobProcessor
from mkv_worker.voices import VoiceStore

from .fakes import FakeAsr, FakeEngine, FakeSqs

SR = 16000


@pytest.fixture
def published(aws, monkeypatch):
    sent = []
    real = Notifier.send
    monkeypatch.setattr(Notifier, "send", lambda self, note: (sent.append(note), real(self, note)))
    return sent


def _deps(aws, cfg, engine, asr=None):
    return Deps(
        cfg=cfg,
        store=JobStore(aws["table"]),
        notify=Notifier(aws["sns"], cfg.topic_arn),
        voices=VoiceStore(aws["s3"], cfg.bucket, cfg.work_dir / "voices"),
        s3=aws["s3"],
        engine=lambda: engine,
        asr=lambda: (asr or FakeAsr(), 1.5),
    )


def _boot(started_at=None):
    return BootInfo(worker_started_at=started_at or time.time() - 1000,
                    node={"instance_hint": "g6.2xlarge", "gpu": "NVIDIA L4"},
                    phases={"weights_s": 8.0, "model_load_s": 30.0})


def _enroll_voice(aws, cfg, tmp_path, transcript="大家好"):
    wav = tmp_path / "prompt.wav"
    audio.write_wav(wav, np.full(SR * 10, 0.2, np.float32), SR)
    VoiceStore(aws["s3"], cfg.bucket, tmp_path).save("me", wav, transcript, (0.0, 10.0), "uploads/x/source.wav")


class TestTts:
    def test_plain_tts_end_to_end(self, aws, cfg, make_job, published):
        engine = FakeEngine()
        msg = make_job({"type": "tts", "text": "你好 world"}, submitted_at=time.time())
        proc = JobProcessor(_deps(aws, cfg, engine), _boot(started_at=time.time() - 5000))
        assert proc.handle(msg, 1) == "done"

        item = aws["table"].get_item(Key={"job_id": msg.job_id})["Item"]
        assert item["status"] == "DONE" and item["result_key"] == f"outputs/{msg.job_id}.wav"
        assert float(item["result_duration_s"]) == pytest.approx(0.5)
        assert "queue_to_worker_s" not in item["timings"]  # warm: submitted after worker start
        head = aws["s3"].head_object(Bucket=cfg.bucket, Key=item["result_key"])
        assert head["ContentType"] == "audio/wav"
        assert engine.calls[0]["prompt_wav"] is None
        assert "/dl/" + msg.job_id + "/" in published[0].body and "热启动" in published[0].body

    def test_cold_start_timings_and_ultimate_cloning(self, aws, cfg, make_job, tmp_path, published):
        _enroll_voice(aws, cfg, tmp_path, transcript="参考文本")
        engine = FakeEngine()
        msg = make_job({"type": "tts", "text": "测试一下", "voice_id": "me"}, submitted_at=time.time() - 2000)
        assert JobProcessor(_deps(aws, cfg, engine), _boot()).handle(msg, 1) == "done"
        call = engine.calls[0]
        assert call["prompt_text"] == "参考文本" and call["prompt_wav"] == call["reference_wav"]
        timings = aws["table"].get_item(Key={"job_id": msg.job_id})["Item"]["timings"]
        assert {"queue_to_worker_s", "weights_s", "model_load_s", "inference_s", "total_s"} <= timings.keys()
        assert "冷启动" in published[0].body

    def test_style_uses_controllable_cloning(self, aws, cfg, make_job, tmp_path):
        _enroll_voice(aws, cfg, tmp_path)
        engine = FakeEngine()
        msg = make_job({"type": "tts", "text": "测试", "voice_id": "me", "style": "开心"})
        JobProcessor(_deps(aws, cfg, engine), _boot()).handle(msg, 1)
        call = engine.calls[0]
        assert call["text"] == "(开心)测试" and call["prompt_wav"] is None and call["reference_wav"] is not None

    def test_sentence_pauses(self, aws, cfg, make_job):
        engine = FakeEngine()
        msg = make_job({"type": "tts", "text": "第一句话。第二句话！", "sentence_pause_ms": 1000, "style": "慢"})
        JobProcessor(_deps(aws, cfg, engine), _boot()).handle(msg, 1)
        assert [c["text"] for c in engine.calls] == ["(慢)第一句话。", "(慢)第二句话！"]
        item = aws["table"].get_item(Key={"job_id": msg.job_id})["Item"]
        assert float(item["result_duration_s"]) == pytest.approx(2.0)  # 0.5 + 1.0 + 0.5

    def test_unknown_voice_is_permanent_failure(self, aws, cfg, make_job, published):
        msg = make_job({"type": "tts", "text": "hi", "voice_id": "ghost"})
        assert JobProcessor(_deps(aws, cfg, FakeEngine()), _boot()).handle(msg, 1) == "failed"
        assert aws["table"].get_item(Key={"job_id": msg.job_id})["Item"]["status"] == "FAILED"
        assert "任务失败" in published[0].body

    def test_duplicate_delivery_skipped(self, aws, cfg, make_job):
        msg = make_job({"type": "tts", "text": "hi"})
        proc = JobProcessor(_deps(aws, cfg, FakeEngine()), _boot())
        assert proc.handle(msg, 1) == "done"
        assert proc.handle(msg, 2) == "skipped"


class TestEnroll:
    def _upload(self, aws, cfg, job_id, seconds=30):
        x = np.concatenate([
            np.sin(2 * np.pi * 220 * np.arange(SR * 6) / SR).astype(np.float32) * 0.3 if i % 2 == 0
            else np.zeros(int(SR * 0.8), np.float32)
            for i in range(9)
        ])
        key = f"uploads/{job_id}/source.wav"
        return key, x

    def test_enroll_with_auto_segment_and_asr(self, aws, cfg, make_job, monkeypatch, published):
        job_key = "e" * 32
        key, x = self._upload(aws, cfg, job_key)
        aws["s3"].put_object(Bucket=cfg.bucket, Key=key, Body=b"fake-m4a")
        monkeypatch.setattr(audio, "decode_to_mono", lambda path, sr: x)
        engine, asr = FakeEngine(), FakeAsr("自动转写")
        msg = make_job({"type": "enroll", "voice_id": "me", "source_key": key})
        assert JobProcessor(_deps(aws, cfg, engine, asr), _boot()).handle(msg, 1) == "done"

        profile = json.loads(aws["s3"].get_object(Bucket=cfg.bucket, Key="voices/me/profile.json")["Body"].read())
        assert profile["transcript"] == "自动转写" and 8 <= profile["segment"][1] - profile["segment"][0] <= 18
        assert engine.calls[0]["text"] == PREVIEW_TEXT
        item = aws["table"].get_item(Key={"job_id": msg.job_id})["Item"]
        assert item["voice_id"] == "me" and "asr_s" in item["timings"]
        assert "自动转写" in published[0].body

    def test_enroll_with_explicit_segment_and_transcript(self, aws, cfg, make_job, monkeypatch):
        key, x = self._upload(aws, cfg, "f" * 32)
        aws["s3"].put_object(Bucket=cfg.bucket, Key=key, Body=b"x")
        monkeypatch.setattr(audio, "decode_to_mono", lambda path, sr: x)
        asr = FakeAsr()
        msg = make_job({"type": "enroll", "voice_id": "me", "source_key": key, "start_s": 0, "end_s": 10,
                        "transcript": "手工逐字稿"})
        assert JobProcessor(_deps(aws, cfg, FakeEngine(), asr), _boot()).handle(msg, 1) == "done"
        assert asr.calls == []

    def test_empty_asr_is_permanent_failure(self, aws, cfg, make_job, monkeypatch):
        key, x = self._upload(aws, cfg, "a" * 32)
        aws["s3"].put_object(Bucket=cfg.bucket, Key=key, Body=b"x")
        monkeypatch.setattr(audio, "decode_to_mono", lambda path, sr: x)
        msg = make_job({"type": "enroll", "voice_id": "me", "source_key": key})
        assert JobProcessor(_deps(aws, cfg, FakeEngine(), FakeAsr("")), _boot()).handle(msg, 1) == "failed"


class TestWorkerLoop:
    def _worker(self, aws, cfg, sqs, engine=None, fetch_calls=None):
        fetch_calls = fetch_calls if fetch_calls is not None else []

        def fetch(bucket, prefix, dest, check_hash=False):
            fetch_calls.append((prefix, check_hash) if check_hash else prefix)
            return 1.25

        loaders = Loaders(engine=lambda d, o: engine or FakeEngine(), asr=lambda d: FakeAsr(),
                          gpu_name=lambda: "NVIDIA L4", fetch=fetch)
        return Worker(cfg, Clients(sqs=sqs, s3=aws["s3"], table=aws["table"], sns=aws["sns"]), loaders)

    def test_exits_without_warmup_when_no_message(self, aws, cfg):
        calls = []
        assert self._worker(aws, cfg, FakeSqs(), fetch_calls=calls).run() == 0
        assert calls == []

    def test_drains_queue_then_exits_idle(self, aws, cfg, make_job):
        m1, m2 = make_job({"type": "tts", "text": "one"}), make_job({"type": "tts", "text": "two"})
        sqs = FakeSqs([m1.to_json(), m2.to_json()])
        calls = []
        assert self._worker(aws, cfg, sqs, fetch_calls=calls).run() == 0
        assert sqs.deleted == ["r0", "r1"] and calls == [cfg.model_prefix]
        for m in (m1, m2):
            assert aws["table"].get_item(Key={"job_id": m.job_id})["Item"]["status"] == "DONE"

    def test_poison_message_goes_to_dlq(self, aws, cfg):
        sqs = FakeSqs(["{bad json"])
        self._worker(aws, cfg, sqs).run()
        assert sqs.sent == [(cfg.dlq_url, "{bad json")] and sqs.deleted == ["r0"]

    def test_transient_failure_backs_off_then_gives_up(self, aws, cfg, make_job):
        m = make_job({"type": "tts", "text": "boom"})
        sqs = FakeSqs([m.to_json(), m.to_json()], receive_counts=[1, 3])
        self._worker(aws, cfg, sqs, engine=FakeEngine(fail_with=RuntimeError("CUDA OOM"))).run()
        assert sqs.visibility == [("r0", 30)]
        assert sqs.sent == [(cfg.dlq_url, m.to_json())] and sqs.deleted == ["r1"]
        item = aws["table"].get_item(Key={"job_id": m.job_id})["Item"]
        assert item["status"] == "FAILED" and "giving up after 3 attempts: RuntimeError" == item["error"]

    def test_compile_cache_saved_after_first_success(self, aws, cfg, make_job):
        cfg.inductor_cache_dir.mkdir(parents=True)
        (cfg.inductor_cache_dir / "k.py").write_text("kernel")
        m = make_job({"type": "tts", "text": "hi"})
        self._worker(aws, cfg, FakeSqs([m.to_json()])).run()
        # candidate goes to the staging prefix; the trusted key is never written by a worker
        aws["s3"].head_object(Bucket=cfg.bucket, Key=cfg.compile_cache_staging_key)
        listed = aws["s3"].list_objects_v2(Bucket=cfg.bucket, Prefix="compile-cache/").get("KeyCount", 0)
        assert listed == 0

    def test_compile_cache_restored_on_next_boot(self, aws, cfg, make_job):
        aws["s3"].put_object(Bucket=cfg.bucket, Key=cfg.compile_cache_key, Body=_tar_with("k.py"))
        m = make_job({"type": "tts", "text": "hi"})
        w = self._worker(aws, cfg, FakeSqs([m.to_json()]))
        w.run()
        assert (cfg.inductor_cache_dir / "k.py").exists() and w._cache_thread is None

    def test_asr_loaded_lazily_once(self, aws, cfg):
        calls = []
        w = self._worker(aws, cfg, FakeSqs(), fetch_calls=calls)
        asr1, _t1 = w._get_asr()
        asr2, t2 = w._get_asr()
        assert asr1 is asr2 and t2 == 0.0 and calls == [(cfg.asr_prefix, True)]  # pickle checkpoint: sha256 checked


def _tar_with(name):
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo(name)
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    return buf.getvalue()


class TestConfig:
    BASE: ClassVar[dict[str, str]] = {"QUEUE_URL": "q", "DLQ_URL": "d", "TABLE_NAME": "t", "BUCKET_NAME": "b", "TOPIC_ARN": "a",
            "API_BASE_URL": "https://x/", "MODEL_PREFIX": "m", "ASR_PREFIX": "s"}

    def test_from_env(self):
        c = WorkerConfig.from_env({**self.BASE, "IDLE_TIMEOUT_S": "120", "OPTIMIZE": "false"})
        assert c.api_base_url == "https://x" and c.idle_timeout_s == 120 and c.optimize is False

    @pytest.mark.parametrize("override", [{"QUEUE_URL": ""}, {"API_BASE_URL": "http://x"},
                                          {"IDLE_TIMEOUT_S": "abc"}, {"IDLE_TIMEOUT_S": "5"}])
    def test_invalid(self, override):
        with pytest.raises(ConfigError):
            WorkerConfig.from_env({**self.BASE, **override})
