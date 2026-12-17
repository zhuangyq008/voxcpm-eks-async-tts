"""Worker entrypoint: claim first message -> warm up (weights, model) -> drain queue -> exit when idle.

Message lifecycle guarantees
- The first message is claimed *before* warm-up; if warm-up fails the message is released with back-off
  and the process exits non-zero, so the receive count grows and a poison job ends in the DLQ.
- While a job runs, a heartbeat re-arms the SQS visibility timeout (no duplicate delivery on long jobs).
- Transient failures back off (30s x attempt); after MAX_ATTEMPTS the job is marked FAILED and moved to the DLQ.
- A CUDA-level failure (OOM / illegal access) poisons the process: release the message and exit so a fresh
  pod (and GPU context) takes over instead of failing every later job.
- SIGTERM / lifetime limit: stop claiming; a message received after the stop signal is released immediately.
"""

from __future__ import annotations

import functools
import logging
import os
import signal
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from mkv_common.schema import JobMessage, ValidationError
from mkv_worker import compile_cache, weights
from mkv_worker.config import WorkerConfig
from mkv_worker.jobstore import JobStore
from mkv_worker.notifier import Notifier
from mkv_worker.processor import Asr, BootInfo, Deps, JobProcessor, TtsEngine
from mkv_worker.voices import VoiceStore

logger = logging.getLogger("mkv.worker")
FATAL_GPU_MARKERS = ("CUDA error", "CUDA out of memory", "CUBLAS_STATUS", "cuDNN error", "illegal memory access")


@dataclass(frozen=True)
class Clients:
    sqs: Any
    s3: Any
    table: Any
    sns: Any


@dataclass(frozen=True)
class Loaders:
    engine: Callable[[Path, bool], TtsEngine]
    asr: Callable[[Path], Asr]
    gpu_name: Callable[[], str]
    fetch: Callable[..., float] = weights.fetch_weights


def is_fatal_gpu_error(exc: BaseException) -> bool:
    name = type(exc).__name__
    return "OutOfMemory" in name or "AcceleratorError" in name or any(m in str(exc) for m in FATAL_GPU_MARKERS)


class VisibilityHeartbeat:
    """Re-arms the visibility timeout of one in-flight message every ``interval_s`` seconds."""

    def __init__(self, sqs: Any, queue_url: str, receipt: str, interval_s: int, visibility_s: int) -> None:
        self._args = (sqs, queue_url, receipt, visibility_s)
        self._interval = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="sqs-heartbeat", daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _run(self) -> None:
        sqs, queue_url, receipt, visibility_s = self._args
        while not self._stop.wait(self._interval):
            try:
                sqs.change_message_visibility(QueueUrl=queue_url, ReceiptHandle=receipt,
                                              VisibilityTimeout=visibility_s)
            except Exception:
                logger.exception("visibility heartbeat failed")


class Worker:
    def __init__(self, cfg: WorkerConfig, clients: Clients, loaders: Loaders) -> None:
        self.cfg, self.c, self.loaders = cfg, clients, loaders
        self.stop = threading.Event()
        self.started_at = time.time()
        self.exit_code = 0
        self._engine: TtsEngine | None = None
        self._asr: tuple[Asr, float] | None = None
        self._phases: dict[str, float] = {}
        self._cache_restored = False
        self._cache_thread: threading.Thread | None = None

    # ------------------------------------------------------------------ #
    def run(self) -> int:
        first = self._receive(max(self.cfg.first_message_wait_s, self.cfg.wait_time_s))
        if first is None:
            logger.info("no message after startup wait; exiting")
            return 0
        try:
            with self._heartbeat(first):
                self._warm_up()
        except Exception:
            logger.exception("warm-up failed")
            self._release(first, backoff=True)
            return 1
        processor = self._processor()
        self._process(processor, first)
        last_activity = time.monotonic()
        while not self.stop.is_set():
            if time.time() - self.started_at >= self.cfg.max_lifetime_s:
                logger.info("max lifetime reached; exiting so a fresh Job takes over")
                break
            raw = self._receive(self.cfg.wait_time_s)
            if raw is None:
                if time.monotonic() - last_activity >= self.cfg.idle_timeout_s:
                    logger.info("idle for %ss; exiting", self.cfg.idle_timeout_s)
                    break
                continue
            self._process(processor, raw)
            last_activity = time.monotonic()
        if self._cache_thread is not None:
            self._cache_thread.join()
        return self.exit_code

    # ------------------------------------------------------------------ #
    def _warm_up(self) -> None:
        cfg = self.cfg
        if cfg.compile_cache_key and cfg.optimize:
            try:
                self._cache_restored = compile_cache.restore(self.c.s3, cfg.bucket, cfg.compile_cache_key,
                                                             cfg.inductor_cache_dir)
            except Exception:
                logger.exception("compile cache restore failed; continuing without it")
        self._phases["weights_s"] = self.loaders.fetch(cfg.bucket, cfg.model_prefix, cfg.tts_dir)
        started = time.monotonic()
        self._engine = self.loaders.engine(cfg.tts_dir, cfg.optimize)
        self._phases["model_load_s"] = time.monotonic() - started
        logger.info("warm-up done phases=%s cache_restored=%s", self._phases, self._cache_restored)

    def _processor(self) -> JobProcessor:
        cfg = self.cfg
        cpus = os.cpu_count() or 0
        node = {
            "node_name": cfg.node_name,
            "gpu": self.loaders.gpu_name(),
            "cpus": str(cpus),
            "instance_hint": "g6.2xlarge" if cpus >= 8 else "g6.xlarge",
        }
        deps = Deps(
            cfg=cfg,
            store=JobStore(self.c.table),
            notify=Notifier(self.c.sns, cfg.topic_arn),
            voices=VoiceStore(self.c.s3, cfg.bucket, cfg.work_dir / "voices"),
            s3=self.c.s3,
            engine=self._get_engine,
            asr=self._get_asr,
        )
        return JobProcessor(deps, BootInfo(worker_started_at=self.started_at, node=node, phases=dict(self._phases)))

    def _get_engine(self) -> TtsEngine:
        if self._engine is None:
            raise RuntimeError("engine used before warm-up")
        return self._engine

    def _get_asr(self) -> tuple[Asr, float]:
        if self._asr is None:
            started = time.monotonic()
            self.loaders.fetch(self.cfg.bucket, self.cfg.asr_prefix, self.cfg.asr_dir, check_hash=True)
            asr = self.loaders.asr(self.cfg.asr_dir)
            self._asr = (asr, time.monotonic() - started)
            return self._asr
        return (self._asr[0], 0.0)

    # ------------------------------------------------------------------ #
    def _receive(self, wait_s: int) -> dict[str, Any] | None:
        """Long-poll up to ``wait_s`` seconds (SQS caps a single poll at 20s)."""
        deadline = time.monotonic() + wait_s
        while True:
            resp = self.c.sqs.receive_message(
                QueueUrl=self.cfg.queue_url,
                MaxNumberOfMessages=1,
                WaitTimeSeconds=max(1, min(20, int(deadline - time.monotonic()))),
                MessageSystemAttributeNames=["ApproximateReceiveCount"],
            )
            msgs = resp.get("Messages") or []
            if msgs:
                if self.stop.is_set():
                    self._release(msgs[0], backoff=False)  # shutting down: hand it to the next pod now
                    return None
                return msgs[0]
            if self.stop.is_set() or time.monotonic() >= deadline:
                return None

    def _heartbeat(self, raw: dict[str, Any]) -> VisibilityHeartbeat:
        return VisibilityHeartbeat(self.c.sqs, self.cfg.queue_url, raw["ReceiptHandle"], self.cfg.heartbeat_s,
                                   self.cfg.visibility_s)

    def _process(self, processor: JobProcessor, raw: dict[str, Any]) -> None:
        receipt = raw["ReceiptHandle"]
        attempt = _attempt(raw)
        try:
            msg = JobMessage.from_json(raw["Body"])
        except ValidationError:
            logger.exception("poison message moved to DLQ")
            self._to_dlq(raw)
            return
        try:
            with self._heartbeat(raw):
                outcome = processor.handle(msg, attempt)
        except Exception as exc:
            logger.exception("job_id=%s attempt=%d failed", msg.job_id, attempt)
            fatal = is_fatal_gpu_error(exc)
            if attempt >= self.cfg.max_attempts:
                processor.fail(msg, f"giving up after {attempt} attempts: {type(exc).__name__}", {})
                self._to_dlq(raw)
            else:
                self._release(raw, backoff=True)
            if fatal:
                logger.error("fatal GPU error; exiting so a fresh pod takes over")
                self.exit_code = 1
                self.stop.set()
            return
        self.c.sqs.delete_message(QueueUrl=self.cfg.queue_url, ReceiptHandle=receipt)
        logger.info("job_id=%s outcome=%s", msg.job_id, outcome)
        if outcome == "done":
            self._maybe_save_cache()

    def _release(self, raw: dict[str, Any], backoff: bool) -> None:
        try:
            self.c.sqs.change_message_visibility(QueueUrl=self.cfg.queue_url, ReceiptHandle=raw["ReceiptHandle"],
                                                 VisibilityTimeout=30 * _attempt(raw) if backoff else 0)
        except Exception:
            logger.exception("could not release message")

    def _to_dlq(self, raw: dict[str, Any]) -> None:
        self.c.sqs.send_message(QueueUrl=self.cfg.dlq_url, MessageBody=raw["Body"])
        self.c.sqs.delete_message(QueueUrl=self.cfg.queue_url, ReceiptHandle=raw["ReceiptHandle"])

    def _maybe_save_cache(self) -> None:
        """Upload a *candidate* cache (staging prefix) once, in the background, if none was restored."""
        key = self.cfg.compile_cache_staging_key
        if not key or not self.cfg.optimize or self._cache_restored or self._cache_thread is not None:
            return

        def _save() -> None:
            try:
                compile_cache.save(self.c.s3, self.cfg.bucket, key, self.cfg.inductor_cache_dir)
            except Exception:
                logger.exception("compile cache save failed")

        self._cache_thread = threading.Thread(target=_save, name="compile-cache-save")
        self._cache_thread.start()


def _attempt(raw: dict[str, Any]) -> int:
    return int((raw.get("Attributes") or {}).get("ApproximateReceiveCount", "1"))


def main() -> int:  # pragma: no cover - process wiring, exercised on cluster
    import boto3

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        stream=sys.stdout)
    cfg = WorkerConfig.from_env()
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cfg.inductor_cache_dir))
    from mkv_worker import engine as eng

    clients = Clients(
        sqs=boto3.client("sqs"),
        s3=boto3.client("s3"),
        table=boto3.resource("dynamodb").Table(cfg.table_name),
        sns=boto3.client("sns"),
    )
    session = boto3.Session()
    loaders = Loaders(
        engine=eng.VoxCpmEngine,
        asr=eng.SenseVoiceAsr,
        gpu_name=eng.gpu_name,
        fetch=functools.partial(weights.fetch_weights, env_factory=lambda: weights.static_credentials_env(session)),
    )
    worker = Worker(cfg, clients, loaders)

    def _graceful(signum: int, _frame: Any) -> None:
        logger.info("signal %s received; finishing current job then exiting", signum)
        worker.stop.set()

    signal.signal(signal.SIGTERM, _graceful)
    signal.signal(signal.SIGINT, _graceful)
    return worker.run()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
