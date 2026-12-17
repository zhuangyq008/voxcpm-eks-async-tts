"""Business logic for one job: TTS synthesis or voice enrollment."""

from __future__ import annotations

import logging
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from mkv_common.schema import EnrollParams, JobMessage, TtsParams, ValidationError
from mkv_common.tokens import generate_download_token
from mkv_worker import audio, notifier
from mkv_worker.config import WorkerConfig
from mkv_worker.jobstore import JobStore
from mkv_worker.voices import LoadedVoice, VoiceNotFound, VoiceStore

logger = logging.getLogger("mkv.processor")

PROMPT_SR = 16000
PREVIEW_TEXT = "大家好，这是我的声音克隆测试。This is a quick test of my cloned voice, 听起来像我吗？"
Outcome = Literal["done", "failed", "skipped"]


class PermanentJobError(RuntimeError):
    """Retrying will not help (bad input)."""


PERMANENT_ERRORS = (PermanentJobError, ValidationError, audio.AudioError, VoiceNotFound)


class TtsEngine(Protocol):
    sample_rate: int

    def synthesize(self, text: str, *, prompt_wav: Path | None, prompt_text: str | None,
                   reference_wav: Path | None, cfg_value: float, inference_timesteps: int,
                   normalize: bool) -> np.ndarray: ...


class Asr(Protocol):
    def transcribe(self, wav: Path) -> str: ...


@dataclass(frozen=True)
class BootInfo:
    worker_started_at: float
    node: dict[str, str]
    phases: dict[str, float] = field(default_factory=dict)  # weights_s, model_load_s


@dataclass(frozen=True)
class Deps:
    cfg: WorkerConfig
    store: JobStore
    notify: notifier.Notifier
    voices: VoiceStore
    s3: Any
    engine: Callable[[], TtsEngine]
    asr: Callable[[], tuple[Asr, float]]  # returns (asr, load_seconds)


class JobProcessor:
    def __init__(self, deps: Deps, boot: BootInfo) -> None:
        self._d, self._boot = deps, boot
        self._served = 0

    def handle(self, msg: JobMessage, attempt: int) -> Outcome:
        if not self._d.store.mark_running(msg.job_id, attempt, self._boot.node):
            logger.info("skip job_id=%s (terminal or unknown)", msg.job_id)
            return "skipped"
        timings = self._boot_timings(msg)
        self._served += 1
        try:
            if isinstance(msg.request.params, TtsParams):
                finished = self._tts(msg, msg.request.params, timings)
            else:
                finished = self._enroll(msg, msg.request.params, timings)
        except PERMANENT_ERRORS as exc:
            logger.warning("permanent failure job_id=%s: %s", msg.job_id, exc)
            self.fail(msg, str(exc), timings)
            return "failed"
        finally:
            shutil.rmtree(self._work(msg), ignore_errors=True)
        return "done" if finished else "skipped"

    def fail(self, msg: JobMessage, error: str, timings: dict[str, float]) -> None:
        """Best effort: never raises, never overwrites DONE, notifies only on an actual transition."""
        try:
            if self._d.store.mark_failed(msg.job_id, error, timings):
                self._notify(notifier.job_failed(msg.job_id, msg.request.type, error))
        except Exception:
            logger.exception("could not record failure for job_id=%s", msg.job_id)

    # ------------------------------------------------------------------ #
    def _notify(self, note: notifier.Notification) -> None:
        try:
            self._d.notify.send(note)
        except Exception:
            logger.exception("notification failed: %s", note.subject)

    def _work(self, msg: JobMessage) -> Path:
        return self._d.cfg.work_dir / msg.job_id

    def _boot_timings(self, msg: JobMessage) -> dict[str, float]:
        """Only the job that triggered this worker (first served, submitted before boot) is a cold start."""
        if self._served > 0 or msg.submitted_at >= self._boot.worker_started_at:
            return {}
        return {"queue_to_worker_s": self._boot.worker_started_at - msg.submitted_at, **self._boot.phases}

    def _tts(self, msg: JobMessage, p: TtsParams, timings: dict[str, float]) -> bool:
        sentences = audio.split_sentences(p.text) if p.sentence_pause_ms > 0 else [p.text]
        if not sentences or not any(audio.has_words(s) for s in sentences):
            raise PermanentJobError("text has no speakable content")
        voice = self._d.voices.load(p.voice_id) if p.voice_id else None
        engine = self._d.engine()
        started = time.monotonic()
        chunks = [self._synth(engine, s, p, voice) for s in sentences]
        wav = audio.concat_with_silence(chunks, engine.sample_rate, p.sentence_pause_ms)
        timings["inference_s"] = time.monotonic() - started
        published = self._publish_audio(msg, wav, engine.sample_rate, timings, {})
        if published is None:
            return False
        duration, link = published
        self._notify(notifier.tts_done(msg.job_id, p.text, duration, link, timings, self._node_label(),
                                       cold="queue_to_worker_s" in timings))
        return True

    def _synth(self, engine: TtsEngine, sentence: str, p: TtsParams, voice: LoadedVoice | None) -> np.ndarray:
        text = f"({p.style}){sentence}" if p.style else sentence
        common = {"cfg_value": p.cfg_value, "inference_timesteps": p.inference_timesteps, "normalize": p.normalize}
        if voice is None:
            return engine.synthesize(text, prompt_wav=None, prompt_text=None, reference_wav=None, **common)
        if p.style:
            # Controllable cloning: isolated reference only, so the style instruction can steer delivery.
            return engine.synthesize(text, prompt_wav=None, prompt_text=None, reference_wav=voice.prompt_wav, **common)
        # Ultimate cloning: continuation from prompt + transcript, plus isolated reference for similarity.
        return engine.synthesize(text, prompt_wav=voice.prompt_wav, prompt_text=voice.profile.transcript,
                                 reference_wav=voice.prompt_wav, **common)

    def _enroll(self, msg: JobMessage, p: EnrollParams, timings: dict[str, float]) -> bool:
        work = self._work(msg)
        work.mkdir(parents=True, exist_ok=True)
        source = work / Path(p.source_key).name
        self._d.s3.download_file(self._d.cfg.bucket, p.source_key, str(source))
        x = audio.decode_to_mono(source, PROMPT_SR)
        segment = (p.start_s, p.end_s) if p.start_s is not None else audio.choose_segment(x, PROMPT_SR)
        prompt = work / "prompt.wav"
        audio.write_wav(prompt, audio.extract(x, PROMPT_SR, segment[0], segment[1]), PROMPT_SR)

        transcript = p.transcript
        if transcript is None:
            asr, load_s = self._d.asr()
            started = time.monotonic()
            transcript = asr.transcribe(prompt)
            timings["asr_s"] = load_s + time.monotonic() - started
            if not transcript:
                raise PermanentJobError("ASR returned an empty transcript; please pass --transcript")

        self._d.voices.save(p.voice_id, prompt, transcript, segment, p.source_key)
        engine = self._d.engine()
        started = time.monotonic()
        preview = engine.synthesize(PREVIEW_TEXT, prompt_wav=prompt, prompt_text=transcript, reference_wav=prompt,
                                    cfg_value=2.0, inference_timesteps=10, normalize=True)
        timings["inference_s"] = time.monotonic() - started
        published = self._publish_audio(msg, preview, engine.sample_rate, timings,
                                        {"voice_id": p.voice_id, "transcript": transcript})
        if published is None:
            return False
        self._notify(notifier.enroll_done(msg.job_id, p.voice_id, segment, transcript, published[1], timings))
        return True

    def _publish_audio(self, msg: JobMessage, wav: np.ndarray, sr: int, timings: dict[str, float],
                       extra: dict[str, Any]) -> tuple[float, str] | None:
        """Upload the wav and mark DONE. None if a concurrent run already completed the job."""
        local = self._work(msg) / "output.wav"
        local.parent.mkdir(parents=True, exist_ok=True)
        audio.write_wav(local, wav, sr)
        key = f"outputs/{msg.job_id}.wav"
        self._d.s3.upload_file(str(local), self._d.cfg.bucket, key, ExtraArgs={"ContentType": "audio/wav"})

        token, digest = generate_download_token()
        duration = len(wav) / sr
        timings["total_s"] = time.time() - msg.submitted_at
        done = self._d.store.mark_done(
            msg.job_id,
            {
                "result_key": key,
                "result_duration_s": float(duration),
                "dl_token_hash": digest,
                "dl_expires_at": int(time.time()) + self._d.cfg.link_ttl_s,
                "instance_type": self._node_label(),
                **extra,
            },
            timings,
        )
        if not done:
            logger.info("job_id=%s already completed by another run; not notifying", msg.job_id)
            return None
        return duration, f"{self._d.cfg.api_base_url}/dl/{msg.job_id}/{token}"

    def _node_label(self) -> str:
        n = self._boot.node
        return f"{n.get('instance_hint', '?')} / {n.get('gpu', '?')}"
