"""SNS e-mail notifications (plain text)."""

from __future__ import annotations

from typing import Any

from mkv_common.messages import Notification, job_failed

__all__ = ["Notification", "Notifier", "enroll_done", "job_failed", "tts_done"]

TIMING_LABELS = (
    ("queue_to_worker_s", "排队→Worker 启动 (含节点+镜像)"),
    ("weights_s", "权重下载 (S3→NVMe)"),
    ("model_load_s", "模型加载"),
    ("asr_s", "ASR 转写"),
    ("inference_s", "推理"),
    ("total_s", "端到端总耗时"),
)


def _fmt_timings(timings: dict[str, float]) -> str:
    lines = [f"  - {label}: {timings[key]:.1f}s" for key, label in TIMING_LABELS if key in timings]
    return "\n".join(lines) if lines else "  (n/a)"


def _snippet(text: str, n: int = 60) -> str:
    return text if len(text) <= n else text[:n] + "…"


def tts_done(job_id: str, text: str, duration_s: float, link: str, timings: dict[str, float], node: str,
             cold: bool) -> Notification:
    body = (
        f"语音合成完成 ✅\n\n任务: {job_id}\n文本: {_snippet(text)}\n音频时长: {duration_s:.1f}s\n"
        f"运行节点: {node}  ({'冷启动' if cold else '热启动'})\n\n下载 (3 天内有效，可多次打开):\n{link}\n\n"
        f"耗时分解:\n{_fmt_timings(timings)}\n"
    )
    return Notification(subject=f"[make-your-voice] TTS 完成 {job_id[:8]}", body=body)


def enroll_done(job_id: str, voice_id: str, segment: tuple[float, float], transcript: str, link: str,
                timings: dict[str, float]) -> Notification:
    body = (
        f"声音注册完成 ✅\n\n声音 ID: {voice_id}\n参考片段: {segment[0]:.2f}s – {segment[1]:.2f}s\n\n"
        f"ASR 逐字稿 (请核对，逐字稿越准确克隆越像):\n{transcript}\n\n"
        f"如需修正:\n  mkv voice set-transcript {voice_id} \"<正确的逐字稿>\"\n\n"
        f"试听样例 (3 天内有效):\n{link}\n\n耗时分解:\n{_fmt_timings(timings)}\n"
    )
    return Notification(subject=f"[make-your-voice] 声音 {voice_id} 注册完成", body=body)


class Notifier:
    def __init__(self, sns: Any, topic_arn: str) -> None:
        self._sns, self._topic_arn = sns, topic_arn

    def send(self, note: Notification) -> None:
        # SNS subject: <=100 chars, ASCII-safe chars recommended but UTF-8 allowed for e-mail.
        self._sns.publish(TopicArn=self._topic_arn, Subject=note.subject[:100], Message=note.body)
