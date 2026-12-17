"""Notification texts shared by the GPU worker and the DLQ Lambda."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Notification:
    subject: str
    body: str


def job_failed(job_id: str, job_type: str, error: str) -> Notification:
    body = (
        f"任务失败 ❌\n\n任务: {job_id}\n类型: {job_type}\n原因: {error[:500]}\n\n"
        f"查看详情: mkv status {job_id}\n"
    )
    return Notification(subject=f"[make-your-voice] 任务失败 {job_id[:8]}", body=body)
