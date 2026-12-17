"""Test doubles for the GPU engines and SQS (moto's long-poll would slow tests down)."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np


class FakeEngine:
    sample_rate = 48000

    def __init__(self, fail_with: Exception | None = None) -> None:
        self.calls: list[dict] = []
        self.fail_with = fail_with

    def synthesize(self, text, *, prompt_wav, prompt_text, reference_wav, cfg_value, inference_timesteps,
                   normalize):
        if self.fail_with:
            raise self.fail_with
        self.calls.append(
            {"text": text, "prompt_wav": prompt_wav, "prompt_text": prompt_text, "reference_wav": reference_wav,
             "cfg_value": cfg_value, "inference_timesteps": inference_timesteps, "normalize": normalize}
        )
        return np.full(self.sample_rate // 2, 0.1, dtype=np.float32)  # 0.5 s


class FakeAsr:
    def __init__(self, text: str = "大家好，我是测试。") -> None:
        self.text = text
        self.calls: list[Path] = []

    def transcribe(self, wav: Path) -> str:
        self.calls.append(wav)
        return self.text


class FakeSqs:
    def __init__(self, bodies: list[str] | None = None, receive_counts: list[int] | None = None) -> None:
        self._ids = itertools.count()
        self.queue: list[dict] = []
        self.deleted: list[str] = []
        self.visibility: list[tuple[str, int]] = []
        self.sent: list[tuple[str, str]] = []
        for body, count in zip(bodies or [], receive_counts or itertools.repeat(1)):
            self.push(body, count)

    def push(self, body: str, receive_count: int = 1) -> None:
        rid = f"r{next(self._ids)}"
        self.queue.append({"ReceiptHandle": rid, "Body": body,
                           "Attributes": {"ApproximateReceiveCount": str(receive_count)}})

    def receive_message(self, **kwargs):
        return {"Messages": [self.queue.pop(0)]} if self.queue else {}

    def delete_message(self, QueueUrl, ReceiptHandle):
        self.deleted.append(ReceiptHandle)

    def change_message_visibility(self, QueueUrl, ReceiptHandle, VisibilityTimeout):
        self.visibility.append((ReceiptHandle, VisibilityTimeout))

    def send_message(self, QueueUrl, MessageBody):
        self.sent.append((QueueUrl, MessageBody))
