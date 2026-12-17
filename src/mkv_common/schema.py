"""Job request schema shared by the API Lambdas, the GPU worker and the CLI.

All external input is validated here (fail fast, explicit allow-lists).
Every value object is a frozen dataclass so it can be passed around safely.
"""

from __future__ import annotations

import json
import re
import unicodedata
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Literal

MAX_TEXT_CHARS = 2000
MAX_STYLE_CHARS = 200
MAX_TRANSCRIPT_CHARS = 1000
CFG_RANGE = (1.0, 3.0)
TIMESTEPS_RANGE = (4, 30)
PAUSE_MS_RANGE = (0, 3000)
SEGMENT_MIN_S = 3.0
SEGMENT_MAX_S = 60.0

VOICE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")
JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
UPLOAD_KEY_RE = re.compile(r"^uploads/[0-9a-f]{32}/source\.(m4a|wav|mp3|flac|ogg)$")
FORBIDDEN_STYLE_CHARS = set("()（）")

JobType = Literal["tts", "enroll"]


class ValidationError(ValueError):
    """Raised when a request does not satisfy the schema."""


@dataclass(frozen=True)
class TtsParams:
    text: str
    voice_id: str | None = None
    style: str | None = None
    cfg_value: float = 2.0
    inference_timesteps: int = 10
    normalize: bool = True
    sentence_pause_ms: int = 0


@dataclass(frozen=True)
class EnrollParams:
    voice_id: str
    source_key: str
    start_s: float | None = None
    end_s: float | None = None
    transcript: str | None = None


@dataclass(frozen=True)
class JobRequest:
    type: JobType
    params: TtsParams | EnrollParams

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, **{k: v for k, v in asdict(self.params).items() if v is not None}}


@dataclass(frozen=True)
class JobMessage:
    """Body of the SQS message consumed by the worker."""

    job_id: str
    request: JobRequest
    submitted_at: float

    def to_json(self) -> str:
        return json.dumps(
            {"job_id": self.job_id, "submitted_at": self.submitted_at, "request": self.request.to_dict()},
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, raw: str) -> JobMessage:
        try:
            data = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValidationError("message is not valid JSON") from exc
        if not isinstance(data, dict) or not {"job_id", "submitted_at", "request"} <= data.keys():
            raise ValidationError("message missing required fields")
        submitted_at = data["submitted_at"]
        if not _is_number(submitted_at):
            raise ValidationError("submitted_at must be a number")
        return cls(
            job_id=validate_job_id(data["job_id"]),
            request=parse_job_request(data["request"]),
            submitted_at=float(submitted_at),
        )


def new_job_id() -> str:
    return uuid.uuid4().hex


def validate_job_id(value: Any) -> str:
    if not isinstance(value, str) or not JOB_ID_RE.fullmatch(value):
        raise ValidationError("invalid job_id")
    return value


def validate_voice_id(value: Any) -> str:
    if not isinstance(value, str) or not VOICE_ID_RE.fullmatch(value):
        raise ValidationError("voice_id must match ^[a-z0-9][a-z0-9-]{0,31}$")
    return value


def validate_transcript(value: Any) -> str:
    return _clean_text(value, "transcript", MAX_TRANSCRIPT_CHARS)


def parse_job_request(payload: Any) -> JobRequest:
    if not isinstance(payload, dict):
        raise ValidationError("request body must be a JSON object")
    job_type = payload.get("type")
    fields = {k: v for k, v in payload.items() if k != "type"}
    if job_type == "tts":
        return JobRequest(type="tts", params=_parse_tts(fields))
    if job_type == "enroll":
        return JobRequest(type="enroll", params=_parse_enroll(fields))
    raise ValidationError("type must be 'tts' or 'enroll'")


# --------------------------------------------------------------------------- #
# internals
# --------------------------------------------------------------------------- #
def _parse_tts(fields: dict[str, Any]) -> TtsParams:
    _reject_unknown(fields, TtsParams)
    voice_id = fields.get("voice_id")
    style = fields.get("style")
    return TtsParams(
        text=_clean_text(fields.get("text"), "text", MAX_TEXT_CHARS),
        voice_id=None if voice_id is None else validate_voice_id(voice_id),
        style=None if style is None else _validate_style(style),
        cfg_value=_number_in_range(fields.get("cfg_value", 2.0), "cfg_value", CFG_RANGE),
        inference_timesteps=_int_in_range(fields.get("inference_timesteps", 10), "inference_timesteps", TIMESTEPS_RANGE),
        normalize=_bool(fields.get("normalize", True), "normalize"),
        sentence_pause_ms=_int_in_range(fields.get("sentence_pause_ms", 0), "sentence_pause_ms", PAUSE_MS_RANGE),
    )


def _parse_enroll(fields: dict[str, Any]) -> EnrollParams:
    _reject_unknown(fields, EnrollParams)
    source_key = fields.get("source_key")
    if not isinstance(source_key, str) or not UPLOAD_KEY_RE.fullmatch(source_key):
        raise ValidationError("source_key must be uploads/<job_id>/source.<m4a|wav|mp3|flac|ogg>")
    start_s, end_s = fields.get("start_s"), fields.get("end_s")
    if (start_s is None) != (end_s is None):
        raise ValidationError("start_s and end_s must be given together")
    if start_s is not None:
        start_s = _number_in_range(start_s, "start_s", (0.0, 3600.0))
        end_s = _number_in_range(end_s, "end_s", (0.0, 3600.0))
        if not SEGMENT_MIN_S <= end_s - start_s <= SEGMENT_MAX_S:
            raise ValidationError(f"segment length must be between {SEGMENT_MIN_S} and {SEGMENT_MAX_S} seconds")
    transcript = fields.get("transcript")
    return EnrollParams(
        voice_id=validate_voice_id(fields.get("voice_id")),
        source_key=source_key,
        start_s=start_s,
        end_s=end_s,
        transcript=None if transcript is None else _clean_text(transcript, "transcript", MAX_TRANSCRIPT_CHARS),
    )


def _reject_unknown(fields: dict[str, Any], cls: type) -> None:
    unknown = set(fields) - set(cls.__dataclass_fields__)
    if unknown:
        raise ValidationError(f"unknown field(s): {', '.join(sorted(unknown))}")


def _clean_text(value: Any, name: str, max_chars: int) -> str:
    if not isinstance(value, str):
        raise ValidationError(f"{name} must be a string")
    cleaned = "".join(ch for ch in value if ch in "\n\t" or unicodedata.category(ch)[0] != "C").strip()
    if not cleaned:
        raise ValidationError(f"{name} must not be empty")
    if len(cleaned) > max_chars:
        raise ValidationError(f"{name} exceeds {max_chars} characters")
    return cleaned


def _validate_style(value: Any) -> str:
    style = _clean_text(value, "style", MAX_STYLE_CHARS)
    if FORBIDDEN_STYLE_CHARS & set(style):
        raise ValidationError("style must not contain parentheses")
    return style


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _number_in_range(value: Any, name: str, bounds: tuple[float, float]) -> float:
    if not _is_number(value) or not bounds[0] <= value <= bounds[1]:
        raise ValidationError(f"{name} must be a number in [{bounds[0]}, {bounds[1]}]")
    return float(value)


def _int_in_range(value: Any, name: str, bounds: tuple[int, int]) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not bounds[0] <= value <= bounds[1]:
        raise ValidationError(f"{name} must be an integer in [{bounds[0]}, {bounds[1]}]")
    return value


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValidationError(f"{name} must be a boolean")
    return value
