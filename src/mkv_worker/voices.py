"""Voice profiles in S3: voices/<voice_id>/{prompt.wav, profile.json}."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError

from mkv_common.schema import validate_voice_id


class VoiceNotFound(LookupError):
    """Referenced voice_id has not been enrolled (permanent job failure)."""


@dataclass(frozen=True)
class VoiceProfile:
    voice_id: str
    transcript: str
    segment: tuple[float, float]
    source_key: str
    created_at: float


@dataclass(frozen=True)
class LoadedVoice:
    profile: VoiceProfile
    prompt_wav: Path


def prompt_key(voice_id: str) -> str:
    return f"voices/{validate_voice_id(voice_id)}/prompt.wav"


def profile_key(voice_id: str) -> str:
    return f"voices/{validate_voice_id(voice_id)}/profile.json"


class VoiceStore:
    def __init__(self, s3: Any, bucket: str, cache_dir: Path) -> None:
        self._s3, self._bucket, self._cache = s3, bucket, cache_dir

    def load(self, voice_id: str) -> LoadedVoice:
        try:
            raw = self._s3.get_object(Bucket=self._bucket, Key=profile_key(voice_id))
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("NoSuchKey", "404"):
                raise VoiceNotFound(f"voice '{voice_id}' is not enrolled") from exc
            raise
        try:
            data = json.loads(raw["Body"].read())
            profile = VoiceProfile(
                voice_id=data["voice_id"],
                transcript=data["transcript"],
                segment=(float(data["segment"][0]), float(data["segment"][1])),
                source_key=data["source_key"],
                created_at=float(data["created_at"]),
            )
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            # Not retryable: re-enroll or `mkv voice set-transcript` fixes it.
            raise VoiceNotFound(f"voice '{voice_id}' profile is corrupt; re-enroll it") from exc
        # Always re-download: transcript/prompt may be updated by `mkv voice set-transcript`.
        local = self._cache / voice_id / "prompt.wav"
        local.parent.mkdir(parents=True, exist_ok=True)
        self._s3.download_file(self._bucket, prompt_key(voice_id), str(local))
        return LoadedVoice(profile=profile, prompt_wav=local)

    def save(self, voice_id: str, prompt_wav: Path, transcript: str, segment: tuple[float, float],
             source_key: str) -> VoiceProfile:
        profile = VoiceProfile(
            voice_id=validate_voice_id(voice_id),
            transcript=transcript,
            segment=segment,
            source_key=source_key,
            created_at=time.time(),
        )
        self._s3.upload_file(str(prompt_wav), self._bucket, prompt_key(voice_id),
                             ExtraArgs={"ContentType": "audio/wav"})
        self._s3.put_object(
            Bucket=self._bucket,
            Key=profile_key(voice_id),
            Body=json.dumps(asdict(profile), ensure_ascii=False).encode("utf-8"),
            ContentType="application/json",
        )
        return profile
