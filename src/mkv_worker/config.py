"""Worker configuration from environment variables (validated at startup)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

REQUIRED = ("QUEUE_URL", "DLQ_URL", "TABLE_NAME", "BUCKET_NAME", "TOPIC_ARN", "API_BASE_URL", "MODEL_PREFIX",
            "ASR_PREFIX")


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class WorkerConfig:
    queue_url: str
    dlq_url: str
    table_name: str
    bucket: str
    topic_arn: str
    api_base_url: str
    model_prefix: str
    asr_prefix: str
    model_root: Path = Path("/models")
    idle_timeout_s: int = 600
    first_message_wait_s: int = 60
    wait_time_s: int = 20
    max_attempts: int = 3
    optimize: bool = True
    compile_cache_key: str | None = None
    link_ttl_s: int = 3 * 24 * 3600
    node_name: str = "unknown"
    max_lifetime_s: int = 6600          # stop claiming before the Job's activeDeadlineSeconds (7200)
    visibility_s: int = 900             # SQS visibility re-armed by the heartbeat while a job runs
    heartbeat_s: int = 300

    @property
    def compile_cache_staging_key(self) -> str | None:
        """Workers never overwrite the trusted cache; they upload a candidate for manual promotion."""
        if not self.compile_cache_key:
            return None
        return self.compile_cache_key.replace("compile-cache/", "compile-cache-staging/", 1)

    @property
    def tts_dir(self) -> Path:
        return self.model_root / "voxcpm2"

    @property
    def asr_dir(self) -> Path:
        return self.model_root / "sensevoice"

    @property
    def inductor_cache_dir(self) -> Path:
        return self.model_root / "inductor-cache"

    @property
    def work_dir(self) -> Path:
        return self.model_root / "work"

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> WorkerConfig:
        missing = [k for k in REQUIRED if not env.get(k)]
        if missing:
            raise ConfigError(f"missing required environment variables: {', '.join(missing)}")
        api = env["API_BASE_URL"].rstrip("/")
        if not api.startswith("https://"):
            raise ConfigError("API_BASE_URL must be https")
        return cls(
            queue_url=env["QUEUE_URL"],
            dlq_url=env["DLQ_URL"],
            table_name=env["TABLE_NAME"],
            bucket=env["BUCKET_NAME"],
            topic_arn=env["TOPIC_ARN"],
            api_base_url=api,
            model_prefix=env["MODEL_PREFIX"],
            asr_prefix=env["ASR_PREFIX"],
            model_root=Path(env.get("MODEL_ROOT", "/models")),
            idle_timeout_s=_int(env, "IDLE_TIMEOUT_S", 600, 30, 3600),
            first_message_wait_s=_int(env, "FIRST_MESSAGE_WAIT_S", 60, 0, 600),
            wait_time_s=_int(env, "SQS_WAIT_S", 20, 1, 20),
            max_attempts=_int(env, "MAX_ATTEMPTS", 3, 1, 10),
            optimize=env.get("OPTIMIZE", "true").lower() == "true",
            compile_cache_key=env.get("COMPILE_CACHE_KEY") or None,
            node_name=env.get("NODE_NAME", "unknown"),
            max_lifetime_s=_int(env, "MAX_LIFETIME_S", 6600, 300, 86400),
        )


def _int(env: Mapping[str, str], key: str, default: int, lo: int, hi: int) -> int:
    raw = env.get(key)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be an integer") from exc
    if not lo <= value <= hi:
        raise ConfigError(f"{key} must be within [{lo}, {hi}]")
    return value
