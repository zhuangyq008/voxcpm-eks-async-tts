"""Fast model-weight fetch: s5cmd parallel ranged GETs from same-region S3 onto local NVMe.

The model-sync step writes ``manifest.json`` (file -> size/sha256). Here we only verify sizes:
sha256 over ~5 GB would add seconds to every cold start, and integrity was checked at sync time.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path

MANIFEST = "manifest.json"
Runner = Callable[..., "subprocess.CompletedProcess[bytes]"]
EnvFactory = Callable[[], Mapping[str, str]]
# Only what s5cmd needs is passed to the child; Pod Identity endpoint variables are excluded so
# s5cmd's (aws-sdk-go v1) chain uses the static keys, and no other pod environment leaks into it.
_CHILD_ENV_ALLOW = ("PATH", "HOME", "TMPDIR", "LANG", "AWS_REGION", "AWS_DEFAULT_REGION", "SSL_CERT_FILE")


class WeightsError(RuntimeError):
    """Weights could not be fetched or failed verification (transient for the job)."""


def s5cmd_command(bucket: str, prefix: str, dest: Path, workers: int = 64) -> list[str]:
    prefix = prefix.strip("/")
    return [
        "s5cmd",
        "--numworkers",
        str(workers),
        "--log",
        "error",
        "cp",
        "--concurrency",
        "16",
        f"s3://{bucket}/{prefix}/*",
        f"{dest}/",
    ]


def static_credentials_env(session: object) -> dict[str, str]:
    """Child-process env carrying the boto3-resolved (Pod Identity) temporary credentials.

    s5cmd is built on aws-sdk-go v1, which does not speak the EKS Pod Identity container
    credential protocol. The keys only live in the s5cmd child's environment.
    """
    creds = session.get_credentials()  # type: ignore[attr-defined]
    if creds is None:
        raise WeightsError("no AWS credentials available for s5cmd")
    frozen = creds.get_frozen_credentials()
    base = {k: os.environ[k] for k in _CHILD_ENV_ALLOW if k in os.environ}
    return {
        **base,
        "AWS_ACCESS_KEY_ID": frozen.access_key,
        "AWS_SECRET_ACCESS_KEY": frozen.secret_key,
        **({"AWS_SESSION_TOKEN": frozen.token} if frozen.token else {}),
    }


def fetch_weights(bucket: str, prefix: str, dest: Path, runner: Runner = subprocess.run,
                  check_hash: bool = False, env_factory: EnvFactory | None = None) -> float:
    """Download ``s3://bucket/prefix/*`` into ``dest`` and verify the manifest. Returns seconds taken.

    ``check_hash`` additionally verifies sha256 (used for pickle-based checkpoints such as SenseVoice model.pt).
    """
    if is_complete(dest, check_hash):
        return 0.0
    dest.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    env = dict(env_factory()) if env_factory else None  # resolved per call so credentials are fresh
    result = runner(s5cmd_command(bucket, prefix, dest), capture_output=True, check=False, timeout=900, env=env)
    if result.returncode != 0:
        raise WeightsError(f"s5cmd failed: {result.stderr.decode('utf-8', 'replace')[-500:]}")
    verify_manifest(dest, check_hash)
    return time.monotonic() - started


def is_complete(dest: Path, check_hash: bool = False) -> bool:
    try:
        verify_manifest(dest, check_hash)
    except WeightsError:
        return False
    return True


def verify_manifest(dest: Path, check_hash: bool = False) -> dict[str, dict[str, int | str]]:
    manifest_path = dest / MANIFEST
    if not manifest_path.is_file():
        raise WeightsError(f"missing {MANIFEST} in {dest}")
    files = json.loads(manifest_path.read_text())["files"]
    for name, meta in files.items():
        path = (dest / name).resolve()
        if dest.resolve() not in path.parents:
            raise WeightsError(f"manifest entry escapes destination: {name}")
        if not path.is_file() or path.stat().st_size != int(meta["size"]):
            raise WeightsError(f"size mismatch for {name}")
        if check_hash and _sha256(path) != meta["sha256"]:
            raise WeightsError(f"sha256 mismatch for {name}")
    return files


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
