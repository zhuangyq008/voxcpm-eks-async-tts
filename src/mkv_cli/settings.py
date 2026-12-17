"""CLI settings discovered from the CloudFormation stack outputs and cached locally."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_REGION = "ap-southeast-5"
DEFAULT_STACK = "MakeYourVoice"
CONFIG_PATH = Path(os.environ.get("MKV_CONFIG", Path.home() / ".config" / "mkv" / "config.json"))
OUTPUT_KEYS = {"ApiUrl": "api_url", "BucketName": "bucket"}


class SettingsError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    region: str
    api_url: str
    bucket: str


def discover(cfn: Any, stack: str, region: str) -> Settings:
    try:
        outputs = cfn.describe_stacks(StackName=stack)["Stacks"][0].get("Outputs", [])
    except Exception as exc:
        raise SettingsError(f"cannot read stack {stack} in {region}: {exc}") from exc
    found = {OUTPUT_KEYS[o["OutputKey"]]: o["OutputValue"] for o in outputs if o["OutputKey"] in OUTPUT_KEYS}
    missing = set(OUTPUT_KEYS.values()) - found.keys()
    if missing:
        raise SettingsError(f"stack {stack} is missing outputs: {', '.join(sorted(missing))}")
    return Settings(region=region, api_url=found["api_url"].rstrip("/"), bucket=found["bucket"])


def save(settings: Settings, path: Path = CONFIG_PATH) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(asdict(settings), indent=2))
    path.chmod(0o600)  # in case the file pre-existed with wider permissions


def load(path: Path = CONFIG_PATH) -> Settings | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    return Settings(region=data["region"], api_url=data["api_url"], bucket=data["bucket"])
