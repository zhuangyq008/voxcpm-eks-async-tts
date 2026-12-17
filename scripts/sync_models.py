#!/usr/bin/env python3
"""One-off: mirror pinned Hugging Face model revisions into the project bucket with a size+sha256 manifest.

    s3://<bucket>/models/voxcpm2/<rev>/{model.safetensors, audiovae.pth, ..., manifest.json}
    s3://<bucket>/models/sensevoice/<rev>/{model.pt, config.yaml, ..., manifest.json}

The worker verifies sizes from the manifest on every cold start; sha256 is checked here, once,
against the LFS oids published by the Hub.

usage: sync_models.py --bucket <name> [--workdir /path/with/space]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

MODELS = {
    "voxcpm2": ("openbmb/VoxCPM2", "7936080b41163874f38610f46f438e2c0757f9fd", None),
    # only what funasr needs to load SenseVoiceSmall offline
    "sensevoice": ("FunAudioLLM/SenseVoiceSmall", "4fc3c8672be577c524b60dc91b119a70f164ded1",
                   ["model.pt", "config.yaml", "configuration.json", "am.mvn", "chn_jpn_yue_eng_ko_spectok.bpe.model"]),
}
SKIP = {".gitattributes", "README.md", "README_zh.md", "README_ja.md"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_lfs_hashes(repo: str, rev: str) -> dict[str, str]:
    info = HfApi().model_info(repo, revision=rev, files_metadata=True)
    return {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs is not None}


def sync(name: str, repo: str, rev: str, allow: list[str] | None, bucket: str, workdir: Path) -> None:
    local = Path(snapshot_download(repo, revision=rev, allow_patterns=allow, local_dir=workdir / name))
    lfs = expected_lfs_hashes(repo, rev)
    files: dict[str, dict[str, int | str]] = {}
    for path in sorted(p for p in local.rglob("*") if p.is_file() and ".cache" not in p.parts):
        rel = path.relative_to(local).as_posix()
        if rel in SKIP or rel == "manifest.json":
            continue
        digest = sha256(path)
        if rel in lfs and lfs[rel] != digest:
            raise SystemExit(f"sha256 mismatch for {repo}/{rel}")
        files[rel] = {"size": path.stat().st_size, "sha256": digest}
        print(f"  {rel:45s} {path.stat().st_size / 1e6:9.1f} MB  {'lfs-verified' if rel in lfs else ''}")
    (local / "manifest.json").write_text(json.dumps({"repo": repo, "revision": rev, "files": files}, indent=2))
    dest = f"s3://{bucket}/models/{name}/{rev}/"
    excludes = [arg for p in (".cache/*", *SKIP) for arg in ("--exclude", p)]
    subprocess.run(["aws", "s3", "sync", str(local), dest, "--only-show-errors", *excludes], check=True)
    print(f"uploaded {name} -> {dest}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--workdir", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.workdir) as tmp:
        for name, (repo, rev, allow) in MODELS.items():
            print(f"== {name}: {repo}@{rev[:8]}")
            sync(name, repo, rev, allow, args.bucket, Path(tmp))
    return 0


if __name__ == "__main__":
    sys.exit(main())
