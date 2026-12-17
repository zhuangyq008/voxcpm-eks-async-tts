"""Persist the torch.compile / Inductor cache in S3 so later cold starts skip kernel compilation."""

from __future__ import annotations

import logging
import tarfile
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError

logger = logging.getLogger("mkv.compile_cache")
MAX_ARCHIVE_BYTES = 2 * 1024**3
MAX_EXTRACTED_BYTES = 4 * 1024**3
MAX_MEMBERS = 200_000


class CacheError(RuntimeError):
    pass


def restore(s3: Any, bucket: str, key: str, cache_dir: Path) -> bool:
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    archive = cache_dir.parent / "compile-cache.tar.gz"
    try:
        s3.download_file(bucket, key, str(archive))
    except ClientError as exc:
        if exc.response["Error"]["Code"] in ("404", "NoSuchKey"):
            logger.info("no compile cache at s3://%s/%s", bucket, key)
            return False
        raise
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        if len(members) > MAX_MEMBERS or sum(m.size for m in members) > MAX_EXTRACTED_BYTES:
            raise CacheError("compile cache archive exceeds extraction limits")
        tar.extractall(cache_dir, members=members, filter="data")  # blocks abs paths / traversal / devices
    archive.unlink(missing_ok=True)
    logger.info("restored compile cache from s3://%s/%s", bucket, key)
    return True


def save(s3: Any, bucket: str, key: str, cache_dir: Path) -> bool:
    if not cache_dir.is_dir() or not any(cache_dir.iterdir()):
        return False
    archive = cache_dir.parent / "compile-cache-upload.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(cache_dir, arcname=".")
    if archive.stat().st_size > MAX_ARCHIVE_BYTES:
        logger.warning("compile cache too large (%d bytes), not uploading", archive.stat().st_size)
        archive.unlink(missing_ok=True)
        return False
    s3.upload_file(str(archive), bucket, key)
    archive.unlink(missing_ok=True)
    logger.info("saved compile cache to s3://%s/%s", bucket, key)
    return True
