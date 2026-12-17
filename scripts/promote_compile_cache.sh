#!/usr/bin/env bash
# Promote a worker-produced torch.compile cache from the staging prefix (worker-writable) to the
# trusted prefix (worker read-only). Run by a human after inspecting the archive.
# usage: promote_compile_cache.sh <image-tag>
set -euo pipefail
REGION=ap-southeast-5
TAG="${1:?usage: promote_compile_cache.sh <image-tag>}"
[[ "$TAG" =~ ^[A-Za-z0-9._-]{1,64}$ ]] || { echo "invalid tag" >&2; exit 2; }
BUCKET=$(aws cloudformation describe-stacks --region "$REGION" --stack-name MakeYourVoice \
  --query "Stacks[0].Outputs[?OutputKey=='BucketName'].OutputValue" --output text)
SRC="s3://$BUCKET/compile-cache-staging/l4/$TAG.tar.gz"
DST="s3://$BUCKET/compile-cache/l4/$TAG.tar.gz"
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
aws s3 cp --region "$REGION" "$SRC" "$WORK/cache.tar.gz"
REMOTE_LEN=$(aws s3api head-object --region "$REGION" --bucket "$BUCKET" \
  --key "compile-cache-staging/l4/$TAG.tar.gz" --query ContentLength --output text)
LOCAL_LEN=$(stat -c %s "$WORK/cache.tar.gz")
[[ "$REMOTE_LEN" == "$LOCAL_LEN" ]] || { echo "size mismatch remote=$REMOTE_LEN local=$LOCAL_LEN" >&2; exit 1; }
# Inspect: only regular files/dirs, no absolute paths, no "..", within worker extraction limits.
# The archive contains executable artifacts (.so/.py/.cubin) that the worker will load, so show
# what is inside and leave the full listing for review before anything is promoted.
LISTING="$(pwd)/compile-cache-$TAG.files.txt"
python3 -I - "$WORK/cache.tar.gz" "$LISTING" <<'PY'
import collections, sys, tarfile
from pathlib import PurePosixPath
total, exts = 0, collections.Counter()
with tarfile.open(sys.argv[1], "r:gz") as tar:
    members = tar.getmembers()
    for m in members:
        if not (m.isfile() or m.isdir()):
            sys.exit(f"refusing: non-regular member {m.name}")
        if m.name.startswith("/") or ".." in m.name.split("/"):
            sys.exit(f"refusing: unsafe path {m.name}")
        if m.isfile():
            total += m.size
            exts[PurePosixPath(m.name).suffix or "<none>"] += 1
if total > 4 * 2**30 or len(members) > 200_000:
    sys.exit("refusing: exceeds worker extraction limits")
with open(sys.argv[2], "w") as out:
    out.writelines(f"{m.size:>12} {m.name}\n" for m in sorted(members, key=lambda m: m.name) if m.isfile())
print(f"{len(members)} members, {total / 2**20:.1f} MiB uncompressed")
print("by extension:", ", ".join(f"{e}={n}" for e, n in exts.most_common()))
print(f"full listing: {sys.argv[2]}")
PY
echo "sha256: $(sha256sum "$WORK/cache.tar.gz" | cut -d' ' -f1)  size: $LOCAL_LEN"
echo "Only promote a cache produced by a run whose jobs you submitted yourself."
read -r -p "promote to $DST? [y/N] " answer
[[ "$answer" == "y" ]] || { echo "aborted"; exit 1; }
aws s3 cp --region "$REGION" "$WORK/cache.tar.gz" "$DST"
echo "promoted $DST"
