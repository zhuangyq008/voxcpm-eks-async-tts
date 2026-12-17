#!/usr/bin/env bash
# Build the linux/amd64 worker image and push it to ECR (immutable tag = git short sha + UTC timestamp).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REGION=ap-southeast-5
REPO_URI=$(aws cloudformation describe-stacks --region "$REGION" --stack-name MakeYourVoice \
  --query "Stacks[0].Outputs[?OutputKey=='RepositoryUri'].OutputValue" --output text)
TAG="${1:-$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo dev)-$(date -u +%Y%m%d%H%M)}"
aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "${REPO_URI%%/*}" >/dev/null
META=$(mktemp); trap 'rm -f "$META"' EXIT
docker buildx build --platform linux/amd64 -f "$ROOT/worker/Dockerfile" -t "$REPO_URI:$TAG" \
  --metadata-file "$META" --push "$ROOT"
DIGEST=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["containerimage.digest"])' "$META")
[[ "$DIGEST" =~ ^sha256:[0-9a-f]{64}$ ]] || { echo "bad digest: $DIGEST" >&2; exit 1; }
# Cross-check that ECR has the same digest for the tag we just pushed.
ECR_DIGEST=$(aws ecr describe-images --region "$REGION" --repository-name make-your-voice/tts-worker \
  --image-ids imageTag="$TAG" --query 'imageDetails[0].imageDigest' --output text)
[[ "$ECR_DIGEST" == "$DIGEST" ]] || { echo "digest mismatch: build=$DIGEST ecr=$ECR_DIGEST" >&2; exit 1; }
echo "$TAG" > "$ROOT/k8s/.image-tag"
echo "$DIGEST" > "$ROOT/k8s/.image-digest"
echo "pushed $REPO_URI:$TAG ($DIGEST)"
