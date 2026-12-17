#!/usr/bin/env bash
# Render and apply the make-your-voice Kubernetes resources to EKS qwen-vl (isolated kubeconfig).
# usage: deploy_k8s.sh [--restart-keda] [--optimize true|false]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export KUBECONFIG="$ROOT/.kube-qwen-vl"
RESTART_KEDA=false; OPTIMIZE=true
while [[ $# -gt 0 ]]; do
  case "$1" in
    --restart-keda) RESTART_KEDA=true; shift ;;
    --optimize) OPTIMIZE="$2"; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done
[[ "$(kubectl config current-context)" == *":cluster/qwen-vl" ]] || { echo "kubeconfig is not qwen-vl" >&2; exit 1; }
TAG=$(cat "$ROOT/k8s/.image-tag"); DIGEST=$(cat "$ROOT/k8s/.image-digest")
"$ROOT/.venv/bin/python" -I "$ROOT/scripts/render_k8s.py" --image-tag "$TAG" --image-digest "$DIGEST" --optimize "$OPTIMIZE"
echo "---- kubectl diff (server-side) ----"
NS_EXISTS=false; kubectl get namespace make-your-voice >/dev/null 2>&1 && NS_EXISTS=true
for f in "$ROOT"/k8s/rendered/*.yaml; do
  # Before the first apply the namespace does not exist, so namespaced objects cannot be diffed
  # server-side; they are all new, so show them in full instead.
  if ! $NS_EXISTS && grep -q '^  namespace: make-your-voice$' "$f"; then
    echo "==== NEW $(basename "$f") ===="; cat "$f"; continue
  fi
  set +e; kubectl diff --server-side --field-manager=make-your-voice -f "$f"; rc=$?; set -e
  (( rc <= 1 )) || { echo "kubectl diff failed for $(basename "$f") (rc=$rc)" >&2; exit "$rc"; }
done
if [[ "${ASSUME_YES:-}" != "1" ]]; then
  read -r -p "apply these changes to qwen-vl? [y/N] " answer
  [[ "$answer" == "y" ]] || { echo "aborted"; exit 1; }
fi
kubectl apply --server-side --field-manager=make-your-voice -f "$ROOT/k8s/rendered/"
if $RESTART_KEDA; then
  # keda-operator must restart once to receive its new EKS Pod Identity credentials.
  kubectl -n keda rollout restart deployment/keda-operator
  kubectl -n keda rollout status deployment/keda-operator --timeout=180s
fi
kubectl -n make-your-voice get scaledjob tts-worker
