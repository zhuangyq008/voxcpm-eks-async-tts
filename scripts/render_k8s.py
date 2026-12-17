#!/usr/bin/env python3
"""Render k8s/templates/*.yaml -> k8s/rendered/ using CloudFormation outputs + the cluster's `gpu` EC2NodeClass.

Every substituted value is validated against a strict pattern first (no YAML injection), and
string.Template.substitute() fails on any unresolved ${VAR}.

usage: render_k8s.py --image-tag <tag> --image-digest sha256:<hex> [--optimize true|false]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from string import Template

import boto3

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES, RENDERED = ROOT / "k8s" / "templates", ROOT / "k8s" / "rendered"
KUBECONFIG = ROOT / ".kube-qwen-vl"
REGION, STACK = "ap-southeast-5", "MakeYourVoice"
VOXCPM_REVISION = "7936080b41163874f38610f46f438e2c0757f9fd"
SENSEVOICE_REVISION = "4fc3c8672be577c524b60dc91b119a70f164ded1"

PATTERNS = {
    "QUEUE_URL": r"https://sqs\.ap-southeast-5\.amazonaws\.com/\d{12}/mkv-jobs",
    "DLQ_URL": r"https://sqs\.ap-southeast-5\.amazonaws\.com/\d{12}/mkv-jobs-dlq",
    "TABLE_NAME": r"mkv-jobs",
    "BUCKET_NAME": r"make-your-voice-\d{12}-apse5",
    "TOPIC_ARN": r"arn:aws:sns:ap-southeast-5:\d{12}:mkv-notify",
    "API_URL": r"https://[a-z0-9]+\.execute-api\.ap-southeast-5\.amazonaws\.com",
    "IMAGE_URI": r"\d{12}\.dkr\.ecr\.ap-southeast-5\.amazonaws\.com/make-your-voice/tts-worker@sha256:[0-9a-f]{64}",
    "IMAGE_TAG": r"[A-Za-z0-9._-]{1,64}",
    "OPTIMIZE": r"true|false",
    "VOXCPM_REVISION": r"[0-9a-f]{40}",
    "SENSEVOICE_REVISION": r"[0-9a-f]{40}",
    "AMI_ALIAS": r"bottlerocket@v[0-9.]+",
    "NODE_ROLE": r"[A-Za-z0-9+=,.@_-]{1,64}",
    "SUBNET_TERMS": r"(    - id: subnet-[0-9a-f]+\n?)+",
    "SG_TERMS": r"(    - id: sg-[0-9a-f]+\n?)+",
}


def stack_outputs() -> dict[str, str]:
    cfn = boto3.client("cloudformation", region_name=REGION)
    outputs = cfn.describe_stacks(StackName=STACK)["Stacks"][0]["Outputs"]
    return {o["OutputKey"]: o["OutputValue"] for o in outputs}


def gpu_nodeclass() -> dict:
    out = subprocess.run(
        ["kubectl", "--kubeconfig", str(KUBECONFIG), "get", "ec2nodeclass", "gpu", "-o", "json"],
        check=True, capture_output=True, text=True,
    )
    return json.loads(out.stdout)["spec"]


def build_values(image_tag: str, image_digest: str, optimize: str) -> dict[str, str]:
    out = stack_outputs()
    nc = gpu_nodeclass()
    ids = lambda terms: "\n".join(f"    - id: {t['id']}" for t in terms)
    values = {
        "QUEUE_URL": out["QueueUrl"],
        "DLQ_URL": out["DlqUrl"],
        "TABLE_NAME": out["TableName"],
        "BUCKET_NAME": out["BucketName"],
        "TOPIC_ARN": out["TopicArn"],
        "API_URL": out["ApiUrl"].rstrip("/"),
        "IMAGE_URI": f"{out['RepositoryUri']}@{image_digest}",
        "IMAGE_TAG": image_tag,
        "OPTIMIZE": optimize,
        "VOXCPM_REVISION": VOXCPM_REVISION,
        "SENSEVOICE_REVISION": SENSEVOICE_REVISION,
        "AMI_ALIAS": nc["amiSelectorTerms"][0]["alias"],
        "NODE_ROLE": nc["role"],
        "SUBNET_TERMS": ids(nc["subnetSelectorTerms"]),
        "SG_TERMS": ids(nc["securityGroupSelectorTerms"]),
    }
    for key, value in values.items():
        if not re.fullmatch(PATTERNS[key], value):
            raise SystemExit(f"refusing to render: {key}={value!r} does not match {PATTERNS[key]}")
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-tag", required=True)
    parser.add_argument("--image-digest", required=True)
    parser.add_argument("--optimize", default="true", choices=["true", "false"])
    args = parser.parse_args()
    values = build_values(args.image_tag, args.image_digest, args.optimize)
    # Start from an empty dir so a removed template can never be re-applied from a stale render.
    if RENDERED.exists():
        for stale in RENDERED.glob("*.yaml"):
            stale.unlink()
    RENDERED.mkdir(parents=True, exist_ok=True)
    for tpl in sorted(TEMPLATES.glob("*.yaml")):
        (RENDERED / tpl.name).write_text(Template(tpl.read_text()).substitute(values))
        print(f"rendered {tpl.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
