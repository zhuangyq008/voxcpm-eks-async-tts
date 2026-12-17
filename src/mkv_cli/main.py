"""mkv — command line client for the async VoxCPM2 TTS service."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import boto3
import click

from mkv_cli import settings as settings_mod
from mkv_cli.api import ApiClient, ApiError
from mkv_common.schema import (
    ValidationError,
    parse_job_request,
    validate_job_id,
    validate_transcript,
    validate_voice_id,
)

POLL_INTERVAL_S = 15
WAIT_TIMEOUT_S = 20 * 60
ALLOWED_EXT = ("m4a", "wav", "mp3", "flac", "ogg")


@dataclass(frozen=True)
class Ctx:
    settings: settings_mod.Settings
    api: ApiClient
    s3: Any


def _build_ctx(refresh: bool = False) -> Ctx:
    region = os.environ.get("MKV_REGION", settings_mod.DEFAULT_REGION)
    stack = os.environ.get("MKV_STACK", settings_mod.DEFAULT_STACK)
    session = boto3.Session(region_name=region)
    cached = None if refresh else settings_mod.load()
    if cached is None:
        cached = settings_mod.discover(session.client("cloudformation"), stack, region)
        settings_mod.save(cached)
    creds = session.get_credentials()
    if creds is None:
        raise click.ClickException("no AWS credentials found")
    return Ctx(settings=cached, api=ApiClient(cached.api_url, cached.region, creds), s3=session.client("s3"))


@click.group()
@click.pass_context
def cli(click_ctx: click.Context) -> None:
    """Async voice-cloning TTS (VoxCPM2 on EKS). Results are e-mailed via SNS."""
    click_ctx.obj = None


def _ctx(click_ctx: click.Context) -> Ctx:
    if click_ctx.obj is None:
        try:
            click_ctx.obj = _build_ctx()
        except settings_mod.SettingsError as exc:
            raise click.ClickException(str(exc)) from exc
    return click_ctx.obj


@cli.command()
@click.pass_context
def configure(click_ctx: click.Context) -> None:
    """Re-discover API URL / bucket from the CloudFormation stack."""
    try:
        click_ctx.obj = _build_ctx(refresh=True)
    except settings_mod.SettingsError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(click_ctx.obj.settings.__dict__, indent=2))


@cli.command()
@click.argument("text", required=False)
@click.option("-f", "--file", "text_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--voice", "voice_id", help="enrolled voice id, e.g. me")
@click.option("--style", help="style instruction, e.g. 语速稍慢，轻松随意")
@click.option("--cfg", "cfg_value", type=float, default=2.0, show_default=True)
@click.option("--steps", "inference_timesteps", type=int, default=10, show_default=True)
@click.option("--pause-ms", "sentence_pause_ms", type=int, default=0, show_default=True,
              help="insert exact silence between sentences")
@click.option("--no-normalize", is_flag=True)
@click.option("--wait", is_flag=True, help="poll until done and download the wav")
@click.option("-o", "--out", type=click.Path(dir_okay=False, path_type=Path))
@click.pass_context
def say(click_ctx: click.Context, text: str | None, text_file: Path | None, voice_id: str | None,
        style: str | None, cfg_value: float, inference_timesteps: int, sentence_pause_ms: int, no_normalize: bool,
        wait: bool, out: Path | None) -> None:
    """Submit a TTS job."""
    if bool(text) == bool(text_file):
        raise click.UsageError("provide TEXT or --file (exactly one)")
    payload: dict[str, Any] = {
        "type": "tts",
        "text": text_file.read_text(encoding="utf-8") if text_file else text,
        "cfg_value": cfg_value,
        "inference_timesteps": inference_timesteps,
        "sentence_pause_ms": sentence_pause_ms,
        "normalize": not no_normalize,
    }
    if voice_id:
        payload["voice_id"] = voice_id
    if style:
        payload["style"] = style
    job_id = _submit(_ctx(click_ctx), payload)
    if wait:
        _wait_and_download(_ctx(click_ctx), job_id, out)


@cli.command()
@click.argument("job_id")
@click.pass_context
def status(click_ctx: click.Context, job_id: str) -> None:
    """Show job status and timing breakdown."""
    click.echo(json.dumps(_status(_ctx(click_ctx), job_id), ensure_ascii=False, indent=2))


@cli.command()
@click.argument("job_id")
@click.option("-o", "--out", type=click.Path(dir_okay=False, path_type=Path))
@click.pass_context
def get(click_ctx: click.Context, job_id: str, out: Path | None) -> None:
    """Download the generated wav of a finished job."""
    ctx = _ctx(click_ctx)
    _download(ctx, _status(ctx, job_id), out)


@cli.group()
def voice() -> None:
    """Manage enrolled voices."""


@voice.command("enroll")
@click.argument("voice_id")
@click.option("--from", "source", required=True, help="s3://bucket/key or local audio file")
@click.option("--start", "start_s", type=float)
@click.option("--end", "end_s", type=float)
@click.option("--transcript", help="exact transcript of the chosen segment (skips ASR)")
@click.option("--wait", is_flag=True)
@click.pass_context
def voice_enroll(click_ctx: click.Context, voice_id: str, source: str, start_s: float | None,
                 end_s: float | None, transcript: str | None, wait: bool) -> None:
    """Enroll a voice: pick a clean 8-18s segment, transcribe it, store it as voices/<id>/."""
    _guard(validate_voice_id, voice_id)
    ctx = _ctx(click_ctx)
    key = _stage_upload(ctx, source)
    payload: dict[str, Any] = {"type": "enroll", "voice_id": voice_id, "source_key": key}
    if start_s is not None or end_s is not None:
        payload.update(start_s=start_s, end_s=end_s)
    if transcript:
        payload["transcript"] = transcript
    job_id = _submit(ctx, payload)
    if wait:
        _wait_and_download(ctx, job_id, None)


@voice.command("list")
@click.pass_context
def voice_list(click_ctx: click.Context) -> None:
    ctx = _ctx(click_ctx)
    resp = ctx.s3.list_objects_v2(Bucket=ctx.settings.bucket, Prefix="voices/", Delimiter="/")
    for prefix in resp.get("CommonPrefixes", []):
        click.echo(prefix["Prefix"].split("/")[1])


@voice.command("show")
@click.argument("voice_id")
@click.pass_context
def voice_show(click_ctx: click.Context, voice_id: str) -> None:
    click.echo(json.dumps(_read_profile(_ctx(click_ctx), voice_id), ensure_ascii=False, indent=2))


@voice.command("set-transcript")
@click.argument("voice_id")
@click.argument("transcript")
@click.pass_context
def voice_set_transcript(click_ctx: click.Context, voice_id: str, transcript: str) -> None:
    """Correct the transcript of an enrolled voice's reference segment."""
    ctx = _ctx(click_ctx)
    profile = {**_read_profile(ctx, voice_id), "transcript": _guard(validate_transcript, transcript)}
    ctx.s3.put_object(Bucket=ctx.settings.bucket, Key=f"voices/{voice_id}/profile.json",
                      Body=json.dumps(profile, ensure_ascii=False).encode("utf-8"), ContentType="application/json")
    click.echo(f"updated transcript of '{voice_id}'")


# --------------------------------------------------------------------------- #
def _guard(fn: Any, value: Any) -> Any:
    try:
        return fn(value)
    except ValidationError as exc:
        raise click.BadParameter(str(exc)) from exc


def _submit(ctx: Ctx, payload: dict[str, Any]) -> str:
    _guard(parse_job_request, payload)  # fail fast client-side; the API validates again
    try:
        data = ctx.api.submit(payload)
    except ApiError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"queued job {data['job_id']} — GPU cold start may take 3-5 min; you will get an e-mail.")
    return data["job_id"]


def _status(ctx: Ctx, job_id: str) -> dict[str, Any]:
    _guard(validate_job_id, job_id)
    try:
        return ctx.api.status(job_id)
    except ApiError as exc:
        raise click.ClickException(str(exc)) from exc


def _wait_and_download(ctx: Ctx, job_id: str, out: Path | None, sleep: Any = time.sleep) -> None:
    deadline = time.monotonic() + WAIT_TIMEOUT_S
    last = None
    while time.monotonic() < deadline:
        data = _status(ctx, job_id)
        if data["status"] != last:
            click.echo(f"[{time.strftime('%H:%M:%S')}] {data['status']}")
            last = data["status"]
        if data["status"] == "DONE":
            if data.get("transcript"):
                click.echo(f"transcript: {data['transcript']}")
            _download(ctx, data, out)
            return
        if data["status"] == "FAILED":
            raise click.ClickException(f"job failed: {data.get('error')}")
        sleep(POLL_INTERVAL_S)
    raise click.ClickException(f"timed out waiting; check later with: mkv status {job_id}")


def _download(ctx: Ctx, data: dict[str, Any], out: Path | None) -> None:
    if data.get("status") != "DONE" or not data.get("result_key"):
        raise click.ClickException(f"job is {data.get('status')}, nothing to download")
    target = out or Path(f"{data['job_id']}.wav")
    ctx.s3.download_file(ctx.settings.bucket, data["result_key"], str(target))
    timings = data.get("timings") or {}
    click.echo(f"saved {target} ({data.get('result_duration_s', 0):.1f}s audio, "
               f"end-to-end {timings.get('total_s', 0):.1f}s on {data.get('instance_type', '?')})")


def _stage_upload(ctx: Ctx, source: str) -> str:
    ext = source.rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED_EXT:
        raise click.BadParameter(f"unsupported audio type .{ext}; allowed: {', '.join(ALLOWED_EXT)}")
    key = f"uploads/{uuid.uuid4().hex}/source.{ext}"
    if source.startswith("s3://"):
        bucket, _, src_key = source[5:].partition("/")
        if not bucket or not src_key:
            raise click.BadParameter("expected s3://bucket/key")
        ctx.s3.copy({"Bucket": bucket, "Key": src_key}, ctx.settings.bucket, key)
    else:
        path = Path(source)
        if not path.is_file():
            raise click.BadParameter(f"file not found: {source}")
        ctx.s3.upload_file(str(path), ctx.settings.bucket, key)
    click.echo(f"staged {source} -> s3://{ctx.settings.bucket}/{key}")
    return key


def _read_profile(ctx: Ctx, voice_id: str) -> dict[str, Any]:
    _guard(validate_voice_id, voice_id)
    try:
        raw = ctx.s3.get_object(Bucket=ctx.settings.bucket, Key=f"voices/{voice_id}/profile.json")
    except ctx.s3.exceptions.NoSuchKey as exc:
        raise click.ClickException(f"voice '{voice_id}' not found") from exc
    return json.loads(raw["Body"].read())


if __name__ == "__main__":  # pragma: no cover
    cli()
