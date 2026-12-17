import json

import pytest

from mkv_worker import weights


def _write_model(dest, files):
    dest.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (dest / name).write_bytes(content)
    manifest = {"files": {n: {"size": len(c), "sha256": "x"} for n, c in files.items()}}
    (dest / weights.MANIFEST).write_text(json.dumps(manifest))


class Result:
    def __init__(self, rc=0, err=b""):
        self.returncode, self.stderr, self.stdout = rc, err, b""


def test_command_shape(tmp_path):
    cmd = weights.s5cmd_command("b", "/models/voxcpm2/abc/", tmp_path)
    assert cmd[0] == "s5cmd" and "s3://b/models/voxcpm2/abc/*" in cmd and cmd[-1] == f"{tmp_path}/"


def test_fetch_runs_s5cmd_and_verifies(tmp_path):
    dest = tmp_path / "m"

    def runner(cmd, **_):
        _write_model(dest, {"model.safetensors": b"abcd", "config.json": b"{}"})
        return Result()

    assert weights.fetch_weights("b", "p", dest, runner=runner) >= 0
    assert weights.is_complete(dest)


def test_fetch_skips_when_already_complete(tmp_path):
    _write_model(tmp_path, {"a.bin": b"1"})

    def runner(*_, **__):
        raise AssertionError("should not download")

    assert weights.fetch_weights("b", "p", tmp_path, runner=runner) == 0.0


def test_fetch_failure(tmp_path):
    with pytest.raises(weights.WeightsError, match="s5cmd failed"):
        weights.fetch_weights("b", "p", tmp_path / "m", runner=lambda *a, **k: Result(1, b"AccessDenied"))


def test_size_mismatch_detected(tmp_path):
    _write_model(tmp_path, {"a.bin": b"1234"})
    (tmp_path / "a.bin").write_bytes(b"12")
    with pytest.raises(weights.WeightsError, match="size mismatch"):
        weights.verify_manifest(tmp_path)


def test_missing_manifest(tmp_path):
    with pytest.raises(weights.WeightsError, match="missing"):
        weights.verify_manifest(tmp_path)


def test_path_traversal_in_manifest(tmp_path):
    (tmp_path / weights.MANIFEST).write_text(json.dumps({"files": {"../evil": {"size": 1}}}))
    with pytest.raises(weights.WeightsError, match="escapes"):
        weights.verify_manifest(tmp_path)


class _Frozen:
    access_key, secret_key, token = "AKIAEXAMPLE", "secret", "session-token"


class _Session:
    def __init__(self, creds):
        self._creds = creds

    def get_credentials(self):
        return self._creds


class _Creds:
    def get_frozen_credentials(self):
        return _Frozen()


def test_fetch_passes_fresh_credentials_env_to_s5cmd(tmp_path):
    """s5cmd (aws-sdk-go v1) cannot use EKS Pod Identity, so boto3-resolved credentials are injected."""
    dest, seen, calls = tmp_path / "m", {}, []

    def runner(cmd, **kwargs):
        seen.update(kwargs)
        _write_model(dest, {"a.bin": b"1"})
        return Result()

    def env_factory():
        calls.append(1)
        return {"AWS_ACCESS_KEY_ID": "k"}

    weights.fetch_weights("b", "p", dest, runner=runner, env_factory=env_factory)
    assert seen["env"] == {"AWS_ACCESS_KEY_ID": "k"} and calls == [1]


def test_fetch_skips_env_factory_when_complete(tmp_path):
    _write_model(tmp_path, {"a.bin": b"1"})
    weights.fetch_weights("b", "p", tmp_path, runner=lambda *a, **k: Result(1), env_factory=lambda: 1 / 0)


def test_static_credentials_env(monkeypatch):
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", "http://169.254.170.23/v1/credentials")
    monkeypatch.setenv("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", "/var/run/secrets/token")
    monkeypatch.setenv("AWS_REGION", "ap-southeast-5")
    env = weights.static_credentials_env(_Session(_Creds()))
    assert env["AWS_ACCESS_KEY_ID"] == "AKIAEXAMPLE"
    assert env["AWS_SECRET_ACCESS_KEY"] == "secret" and env["AWS_SESSION_TOKEN"] == "session-token"
    assert env["AWS_REGION"] == "ap-southeast-5"
    assert "AWS_CONTAINER_CREDENTIALS_FULL_URI" not in env and "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE" not in env


def test_static_credentials_env_is_an_allowlist(monkeypatch):
    monkeypatch.setenv("SOME_APP_SECRET", "do-not-leak")
    monkeypatch.setenv("PATH", "/usr/bin")
    env = weights.static_credentials_env(_Session(_Creds()))
    assert "SOME_APP_SECRET" not in env and env["PATH"] == "/usr/bin"


def test_static_credentials_env_without_credentials():
    with pytest.raises(weights.WeightsError, match="no AWS credentials"):
        weights.static_credentials_env(_Session(None))
