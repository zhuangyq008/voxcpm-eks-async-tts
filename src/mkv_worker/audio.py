"""Pure audio utilities (numpy only, no GPU): decode, reference segment selection, pauses."""

from __future__ import annotations

import logging
import re
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

FRAME_S = 0.05
MIN_PAUSE_S = 0.3
VOICED_OVER_FLOOR_DB = 15.0
CLIP_LEVEL = 0.99
TARGET_PEAK = 0.89  # ~ -1 dBFS
MIN_SENTENCE_CHARS = 4
SILENCE_DBFS = -50.0

logger = logging.getLogger("mkv.audio")
# Demuxers allowed for uploads; protocol whitelist blocks concat/HLS/http tricks (local-file read, SSRF).
FFMPEG_FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,wav,mp3,flac,ogg"
_HAS_WORD = re.compile(r"\w")

_SENTENCE_END = re.compile(r"(?<=[。！？!?；;])|(?<=[.])(?=\s)|\n+")


class AudioError(ValueError):
    """Unusable input audio (permanent job failure)."""


MAX_DECODE_S = 1800  # 30 min of audio caps decoded PCM (~110 MB at 16 kHz f32)

Runner = Callable[..., "subprocess.CompletedProcess[bytes]"]


def decode_to_mono(path: Path | str, sr: int, runner: Runner = subprocess.run) -> np.ndarray:
    """Decode any ffmpeg-supported file into mono float32 PCM at ``sr``."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", FFMPEG_FORMATS,
           "-i", str(path), "-t", str(MAX_DECODE_S), "-vn", "-sn", "-dn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    result = runner(cmd, capture_output=True, check=False, timeout=300)
    if result.returncode != 0:
        logger.warning("ffmpeg failed: %s", result.stderr.decode("utf-8", "replace")[-500:])
        raise AudioError("failed to decode audio: unsupported or corrupt file (m4a/wav/mp3/flac/ogg)")
    return np.frombuffer(result.stdout, dtype="<f4").astype(np.float32)


def clip_ratio(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.mean(np.abs(x) >= CLIP_LEVEL))


def choose_segment(
    x: np.ndarray, sr: int, min_s: float = 8.0, max_s: float = 18.0, target_s: float = 12.0
) -> tuple[float, float]:
    """Pick a clean reference segment whose edges fall inside natural pauses.

    Scoring prefers: no clipping >> high voiced ratio >> duration close to target.
    """
    duration = len(x) / sr
    if duration < min_s:
        raise AudioError(f"audio too short ({duration:.1f}s), need at least {min_s:.0f}s")
    db = _frame_db(x, sr)
    floor, loud = float(np.percentile(db, 5)), float(np.percentile(db, 95))
    if loud < SILENCE_DBFS:
        raise AudioError("no speech detected in audio")
    voiced = db > min(floor + VOICED_OVER_FLOOR_DB, loud - 10.0)

    bounds = _pause_boundaries(voiced)
    best: tuple[float, float, float] | None = None
    for i, start in enumerate(bounds):
        for end in bounds[i + 1 :]:
            length = end - start
            if length > max_s:
                break
            if length < min_s:
                continue
            seg = x[int(start * sr) : int(end * sr)]
            f0, f1 = int(start / FRAME_S), int(end / FRAME_S)
            score = 100.0 * clip_ratio(seg) - float(voiced[f0:f1].mean()) + abs(length - target_s) / target_s
            if best is None or score < best[0]:
                best = (score, start, end)
    if best is not None:
        return round(best[1], 2), round(best[2], 2)

    first_voiced = float(np.argmax(voiced)) * FRAME_S
    start = first_voiced if first_voiced + max_s <= duration else max(0.0, duration - max_s)
    return round(start, 2), round(min(duration, start + max_s), 2)


def extract(x: np.ndarray, sr: int, start_s: float, end_s: float) -> np.ndarray:
    a, b = round(start_s * sr), round(end_s * sr)
    if a < 0 or b > len(x) or b <= a:
        raise AudioError(f"segment {start_s}-{end_s}s outside audio length {len(x) / sr:.1f}s")
    seg = x[a:b].astype(np.float32)
    peak = float(np.abs(seg).max())
    return seg if peak == 0 else (seg * (TARGET_PEAK / peak)).astype(np.float32)


def write_wav(path: Path | str, x: np.ndarray, sr: int) -> None:
    import soundfile as sf

    sf.write(str(path), np.clip(x, -1.0, 1.0), sr, subtype="PCM_16")


def split_sentences(text: str) -> list[str]:
    """Split on sentence punctuation (zh/en).

    Fragments shorter than MIN_SENTENCE_CHARS are merged forward; a short or punctuation-only tail
    (e.g. a closing quote or "！") is merged backward, so the TTS engine never receives bare punctuation.
    """
    raw = [p.strip() for p in _SENTENCE_END.split(text) if p and p.strip()]
    merged: list[str] = []
    for part in raw:
        if merged and (len(merged[-1]) < MIN_SENTENCE_CHARS or not _HAS_WORD.search(part)):
            merged[-1] = _join(merged[-1], part)
        else:
            merged.append(part)
    if len(merged) > 1 and len(merged[-1]) < MIN_SENTENCE_CHARS:
        merged[-2:] = [_join(merged[-2], merged[-1])]
    return [m for m in merged if _HAS_WORD.search(m)]


def has_words(text: str) -> bool:
    return bool(_HAS_WORD.search(text))


def _join(left: str, right: str) -> str:
    return left + (" " if left[-1].isascii() and right[0].isascii() and right[0].isalnum() else "") + right


EDGE_SILENCE_DB = -45.0
EDGE_KEEP_MS = 30


def trim_silence(x: np.ndarray, sr: int, threshold_db: float = EDGE_SILENCE_DB,
                 keep_ms: int = EDGE_KEEP_MS) -> np.ndarray:
    """Drop leading/trailing silence, keeping ``keep_ms`` around the voiced span (onset/decay)."""
    voiced = np.flatnonzero(np.abs(x) > 10 ** (threshold_db / 20))
    if voiced.size == 0:
        return x[:0]
    keep = int(sr * keep_ms / 1000)
    return x[max(0, voiced[0] - keep): min(len(x), voiced[-1] + 1 + keep)]


def concat_with_silence(chunks: Sequence[np.ndarray], sr: int, pause_ms: int,
                        keep_ms: int = EDGE_KEEP_MS) -> np.ndarray:
    """Join sentences with exactly ``pause_ms`` of silence (model edge silence is trimmed first)."""
    gap = np.zeros(int(sr * pause_ms / 1000), dtype=np.float32)
    out: list[np.ndarray] = []
    for i, chunk in enumerate(chunks):
        if i:
            out.append(gap)
        out.append(trim_silence(chunk.astype(np.float32), sr, keep_ms=keep_ms))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


# --------------------------------------------------------------------------- #
def _frame_db(x: np.ndarray, sr: int) -> np.ndarray:
    w = max(1, int(FRAME_S * sr))
    n = len(x) // w
    frames = x[: n * w].reshape(n, w)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    return 20.0 * np.log10(rms)


def _pause_boundaries(voiced: np.ndarray) -> list[float]:
    """Mid-points (seconds) of silent runs >= MIN_PAUSE_S, plus leading/trailing silence edges."""
    min_frames = int(MIN_PAUSE_S / FRAME_S)
    bounds: list[float] = []
    run_start: int | None = None
    for i, v in enumerate(np.append(voiced, True)):
        if not v and run_start is None:
            run_start = i
        elif v and run_start is not None:
            run_len = i - run_start
            if run_start == 0 or i == len(voiced):
                bounds.append((i if run_start == 0 else run_start) * FRAME_S)
            elif run_len >= min_frames:
                bounds.append((run_start + run_len / 2) * FRAME_S)
            run_start = None
    edges = [0.0, len(voiced) * FRAME_S]
    return sorted({round(b, 3) for b in bounds + edges})
