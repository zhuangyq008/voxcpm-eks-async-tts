import numpy as np
import pytest
import soundfile as sf

from mkv_worker import audio

SR = 16000


def _tone(seconds, amp=0.3, freq=220.0):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _silence(seconds):
    return np.zeros(int(seconds * SR), dtype=np.float32) + 1e-5


def _speechlike(pattern):
    """pattern: list of (kind, seconds) where kind in {'v','s','clip'}"""
    parts = []
    for kind, sec in pattern:
        if kind == "v":
            parts.append(_tone(sec))
        elif kind == "clip":
            parts.append(np.clip(_tone(sec, amp=2.0), -1.0, 1.0))
        else:
            parts.append(_silence(sec))
    return np.concatenate(parts)


class TestChooseSegment:
    def test_picks_segment_bounded_by_pauses_within_limits(self):
        x = _speechlike([("v", 4), ("s", 0.8), ("v", 6), ("s", 0.8), ("v", 5), ("s", 0.8), ("v", 30)])
        start, end = audio.choose_segment(x, SR, min_s=8, max_s=18, target_s=12)
        assert 8 <= end - start <= 18
        # boundaries must land inside a pause, never mid-speech
        for b in (start, end):
            idx = int(b * SR)
            if 0 < idx < len(x):
                assert np.abs(x[max(0, idx - 80) : idx + 80]).max() < 0.01

    def test_avoids_clipped_region(self):
        x = _speechlike(
            [("clip", 6), ("s", 0.8), ("clip", 6), ("s", 0.8), ("v", 6), ("s", 0.8), ("v", 6), ("s", 0.8)]
        )
        start, end = audio.choose_segment(x, SR, min_s=8, max_s=14, target_s=12)
        seg = x[int(start * SR) : int(end * SR)]
        assert audio.clip_ratio(seg) == 0.0

    def test_speech_running_to_file_edges_uses_edges_as_boundaries(self):
        x = _speechlike([("v", 5), ("s", 0.8), ("v", 6), ("s", 0.8), ("v", 5)])  # no leading/trailing silence
        start, end = audio.choose_segment(x, SR, min_s=8, max_s=18, target_s=12)
        assert start == 0.0 or end == pytest.approx(len(x) / SR, abs=0.06)

    def test_fallback_when_no_pauses(self):
        x = _tone(40)
        start, end = audio.choose_segment(x, SR, min_s=8, max_s=18, target_s=12)
        assert start == 0.0 and end == pytest.approx(18.0)

    def test_short_audio_rejected(self):
        with pytest.raises(audio.AudioError, match="too short"):
            audio.choose_segment(_tone(2), SR)

    def test_silent_audio_rejected(self):
        with pytest.raises(audio.AudioError, match="no speech"):
            audio.choose_segment(_silence(20), SR)


class TestHelpers:
    def test_clip_ratio(self):
        x = np.array([0.0, 1.0, -1.0, 0.5], dtype=np.float32)
        assert audio.clip_ratio(x) == pytest.approx(0.5)
        assert audio.clip_ratio(np.array([], dtype=np.float32)) == 0.0

    def test_extract_normalizes_peak(self):
        x = _tone(10, amp=0.2)
        seg = audio.extract(x, SR, 1.0, 4.0)
        assert len(seg) == 3 * SR
        assert np.abs(seg).max() == pytest.approx(audio.TARGET_PEAK, rel=1e-3)

    def test_extract_out_of_range(self):
        with pytest.raises(audio.AudioError):
            audio.extract(_tone(5), SR, 3.0, 9.0)

    def test_write_and_read_wav(self, tmp_path):
        p = tmp_path / "a.wav"
        audio.write_wav(p, _tone(1), SR)
        data, sr = sf.read(p)
        assert sr == SR and len(data) == SR

    def test_trim_silence_keeps_margin(self):
        x = np.concatenate([np.zeros(500), np.full(100, 0.5), np.zeros(700)]).astype(np.float32)
        out = audio.trim_silence(x, sr=1000, keep_ms=20)
        assert len(out) == 20 + 100 + 20 and np.abs(out).max() == np.float32(0.5)

    def test_trim_silence_all_silent_is_empty(self):
        assert audio.trim_silence(np.zeros(1000, np.float32), sr=1000).size == 0

    def test_pause_is_exact_after_trimming_model_edge_silence(self):
        voiced = np.concatenate([np.zeros(300), np.full(50, 0.5), np.zeros(400)]).astype(np.float32)
        out = audio.concat_with_silence([voiced, voiced], sr=1000, pause_ms=600, keep_ms=0)
        assert len(out) == 50 + 600 + 50
        assert out[50:650].sum() == 0

    def test_concat_with_silence(self):
        a, b = np.ones(10, np.float32), np.ones(5, np.float32)
        out = audio.concat_with_silence([a, b], sr=1000, pause_ms=20)
        assert len(out) == 10 + 20 + 5
        assert out[10:30].sum() == 0

    def test_concat_single_chunk(self):
        a = np.ones(10, np.float32)
        assert len(audio.concat_with_silence([a], sr=1000, pause_ms=500)) == 10


class TestSplitSentences:
    def test_chinese_and_english_mixed(self):
        text = "大家好。这个 Lambda function 很慢！我们换成 SnapStart 吧？OK. Let's go; 好的"
        parts = audio.split_sentences(text)
        assert parts == ["大家好。", "这个 Lambda function 很慢！", "我们换成 SnapStart 吧？", "OK. Let's go;好的"]

    def test_short_fragments_are_merged(self):
        assert audio.split_sentences("嗯。好。这是一个比较长的句子。") == ["嗯。好。", "这是一个比较长的句子。"]

    @pytest.mark.parametrize("text,expected", [
        ("真的吗？！", ["真的吗？！"]),
        ("他说“你好。”", ["他说“你好。”"]),
        ("这是一个句子。好。", ["这是一个句子。好。"]),
        ("！！", []),
    ])
    def test_punctuation_only_fragments_never_stand_alone(self, text, expected):
        assert audio.split_sentences(text) == expected

    def test_has_words(self):
        assert audio.has_words("ok") and audio.has_words("好") and not audio.has_words("？！…")

    def test_does_not_split_decimals(self):
        assert audio.split_sentences("版本是 2.0.3，价格 1.23 美元。") == ["版本是 2.0.3，价格 1.23 美元。"]


class TestDecode:
    def test_decode_uses_ffmpeg_and_parses_pcm(self, tmp_path):
        pcm = np.array([0.1, -0.2, 0.3], dtype="<f4").tobytes()
        calls = {}

        def fake_run(cmd, **kwargs):
            calls["cmd"] = cmd

            class R:
                returncode = 0
                stdout = pcm
                stderr = b""

            return R()

        out = audio.decode_to_mono(tmp_path / "in.m4a", 16000, runner=fake_run)
        assert np.allclose(out, [0.1, -0.2, 0.3])
        cmd = calls["cmd"]
        assert cmd[0] == "ffmpeg" and "16000" in cmd
        # hardening: only local files and audio demuxers, both set before -i
        assert cmd.index("-protocol_whitelist") < cmd.index("-i") and cmd[cmd.index("-protocol_whitelist") + 1] == "file"
        assert cmd.index("-format_whitelist") < cmd.index("-i")
        # bounded output: decoded duration is capped so a huge upload cannot OOM the pod
        assert cmd.index("-t") > cmd.index("-i") and float(cmd[cmd.index("-t") + 1]) == audio.MAX_DECODE_S
        # audio only: video/subtitle/data streams are never decoded (e.g. TIFF frames inside a .mov)
        assert {"-vn", "-sn", "-dn"} <= set(cmd[cmd.index("-i"):])

    def test_decode_failure_raises(self, tmp_path):
        def fake_run(cmd, **kwargs):
            class R:
                returncode = 1
                stdout = b""
                stderr = b"Invalid data found"

            return R()

        with pytest.raises(audio.AudioError, match="decode") as err:
            audio.decode_to_mono(tmp_path / "in.m4a", 16000, runner=fake_run)
        assert "Invalid data" not in str(err.value)  # ffmpeg internals are logged, not returned to the user
