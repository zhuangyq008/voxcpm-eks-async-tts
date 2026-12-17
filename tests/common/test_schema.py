import pytest

from mkv_common.schema import (
    EnrollParams,
    JobMessage,
    TtsParams,
    ValidationError,
    new_job_id,
    parse_job_request,
    validate_job_id,
    validate_voice_id,
)


class TestTtsParams:
    def test_minimal_request_uses_defaults(self):
        req = parse_job_request({"type": "tts", "text": "你好，世界。Hello world."})
        assert req.type == "tts"
        assert isinstance(req.params, TtsParams)
        assert req.params.text == "你好，世界。Hello world."
        assert req.params.voice_id is None
        assert req.params.cfg_value == 2.0
        assert req.params.inference_timesteps == 10
        assert req.params.normalize is True
        assert req.params.sentence_pause_ms == 0

    def test_full_request(self):
        req = parse_job_request(
            {
                "type": "tts",
                "text": "测试",
                "voice_id": "me",
                "style": "语速稍慢，轻松",
                "cfg_value": 1.6,
                "inference_timesteps": 20,
                "normalize": False,
                "sentence_pause_ms": 800,
            }
        )
        p = req.params
        assert (p.voice_id, p.style, p.cfg_value, p.inference_timesteps) == ("me", "语速稍慢，轻松", 1.6, 20)
        assert p.normalize is False and p.sentence_pause_ms == 800

    def test_text_is_stripped_and_control_chars_removed(self):
        req = parse_job_request({"type": "tts", "text": "  hi\x07 there\n  "})
        assert req.params.text == "hi there"

    @pytest.mark.parametrize("text", ["", "   ", None, 123, "x" * 2001])
    def test_invalid_text_rejected(self, text):
        with pytest.raises(ValidationError):
            parse_job_request({"type": "tts", "text": text})

    @pytest.mark.parametrize("style", ["(注入)", "a（b）", "x" * 201, 5])
    def test_invalid_style_rejected(self, style):
        with pytest.raises(ValidationError):
            parse_job_request({"type": "tts", "text": "hi", "style": style})

    @pytest.mark.parametrize(
        "field,value",
        [
            ("cfg_value", 0.5),
            ("cfg_value", 3.5),
            ("cfg_value", "2"),
            ("cfg_value", True),
            ("inference_timesteps", 3),
            ("inference_timesteps", 31),
            ("inference_timesteps", 10.5),
            ("normalize", "yes"),
            ("sentence_pause_ms", -1),
            ("sentence_pause_ms", 3001),
        ],
    )
    def test_out_of_range_numbers_rejected(self, field, value):
        with pytest.raises(ValidationError):
            parse_job_request({"type": "tts", "text": "hi", field: value})

    def test_unknown_field_rejected(self):
        with pytest.raises(ValidationError, match="unknown field"):
            parse_job_request({"type": "tts", "text": "hi", "evil": 1})


class TestEnrollParams:
    def test_valid_enroll(self):
        req = parse_job_request(
            {
                "type": "enroll",
                "voice_id": "me",
                "source_key": "uploads/" + "a" * 32 + "/source.m4a",
                "start_s": 5.7,
                "end_s": 20.0,
                "transcript": "大家好",
            }
        )
        assert isinstance(req.params, EnrollParams)
        assert req.params.start_s == 5.7 and req.params.end_s == 20.0

    @pytest.mark.parametrize(
        "key",
        [
            "voices/me/prompt.wav",
            "uploads/../models/x.m4a",
            "uploads/" + "a" * 32 + "/source.exe",
            "s3://bucket/uploads/x",
        ],
    )
    def test_source_key_must_be_upload_prefix(self, key):
        with pytest.raises(ValidationError):
            parse_job_request({"type": "enroll", "voice_id": "me", "source_key": key})

    @pytest.mark.parametrize("start,end", [(10, 5), (-1, 5), (0, 61), (0, 2)])
    def test_invalid_segment_rejected(self, start, end):
        with pytest.raises(ValidationError):
            parse_job_request(
                {
                    "type": "enroll",
                    "voice_id": "me",
                    "source_key": "uploads/" + "a" * 32 + "/source.wav",
                    "start_s": start,
                    "end_s": end,
                }
            )

    def test_segment_bounds_must_be_paired(self):
        with pytest.raises(ValidationError):
            parse_job_request(
                {"type": "enroll", "voice_id": "me", "source_key": "uploads/" + "a" * 32 + "/source.wav", "start_s": 1}
            )


class TestIdsAndMessages:
    @pytest.mark.parametrize("vid", ["me", "alice-01", "a" * 32])
    def test_valid_voice_ids(self, vid):
        assert validate_voice_id(vid) == vid

    @pytest.mark.parametrize("vid", ["", "Me", "-me", "a" * 33, "me/../x", "我"])
    def test_invalid_voice_ids(self, vid):
        with pytest.raises(ValidationError):
            validate_voice_id(vid)

    def test_job_id_roundtrip(self):
        jid = new_job_id()
        assert validate_job_id(jid) == jid
        with pytest.raises(ValidationError):
            validate_job_id("not-a-job")

    def test_unknown_type_rejected(self):
        with pytest.raises(ValidationError):
            parse_job_request({"type": "train"})

    def test_non_dict_rejected(self):
        with pytest.raises(ValidationError):
            parse_job_request(["tts"])

    def test_message_roundtrip(self):
        req = parse_job_request({"type": "tts", "text": "hi", "voice_id": "me"})
        msg = JobMessage(job_id=new_job_id(), request=req, submitted_at=1700000000.5)
        restored = JobMessage.from_json(msg.to_json())
        assert restored == msg

    def test_message_from_bad_json(self):
        with pytest.raises(ValidationError):
            JobMessage.from_json("{not json")
        with pytest.raises(ValidationError):
            JobMessage.from_json('{"job_id": "x"}')
