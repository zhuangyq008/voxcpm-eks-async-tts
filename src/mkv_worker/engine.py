"""GPU engines (VoxCPM2 TTS, SenseVoice ASR). Heavy imports are deferred to construction time.

Excluded from unit-test coverage: exercised by the on-cluster E2E test.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger("mkv.engine")


class VoxCpmEngine:
    def __init__(self, model_dir: Path, optimize: bool) -> None:
        from voxcpm import VoxCPM

        self._model = VoxCPM(
            voxcpm_model_path=str(model_dir),
            zipenhancer_model_path=None,
            enable_denoiser=False,
            optimize=optimize,
        )
        self.sample_rate: int = int(self._model.tts_model.sample_rate)

    def synthesize(
        self,
        text: str,
        *,
        prompt_wav: Path | None,
        prompt_text: str | None,
        reference_wav: Path | None,
        cfg_value: float,
        inference_timesteps: int,
        normalize: bool,
    ) -> np.ndarray:
        kwargs: dict[str, object] = {
            "text": text,
            "cfg_value": cfg_value,
            "inference_timesteps": inference_timesteps,
            "normalize": normalize,
            "retry_badcase": True,
        }
        if prompt_wav is not None:
            kwargs.update(prompt_wav_path=str(prompt_wav), prompt_text=prompt_text)
        if reference_wav is not None:
            kwargs["reference_wav_path"] = str(reference_wav)
        return np.asarray(self._model.generate(**kwargs), dtype=np.float32)


class SenseVoiceAsr:
    def __init__(self, model_dir: Path) -> None:
        from funasr import AutoModel

        self._model = AutoModel(model=str(model_dir), disable_update=True, device="cuda:0", log_level="ERROR")

    def transcribe(self, wav: Path) -> str:
        from funasr.utils.postprocess_utils import rich_transcription_postprocess

        result = self._model.generate(input=str(wav), language="auto", use_itn=True)
        return rich_transcription_postprocess(result[0]["text"]).strip()


def gpu_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        logger.exception("could not query GPU name")
        return "unknown"
