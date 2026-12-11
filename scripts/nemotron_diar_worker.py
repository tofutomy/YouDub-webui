"""独立环境下的 NVIDIA Nemotron-3-Diarization 离线推理入口。

由 backend/app/adapters/speaker_diarization.py 通过隔离的 .venv 子进程调用，
避免主环境锁定 transformers<5 与 Nemotron-3 所需的 transformers>=5 冲突。
"""
from __future__ import annotations

import json
import os
import sys
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers.models.nemotron3_diarization import (
    Nemotron3DiarizationForAudioFrameClassification,
    Nemotron3DiarizationProcessor,
)


def _load_mono_audio(audio_path: Path, target_sr: int) -> np.ndarray:
    """读取原人声并转为目标采样率的单声道 float32 波形。"""
    samples, rate = sf.read(audio_path, dtype="float32", always_2d=True)
    audio = samples.mean(axis=1)
    if rate != target_sr:
        common = gcd(rate, target_sr)
        audio = resample_poly(audio, target_sr // common, rate // common).astype(np.float32, copy=False)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _select_device() -> str:
    if os.getenv("DEVICE", "").strip().lower() == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def run_diarization(model_dir: Path, audio_path: Path, output_path: Path) -> None:
    """运行 Nemotron-3 离线分人推理，并将毫秒级片段写入 JSON 文件。"""
    device = _select_device()
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    processor = Nemotron3DiarizationProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = Nemotron3DiarizationForAudioFrameClassification.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=dtype,
    ).to(device).eval()

    sampling_rate = int(processor.feature_extractor.sampling_rate)
    audio = _load_mono_audio(audio_path, sampling_rate)
    if audio.size == 0:
        output_path.write_text(json.dumps({"segments": []}, ensure_ascii=False), encoding="utf-8")
        return

    inputs = processor(audio, sampling_rate=sampling_rate, return_tensors="pt").to(device, dtype=dtype)
    with torch.inference_mode():
        logits = model(**inputs).logits
    raw_segments = processor.extract_speaker_dict(logits.float().cpu(), inputs["attention_mask"].cpu())[0]

    segments = [
        {
            "start": round(float(item["Start"]) * 1000),
            "end": round(float(item["End"]) * 1000),
            "speaker": int(item["Speaker"]),
        }
        for item in raw_segments
    ]
    output_path.write_text(json.dumps({"segments": segments}, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    if len(sys.argv) != 4:
        print("Usage: nemotron_diar_worker.py <model_dir> <audio_path> <output_json>", file=sys.stderr)
        return 2
    run_diarization(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
