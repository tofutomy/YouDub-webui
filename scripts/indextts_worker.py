"""由 IndexTTS 的独立 Python 环境离线执行语音合成。"""
from __future__ import annotations

import json
import sys
import wave
from pathlib import Path


def main(manifest: Path) -> None:
    import torch
    from indextts.infer_v2_5 import IndexTTS2

    request = json.loads(manifest.read_text(encoding="utf-8"))
    weights = Path(request["weights"])
    cache = weights / "hf_cache"
    required = (
        cache / "w2v-bert-2.0" / "config.json",
        cache / "w2v-bert-2.0" / "preprocessor_config.json",
        cache / "w2v-bert-2.0" / "model.safetensors",
        cache / "campplus_cn_common.bin",
        cache / "bigvgan" / "config.json",
        cache / "bigvgan" / "bigvgan_generator.pt",
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"缺少离线辅助权重：{path}")
    if not torch.cuda.is_available():
        raise RuntimeError("IndexTTS 2.5 未检测到可用的 NVIDIA CUDA 设备。")
    synthesizer = IndexTTS2(
        cfg_path=str(weights / "config.yaml"), model_dir=str(weights),
        use_bf16=torch.cuda.is_bf16_supported(), use_cuda_kernel=False, use_qwen_emo=False,
    )

    for job in request["jobs"]:
        output = Path(job["output"])
        partial = output.with_name(f".{output.stem}.partial.wav")
        try:
            if job["text"]:
                # 逐句固定随机种子，让失败重试和情绪强度对比使用相同的采样起点。
                torch.manual_seed(job["index"])
                synthesizer.infer(
                    spk_audio_prompt=job.get("speaker") or request["speaker"], text=job["text"], output_path=str(partial),
                    emo_audio_prompt=job["emotion_audio"], emo_alpha=request["alpha"], lang=request["language"],
                )
            else:
                # 保留空译文对应的编号和时间位置，交给混音阶段对齐。
                with wave.open(str(partial), "wb") as silence:
                    silence.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
                    silence.writeframes(b"\0" * 4410)
            partial.replace(output)
        finally:
            partial.unlink(missing_ok=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
