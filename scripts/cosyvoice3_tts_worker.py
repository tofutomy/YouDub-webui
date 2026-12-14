"""Fun-CosyVoice3-0.5B 独立虚拟环境合成子进程。

在 CosyVoice 专属 venv 中执行，避免向 YouDub 主 .venv 引入冲突依赖；
包含 Windows 下 soundfile 替代 torchaudio.load 与按需 stub pyworld 的兼容处理。
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def _patch_windows_compat(repo_dir: Path) -> None:
    """注入 Matcha-TTS 路径、soundfile 读取兼容与无用依赖 stub。"""
    sys.path.insert(0, str(repo_dir))
    matcha_dir = repo_dir / "third_party" / "Matcha-TTS"
    if matcha_dir.is_dir():
        sys.path.insert(0, str(matcha_dir))

    # 部分 Windows 环境未编译 pyworld，CosyVoice3 推理链路实际不调用它，缺省时用空模块兜底
    try:
        import pyworld  # noqa: F401
    except ImportError:
        sys.modules["pyworld"] = types.ModuleType("pyworld")

    # torchaudio 2.11 默认依赖 torchcodec，在 Windows 上直接用 soundfile 读取更稳
    import torchaudio

    def _sf_load(path, *args, **kwargs):
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), sr

    torchaudio.load = _sf_load


def main(manifest: Path) -> None:
    request = json.loads(manifest.read_text(encoding="utf-8"))
    repo_dir = Path(request["repo_dir"]).resolve()
    model_dir = Path(request["model_dir"]).resolve()
    jobs = list(request.get("jobs") or [])
    progress = manifest.with_suffix(".progress")

    _patch_windows_compat(repo_dir)
    from cosyvoice.cli.cosyvoice import AutoModel

    print(f"正在加载 Fun-CosyVoice3 模型：{model_dir}", flush=True)
    cosyvoice = AutoModel(model_dir=str(model_dir))
    sample_rate = int(getattr(cosyvoice, "sample_rate", 24000))
    progress.touch()

    for job in jobs:
        output = Path(job["output"])
        if output.is_file():
            try:
                if sf.info(output).frames > 0:
                    continue
            except (OSError, RuntimeError):
                pass

        index = job["index"]
        text = str(job.get("text") or "").strip()
        temporary = output.with_suffix(".partial.wav")
        try:
            if not text:
                sf.write(temporary, np.zeros(int(sample_rate * 0.1), dtype=np.float32), sample_rate, subtype="PCM_16")
            else:
                instruct = str(job.get("instruct") or "You are a helpful assistant. 请用自然平稳的语气说这句话。<|endofprompt|>")
                prompt_wav = str(job["speaker"])
                torch.manual_seed(int(index))
                chunks = [
                    out["tts_speech"].detach().cpu().numpy().reshape(-1)
                    for out in cosyvoice.inference_instruct2(text, instruct, prompt_wav, stream=False)
                ]
                audio = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
                if len(audio) < sample_rate // 10 or not np.isfinite(audio).all() or float(np.max(np.abs(audio))) < 0.0001:
                    raise RuntimeError(f"第 {index} 句的 Fun-CosyVoice3 输出无效。")
                sf.write(temporary, audio.astype(np.float32), sample_rate, subtype="PCM_16")
            temporary.replace(output)
            progress.touch()
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Fun-CosyVoice3 已完成第 {index} 句", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
