"""使用 Breeze Voice Direction 合成配音，支持单独识别原句情绪。"""
from __future__ import annotations

import json
import sys
from math import isfinite
from pathlib import Path

# 确保直接运行 scripts/breeze_tts_worker.py 时可导入同目录的情绪识别模块
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from breeze_emotion_engines import BASIC_INSTRUCTIONS, classify_emotions

INSTRUCTIONS = BASIC_INSTRUCTIONS
MANDARIN_INSTRUCTION = "用自然、清晰的标准普通话说。"
SENTENCE_MANDARIN_INSTRUCTION = MANDARIN_INSTRUCTION + "请按母语普通话的发音和声调朗读，保持原句的语气变化。"


def _resolve_emotion_instruction(record: dict) -> str:
    """从 emotions.json 单句记录生成最终的 Breeze 语气指令（兼容旧版纯标签格式）。"""
    direct = str(record.get("instruction") or "").strip()
    if direct:
        if not direct.endswith(("。", "！", "？")):
            direct += "。"
        return direct + MANDARIN_INSTRUCTION
    label = str(record.get("label") or "neutral")
    return INSTRUCTIONS.get(label, INSTRUCTIONS["neutral"]) + MANDARIN_INSTRUCTION


def main(manifest: Path, phase: str) -> None:
    request = json.loads(manifest.read_text(encoding="utf-8"))
    jobs = request["jobs"]
    report = manifest.parent / "emotions.json"
    if phase == "emotion":
        engine = str(request.get("emotion_engine") or "emotion2vec")
        models = dict(request.get("emotion_models") or {})
        if not models and request.get("emotion_model"):
            models = {"model": str(request["emotion_model"])}
        print(f"正在分析每句原声的情绪（引擎={engine}）", flush=True)
        emotions = classify_emotions(engine, jobs, models, manifest.with_suffix(".progress"))
        temp = report.with_suffix(".partial.json")
        temp.write_text(json.dumps(emotions, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(report)
        return

    import numpy as np
    import soundfile as sf

    emotions = None
    if request.get("use_emotion_labels", True):
        emotions = json.loads(report.read_text(encoding="utf-8"))

    sys.path.insert(0, request["source"])
    from breeze_infer.runtime import load_runtime, resolve_device, set_all_seeds, update_generation_config_for_breeze
    from breeze_infer.templates import get_template, prepare_inputs, select_template_name
    from models.fast_streaming import FastBreezeStreamingRuntime, FastStreamingConfig

    runtime = None
    for job in jobs:
        output = Path(job["output"])
        if output.is_file():
            try:
                if sf.info(output).frames > 0:
                    continue
            except (OSError, RuntimeError):
                # 仅有效的整段 WAV 可以在重试时复用。
                pass
        index, text = job["index"], job["text"]
        temporary = output.with_suffix(".partial.wav")
        try:
            if not text:
                sf.write(temporary, np.zeros(2400, dtype=np.float32), 24000, subtype="PCM_16")
            else:
                if runtime is None:
                    device = resolve_device()
                    if not device.startswith("cuda"):
                        raise RuntimeError("Breeze 语音合成需要 CUDA。")
                    tokenizer, model, codec = load_runtime(Path(request["model"]), device=device,
                                                           attn_implementation="eager")
                    update_generation_config_for_breeze(model)
                    config = FastStreamingConfig(max_new_tokens=750, max_seq_len=2048, fast_all=False,
                                                 repetition_penalty=1.1)
                    runtime = FastBreezeStreamingRuntime(model, codec, config, tokenizer=tokenizer)
                instruction = SENTENCE_MANDARIN_INSTRUCTION
                if emotions is not None:
                    instruction = _resolve_emotion_instruction(emotions[str(index)])
                item = {"id": str(index), "text": text, "speaker": "S0", "ref_audio_path": job["speaker"],
                        "ref_text": job["reference_text"], "instruction": instruction}
                set_all_seeds(index)
                inputs = prepare_inputs(tokenizer, codec, model, [item], get_template(select_template_name(item)),
                                        guidance_scale=4.0, guidance_scale_ref=None, guidance_scale_ins=None)
                chunks = [np.asarray(chunk.audio).reshape(-1)
                          for chunk in runtime.iter_audio_chunks(inputs, request_id=str(index), seed=index)]
                audio = np.concatenate(chunks) if chunks else np.empty(0)
                if len(audio) < runtime.sample_rate // 10 or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 0.0001:
                    raise RuntimeError(f"第 {index} 句的 Breeze 输出无效。")
                sf.write(temporary, audio, runtime.sample_rate, subtype="PCM_16")
            temporary.replace(output)
            manifest.with_suffix(".progress").touch()
        finally:
            temporary.unlink(missing_ok=True)
        print(f"已完成第 {index} 句", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
