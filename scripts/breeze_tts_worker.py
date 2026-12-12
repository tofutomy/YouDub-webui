"""使用 Breeze Voice Direction 合成配音，支持单独识别原句情绪。"""
from __future__ import annotations

import json
import sys
from math import isfinite
from pathlib import Path

INSTRUCTIONS = {
    "angry": "请用愤怒的语气说这句话。",
    "disgusted": "请用厌恶的语气说这句话。",
    "fearful": "请用恐惧的语气说这句话。",
    "sad": "请用难过的语气说这句话。",
    "happy": "请用高兴的语气说这句话。",
    "surprised": "请用惊讶的语气说这句话。",
    "neutral": "请用中性的语气说这句话。",
}
MANDARIN_INSTRUCTION = "用自然、清晰的标准普通话说。"
SENTENCE_MANDARIN_INSTRUCTION = MANDARIN_INSTRUCTION + "请按母语普通话的发音和声调朗读，保持原句的语气变化。"


def _select_emotion(scores: dict[str, float]) -> dict:
    if len(scores) < 2 or not all(isfinite(score) for score in scores.values()):
        raise RuntimeError("emotion2vec+ 返回的情绪得分不完整。")
    (top, score), (_, runner_up) = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:2]
    # 仅接受有对应语气指令且优势明显的预测，其他和未知标签回退到中性。
    accepted = top in INSTRUCTIONS and score >= 0.65 and score - runner_up >= 0.15
    return {"label": top if accepted else "neutral", "scores": scores,
            "reason": "detected" if accepted else "neutral_fallback"}


def _classify(jobs: list[dict], model_path: str, progress: Path) -> dict:
    import soundfile as sf
    from funasr import AutoModel

    model = None
    results = {}
    for job in jobs:
        if not job["text"]:
            continue
        path = job["emotion_audio"]
        record = {"label": "neutral", "scores": {}, "reason": "short_clip"}
        if sf.info(path).duration >= 0.8:
            if model is None:
                model = AutoModel(model=model_path, device="cpu", ncpu=2, disable_update=True)
            result, = model.generate(input=path, granularity="utterance", extract_embedding=False,
                                     disable_pbar=True)
            scores = {name.rsplit("/", 1)[-1]: float(score)
                      for name, score in zip(result["labels"], result["scores"], strict=True)}
            record = _select_emotion(scores)
        results[str(job["index"])] = record
        progress.touch()
    return results


def main(manifest: Path, phase: str) -> None:
    request = json.loads(manifest.read_text(encoding="utf-8"))
    jobs = request["jobs"]
    report = manifest.parent / "emotions.json"
    if phase == "emotion":
        print("正在分析每句原声的情绪", flush=True)
        emotions = _classify(jobs, request["emotion_model"], manifest.with_suffix(".progress"))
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
                    instruction = INSTRUCTIONS[emotions[str(index)]["label"]] + MANDARIN_INSTRUCTION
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
