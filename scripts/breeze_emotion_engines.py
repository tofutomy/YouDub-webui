"""Breeze TTS 2 自动情绪识别引擎集合。

支持四种本地情绪/语气识别引擎，统一输出供 Breeze Voice Direction 使用的
中文配音导演指令与诊断信息：
1. emotion2vec：原有 FunASR Emotion2Vec+ Base 7 分类基线；
2. bude_whisper：LAION BUD-E-Whisper + Empathic-Insight-Voice 40 维强度专家头；
3. midashenglm：小米 MiDashengLM-7B (BF16) 通用声学与副语言理解大模型；
4. qwen25_omni：Qwen2.5-Omni-7B (BF16 仅 Thinker) 音频+台词联合生成导演词。
"""
from __future__ import annotations

import gc
import math
import re
from pathlib import Path
from typing import Any

# 基础 7 分类情绪对应的默认中文指令（兼容原版 emotion2vec 输出格式）
BASIC_INSTRUCTIONS: dict[str, str] = {
    "angry": "请用愤怒的语气说这句话。",
    "disgusted": "请用厌恶的语气说这句话。",
    "fearful": "请用恐惧的语气说这句话。",
    "sad": "请用难过的语气说这句话。",
    "happy": "请用高兴的语气说这句话。",
    "surprised": "请用惊讶的语气说这句话。",
    "neutral": "请用中性的语气说这句话。",
}
DEFAULT_NEUTRAL_INSTRUCTION = BASIC_INSTRUCTIONS["neutral"]

# Empathic-Insight-Voice 中非离散情绪的人口属性、录音质量与双极风格头（不参与主情绪竞选，减少无效加载）
_NON_EMOTION_HEADS = frozenset({
    "age",
    "gender",
    "sex",
    "male",
    "female",
    "pitch",
    "speaker",
    "authenticity",
    "naturalness",
    "audio quality",
    "background noise",
    "recording quality",
    "confident vs. hesitant",
    "high-pitched vs. low-pitched",
    "monotone vs. expressive",
    "serious vs. humorous",
    "soft vs. harsh",
    "submissive vs. dominant",
    "vulnerable vs. emotionally detached",
    "warm vs. cold",
})

# 精确覆盖 Empathic-Insight-Voice-Large 全部 40 个 EmoNet 情绪专家头
_EMPATHIC_EMOTION_ZH: dict[str, str] = {
    "affection": "亲切温暖",
    "amusement": "轻松逗趣、带点笑意",
    "anger": "愤怒不满",
    "astonishment surprise": "惊讶意外",
    "awe": "惊叹震撼",
    "bitterness": "无奈酸涩",
    "concentration": "专注沉稳",
    "confusion": "疑惑不解",
    "contemplation": "思索斟酌",
    "contempt": "轻蔑吐槽",
    "contentment": "舒心满足",
    "disappointment": "失望惋惜",
    "disgust": "厌恶嫌弃",
    "distress": "焦急不安",
    "doubt": "怀疑质疑",
    "elation": "兴奋愉悦",
    "embarrassment": "窘迫不好意思",
    "emotional numbness": "平淡麻木",
    "fatigue exhaustion": "疲惫乏力",
    "fear": "恐惧紧张",
    "helplessness": "无助无奈",
    "hope enthusiasm optimism": "充满热情和期待",
    "impatience and irritability": "焦躁不耐烦",
    "infatuation": "着迷喜爱",
    "interest": "兴致勃勃",
    "intoxication altered states of consciousness": "恍惚迷离",
    "jealousy & envy": "羡慕嫉妒",
    "longing": "向往期盼",
    "malevolence malice": "阴冷恶意",
    "pain": "痛苦吃力",
    "pleasure ecstasy": "畅快亢奋",
    "pride": "自豪得意",
    "relief": "松了口气、释然",
    "sadness": "难过低落",
    "sexual lust": "炽热低哑",
    "shame": "羞愧难堪",
    "sourness": "酸溜溜不满",
    "surprise": "惊讶意外",
    "teasing": "调侃打趣",
    "thankfulness gratitude": "真诚感激",
    "triumph": "得意振奋",
}

# 用于清理大模型生成指令中的多余前缀、引号、换行与标点
_PREFIX_CLEAN_RE = re.compile(
    r"^(?:配音导演指令|配音指令|导演指令|语气指令|指令|输出|回答|答案)\s*[:：\-—]*\s*"
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def sanitize_breeze_instruction(raw_text: str) -> str:
    """将大模型输出的开放式文本规范化为单句中文 Breeze 导演指令。"""
    text = (raw_text or "").strip()
    if not text:
        return DEFAULT_NEUTRAL_INSTRUCTION
    # 只保留第一条有效非空行，剔除解释性段落与 markdown 符号
    lines = [line.strip(" \t\r\n-*•>\"'“”‘’`[]【】") for line in text.splitlines()]
    first = next((line for line in lines if line), "")
    first = _PREFIX_CLEAN_RE.sub("", first).strip(" \t\"'“”‘’`[]【】")
    # 去掉模型可能重复附带的普通话后缀，避免与 Breeze 固定指令叠加
    first = first.replace("用自然、清晰的标准普通话说。", "").replace("用自然、清晰的标准普通话说", "").strip()
    # 仅保留第一句中文导演指令，防止模型输出冗长分析
    for sep in ("。", "！", "!", "\n"):
        if sep in first:
            head = first.split(sep, 1)[0].strip()
            if len(_CJK_RE.findall(head)) >= 4:
                first = head
                break
    if len(_CJK_RE.findall(first)) < 3:
        return DEFAULT_NEUTRAL_INSTRUCTION
    if len(first) > 48:
        first = first[:48].rstrip("，,、；;：:")
    if not first.endswith(("。", "！", "？")):
        first += "。"
    return first


def _load_mono_16k(path: str, *, max_seconds: float | None = 30.0):
    """读取本地音频并统一为 16kHz 单声道 float32 numpy 数组。"""
    import librosa
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    audio = np.asarray(audio, dtype=np.float32)
    if max_seconds is not None:
        max_samples = int(max_seconds * 16000)
        if len(audio) > max_samples:
            audio = audio[:max_samples]
    return audio


def _select_emotion2vec(scores: dict[str, float]) -> dict[str, Any]:
    """沿用原版 emotion2vec+ 的置信度与领先幅度阈值筛选规则。"""
    if len(scores) < 2 or not all(math.isfinite(score) for score in scores.values()):
        raise RuntimeError("emotion2vec+ 返回的情绪得分不完整。")
    (top, score), (_, runner_up) = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:2]
    # 仅接受有对应语气指令且优势明显的预测，其他和未知标签回退到中性。
    accepted = top in BASIC_INSTRUCTIONS and score >= 0.65 and score - runner_up >= 0.15
    label = top if accepted else "neutral"
    return {
        "engine": "emotion2vec",
        "label": label,
        "instruction": BASIC_INSTRUCTIONS[label],
        "scores": scores,
        "reason": "detected" if accepted else "neutral_fallback",
    }


def _classify_emotion2vec(jobs: list[dict], model_path: str, progress: Path) -> dict[str, dict[str, Any]]:
    """使用 FunASR Emotion2Vec+ Base 对原句音频执行 7 分类。"""
    import soundfile as sf
    from funasr import AutoModel

    model = None
    results: dict[str, dict[str, Any]] = {}
    for job in jobs:
        if not job["text"]:
            continue
        path = job["emotion_audio"]
        record: dict[str, Any] = {
            "engine": "emotion2vec",
            "label": "neutral",
            "instruction": DEFAULT_NEUTRAL_INSTRUCTION,
            "scores": {},
            "reason": "short_clip",
        }
        if sf.info(path).duration >= 0.8:
            if model is None:
                model = AutoModel(model=model_path, device="cpu", ncpu=2, disable_update=True)
            result, = model.generate(
                input=path, granularity="utterance", extract_embedding=False, disable_pbar=True
            )
            scores = {
                name.rsplit("/", 1)[-1]: float(score)
                for name, score in zip(result["labels"], result["scores"], strict=True)
            }
            record = _select_emotion2vec(scores)
        results[str(job["index"])] = record
        progress.touch()
    return results


def _parse_empathic_head_name(pth_path: Path) -> str:
    """从 Empathic-Insight 权重文件名提取情绪或属性名称。"""
    stem = pth_path.stem
    if stem.startswith("model_"):
        stem = stem[len("model_"):]
    for suffix in ("_best", "_last", "_final"):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
    return stem.replace("_", " ").strip()


def _infer_empathic_mlp(state_dict: dict[str, Any]):
    """根据 checkpoint 权重张量形状动态构建 FullEmbeddingMLP，兼容 Small/Large 版本。"""
    import torch.nn as nn

    # 兼容 torch.compile 保存的 _orig_mod. 前缀
    cleaned = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    if "proj.weight" not in cleaned:
        raise ValueError(f"Empathic-Insight 权重缺少 proj.weight：{sorted(cleaned)[:6]}")
    proj_out, proj_in = cleaned["proj.weight"].shape

    # 按索引顺序解析 mlp.<idx>.weight 中的线性层维度
    mlp_linear_indices = sorted(
        int(key.split(".")[1])
        for key in cleaned
        if key.startswith("mlp.") and key.endswith(".weight")
    )
    if not mlp_linear_indices:
        raise ValueError("Empathic-Insight 权重缺少 mlp 线性层。")

    class _DynamicEmpathicMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(proj_in, proj_out)
            # 按原索引占位构造 Sequential，使 state_dict 键名精确对齐
            max_idx = mlp_linear_indices[-1]
            modules: list[nn.Module] = []
            prev_out = proj_out
            for idx in range(max_idx + 1):
                if idx in mlp_linear_indices:
                    out_dim, in_dim = cleaned[f"mlp.{idx}.weight"].shape
                    modules.append(nn.Linear(in_dim, out_dim))
                    prev_out = out_dim
                elif idx == 0 or (idx - 1) in mlp_linear_indices:
                    modules.append(nn.ReLU())
                else:
                    modules.append(nn.Dropout(0.0))
            self.mlp = nn.Sequential(*modules)
            self._out_dim = prev_out

        def forward(self, x):
            return self.mlp(self.proj(x))

    head = _DynamicEmpathicMLP()
    head.load_state_dict(cleaned, strict=True)
    head.eval()
    return head


def build_bude_instruction(scores: dict[str, float]) -> dict[str, Any]:
    """将 Empathic-Insight 40 维连续情绪强度分（0~4 分）转化为中文 Breeze 导演词。"""
    # 分离出情绪分与唤醒度等维度分
    arousal = None
    valence = None
    emotion_scores: dict[str, float] = {}
    for name, value in scores.items():
        if not math.isfinite(value):
            continue
        low = name.strip().lower()
        if low == "arousal":
            arousal = value
            continue
        if low == "valence":
            valence = value
            continue
        if low in _NON_EMOTION_HEADS:
            continue
        emotion_scores[name] = value

    ranked = sorted(emotion_scores.items(), key=lambda item: item[1], reverse=True)
    top5 = {name: round(val, 3) for name, val in ranked[:5]}
    if not ranked:
        return {
            "engine": "bude_whisper",
            "label": "neutral",
            "instruction": DEFAULT_NEUTRAL_INSTRUCTION,
            "scores": top5,
            "reason": "neutral_fallback",
        }

    top_name, top_val = ranked[0]
    top_zh = _EMPATHIC_EMOTION_ZH.get(top_name.lower(), top_name)

    # 低强度区间回退中性或按唤醒度区分平静/紧凑解说
    if top_val < 1.10:
        if arousal is not None and arousal >= 2.3:
            instruction = "请用节奏紧凑、精神饱满的解说语气说这句话。"
        elif arousal is not None and arousal <= 1.2:
            instruction = "请用平静低沉、舒缓自然的语气说这句话。"
        else:
            instruction = DEFAULT_NEUTRAL_INSTRUCTION
        return {
            "engine": "bude_whisper",
            "label": "neutral",
            "instruction": instruction,
            "scores": top5,
            "arousal": round(arousal, 3) if arousal is not None else None,
            "valence": round(valence, 3) if valence is not None else None,
            "reason": "neutral_fallback",
        }

    # 按 0~4 分连续强度划分三档语气副词
    if top_val >= 3.0:
        degree = "强烈而富有感染力的"
    elif top_val >= 2.2:
        degree = "明显"
    else:
        degree = "略带"

    phrase = f"{degree}{top_zh}"

    # 若次高情绪也较显著且与主情绪接近，则融合复合语气
    if len(ranked) >= 2:
        sec_name, sec_val = ranked[1]
        sec_zh = _EMPATHIC_EMOTION_ZH.get(sec_name.lower(), sec_name)
        if sec_val >= 1.85 and top_val - sec_val <= 0.65 and sec_zh != top_zh:
            phrase += f"、夹杂一丝{sec_zh}"

    # 结合唤醒度补充语速与能量提示
    if arousal is not None and arousal >= 2.6:
        phrase += "且语速稍快"
    elif arousal is not None and arousal <= 1.1:
        phrase += "且语速沉稳偏慢"

    instruction = f"请用{phrase}的语气说这句话。"
    return {
        "engine": "bude_whisper",
        "label": top_name,
        "instruction": instruction,
        "scores": top5,
        "arousal": round(arousal, 3) if arousal is not None else None,
        "valence": round(valence, 3) if valence is not None else None,
        "reason": "detected",
    }


def _classify_bude_whisper(
    jobs: list[dict], models: dict[str, str], progress: Path
) -> dict[str, dict[str, Any]]:
    """先批量提取 BUD-E-Whisper 编码特征，再流式逐个加载 Empathic-Insight 专家头打分。"""
    import soundfile as sf
    import torch
    from transformers import AutoFeatureExtractor, WhisperModel

    encoder_dir = Path(models["encoder"])
    heads_dir = Path(models["heads"])
    head_paths = sorted(heads_dir.glob("*.pth"))
    if not head_paths:
        raise FileNotFoundError(f"未在 {heads_dir} 找到 Empathic-Insight 权重文件（*.pth）。")

    # 筛选出有效时长切片，过短片段直接回退中性
    results: dict[str, dict[str, Any]] = {}
    valid_jobs: list[dict] = []
    for job in jobs:
        if not job["text"]:
            continue
        if sf.info(job["emotion_audio"]).duration < 0.5:
            results[str(job["index"])] = {
                "engine": "bude_whisper",
                "label": "neutral",
                "instruction": DEFAULT_NEUTRAL_INSTRUCTION,
                "scores": {},
                "reason": "short_clip",
            }
            progress.touch()
        else:
            valid_jobs.append(job)

    if not valid_jobs:
        return results

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"正在加载 BUD-E-Whisper 编码器（{len(valid_jobs)} 句，设备={device}）", flush=True)
    extractor = AutoFeatureExtractor.from_pretrained(str(encoder_dir))
    whisper = WhisperModel.from_pretrained(str(encoder_dir), dtype=dtype)
    encoder = whisper.encoder.to(device).eval()
    del whisper

    # 第一步：批量抽取全部句子的 1500x768 编码特征并暂存在 CPU 内存中（fp16 约 2.3MB/句）
    embeddings: list[torch.Tensor] = []
    enc_batch = 16 if device == "cuda" else 4
    with torch.inference_mode():
        for start in range(0, len(valid_jobs), enc_batch):
            batch_jobs = valid_jobs[start:start + enc_batch]
            waves = [_load_mono_16k(j["emotion_audio"], max_seconds=30.0) for j in batch_jobs]
            feats = extractor(waves, sampling_rate=16000, return_tensors="pt").input_features
            feats = feats.to(device=device, dtype=dtype)
            hidden = encoder(feats).last_hidden_state
            flat = hidden.reshape(hidden.shape[0], -1).detach().to(device="cpu", dtype=dtype)
            embeddings.append(flat)
            progress.touch()

    all_embeddings = torch.cat(embeddings, dim=0)
    del embeddings, encoder, extractor
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    # 第二步：逐个流式加载情绪头到 GPU，一次性为全部句子打分，避免同时常驻数十 GB 权重
    per_job_scores: list[dict[str, float]] = [{} for _ in valid_jobs]
    score_batch = 32 if device == "cuda" else 8
    selected_heads = [
        (pth, _parse_empathic_head_name(pth))
        for pth in head_paths
        if _parse_empathic_head_name(pth).lower() not in _NON_EMOTION_HEADS
    ]
    print(f"正在运行 {len(selected_heads)} 个 Empathic-Insight 情绪专家头", flush=True)
    with torch.inference_mode():
        for head_idx, (pth, head_name) in enumerate(selected_heads, 1):
            state_dict = torch.load(pth, map_location="cpu", weights_only=True)
            head = _infer_empathic_mlp(state_dict).to(device=device, dtype=dtype)
            del state_dict
            preds: list[float] = []
            for start in range(0, all_embeddings.shape[0], score_batch):
                chunk = all_embeddings[start:start + score_batch].to(device=device, dtype=dtype)
                out = head(chunk).reshape(-1).float().cpu().tolist()
                preds.extend(out)
            for row_scores, val in zip(per_job_scores, preds, strict=True):
                row_scores[head_name] = float(val)
            del head
            if device == "cuda" and head_idx % 8 == 0:
                torch.cuda.empty_cache()
            progress.touch()

    del all_embeddings
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    for job, scores in zip(valid_jobs, per_job_scores, strict=True):
        results[str(job["index"])] = build_bude_instruction(scores)
    return results


_MIDASHENG_PROMPT = (
    "请仔细聆听这段人声的语调起伏、情感色彩、语速快慢、声音能量和副语言特征"
    "（如兴奋、惊讶、强调、笑意、吐槽、急促、沉稳讲解等），"
    "然后用一句简洁的中文配音导演指令说明应该怎么念这句话。"
    "请具体写出真实听到的情绪、强弱和语速节奏，不要敷衍地一律写成中性；"
    "直接输出一句以“请用”开头、14 到 32 个汉字以内的中文指令，不要解释或复述台词。"
)


def _classify_midashenglm(
    jobs: list[dict], models: dict[str, str], progress: Path
) -> dict[str, dict[str, Any]]:
    """使用小米 MiDashengLM-7B (BF16) 批量理解原声副语言并直接生成中文配音导演指令。"""
    import soundfile as sf
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    model_dir = Path(models["model"])
    results: dict[str, dict[str, Any]] = {}
    valid_jobs: list[dict] = []
    for job in jobs:
        if not job["text"]:
            continue
        if sf.info(job["emotion_audio"]).duration < 0.5:
            results[str(job["index"])] = {
                "engine": "midashenglm",
                "label": "neutral",
                "instruction": DEFAULT_NEUTRAL_INSTRUCTION,
                "raw_output": "",
                "reason": "short_clip",
            }
            progress.touch()
        else:
            valid_jobs.append(job)

    if not valid_jobs:
        return results

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"正在加载 MiDashengLM-7B（{len(valid_jobs)} 句，设备={device}，精度={dtype}）", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=dtype, trust_remote_code=True
    ).to(device).eval()

    # 省略 system 角色以沿用 MiDashengLM 默认提示词，避免触发性能衰减警告
    batch_size = 8 if device == "cuda" else 1
    with torch.inference_mode():
        for start in range(0, len(valid_jobs), batch_size):
            batch_jobs = valid_jobs[start:start + batch_size]
            conversations = [
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio", "audio": "placeholder"},
                            {"type": "text", "text": _MIDASHENG_PROMPT},
                        ],
                    }
                ]
                for _ in batch_jobs
            ]
            texts = [
                processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
                for conv in conversations
            ]
            audios = [_load_mono_16k(j["emotion_audio"], max_seconds=30.0) for j in batch_jobs]
            inputs = processor(text=texts, audio=audios, return_tensors="pt", padding=True)
            inputs = {
                k: (v.to(device=device, dtype=dtype) if torch.is_floating_point(v) else v.to(device))
                for k, v in inputs.items()
            }
            generated = model.generate(
                **inputs,
                max_new_tokens=56,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            # MiDashengLM 使用 inputs_embeds 调用 decoder.generate，默认只返回新生成 token
            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
            for job, raw in zip(batch_jobs, decoded, strict=True):
                instruction = sanitize_breeze_instruction(raw)
                is_neutral = instruction == DEFAULT_NEUTRAL_INSTRUCTION
                results[str(job["index"])] = {
                    "engine": "midashenglm",
                    "label": "neutral" if is_neutral else "directed",
                    "instruction": instruction,
                    "raw_output": raw.strip(),
                    "reason": "neutral_fallback" if is_neutral else "generated",
                }
            progress.touch()

    del model, processor, tokenizer
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return results


def _build_qwen_omni_prompt(src: str, dst: str) -> str:
    """构造兼顾原声真实语气与台词语境的 Qwen2.5-Omni 导演指令提示词。"""
    context_lines = []
    if src:
        context_lines.append(f"原台词：{src[:180]}")
    if dst:
        context_lines.append(f"中文译文：{dst[:120]}")
    context_block = ("\n".join(context_lines) + "\n") if context_lines else ""
    return (
        "请仔细聆听这段原声音频的真实语调起伏、情绪强弱、语速节奏与重音，并结合下面的台词语境，为中文配音演员写一句配音导演指令。\n"
        f"{context_block}"
        "要求：\n"
        "1. 严格忠实于原声的真实语气与情绪强度，具体描述情绪色彩与语速节奏（如兴奋急促、惊讶强调、轻松调侃、焦急紧张、平静沉稳讲解等）；\n"
        "2. 直接输出一句以“请用”开头、14 到 32 个汉字以内的中文指令，例如“请用兴奋而语速稍快的语气说这句话。”；\n"
        "3. 只输出这一句指令，不要引号、序号、复述台词或任何解释。"
    )


def _classify_qwen25_omni(
    jobs: list[dict], models: dict[str, str], progress: Path
) -> dict[str, dict[str, Any]]:
    """使用 Qwen2.5-Omni-7B Thinker (BF16) 联合分析原声与台词生成中文导演指令。"""
    import soundfile as sf
    import torch
    from transformers import AutoTokenizer, Qwen2_5OmniThinkerForConditionalGeneration, WhisperFeatureExtractor

    model_dir = Path(models["model"])
    results: dict[str, dict[str, Any]] = {}
    valid_jobs: list[dict] = []
    for job in jobs:
        if not job["text"]:
            continue
        if sf.info(job["emotion_audio"]).duration < 0.5:
            results[str(job["index"])] = {
                "engine": "qwen25_omni",
                "label": "neutral",
                "instruction": DEFAULT_NEUTRAL_INSTRUCTION,
                "raw_output": "",
                "reason": "short_clip",
            }
            progress.touch()
        else:
            valid_jobs.append(job)

    if not valid_jobs:
        return results

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"正在加载 Qwen2.5-Omni-7B Thinker（{len(valid_jobs)} 句，设备={device}，精度={dtype}）", flush=True)
    # 仅加载纯音频特征提取器与分词器，无需触发依赖 torchvision 的视觉/视频处理器
    feature_extractor = WhisperFeatureExtractor.from_pretrained(str(model_dir))
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    tokenizer.padding_side = "left"
    audio_token = getattr(tokenizer, "audio_token", "<|AUDIO|>") or "<|AUDIO|>"
    audio_bos = getattr(tokenizer, "audio_bos_token", "<|audio_bos|>") or "<|audio_bos|>"
    audio_eos = getattr(tokenizer, "audio_eos_token", "<|audio_eos|>") or "<|audio_eos|>"
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        str(model_dir), dtype=dtype
    ).to(device).eval()

    system_prompt = (
        "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
        "capable of perceiving auditory and visual inputs, as well as generating text and speech."
    )
    batch_size = 4 if device == "cuda" else 1
    with torch.inference_mode():
        for start in range(0, len(valid_jobs), batch_size):
            batch_jobs = valid_jobs[start:start + batch_size]
            audios = [_load_mono_16k(j["emotion_audio"], max_seconds=30.0) for j in batch_jobs]
            audio_inputs = feature_extractor(
                audios,
                sampling_rate=16000,
                padding="max_length",
                return_attention_mask=True,
                return_tensors="pt",
            )
            feature_attention_mask = audio_inputs.pop("attention_mask")
            # 按 Qwen2.5-Omni 音频编码器的下采样规则计算每句音频对应的 <|AUDIO|> token 数
            input_lengths = (feature_attention_mask.sum(-1) - 1) // 2 + 1
            audio_lengths = ((input_lengths - 2) // 2 + 1).tolist()

            texts = []
            for job, audio_len in zip(batch_jobs, audio_lengths, strict=True):
                user_prompt = _build_qwen_omni_prompt(
                    str(job.get("src") or "").strip(),
                    str(job.get("text") or "").strip(),
                )
                texts.append(
                    f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
                    f"<|im_start|>user\n{audio_bos}{audio_token * int(audio_len)}{audio_eos}{user_prompt}<|im_end|>\n"
                    "<|im_start|>assistant\n"
                )

            text_inputs = tokenizer(texts, padding=True, return_tensors="pt")
            inputs = {
                **text_inputs,
                "input_features": audio_inputs["input_features"],
                "feature_attention_mask": feature_attention_mask,
            }
            inputs = {
                k: (v.to(device=device, dtype=dtype) if torch.is_floating_point(v) else v.to(device))
                for k, v in inputs.items()
            }
            prompt_len = inputs["input_ids"].shape[1]
            generated = model.generate(
                **inputs,
                max_new_tokens=60,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            new_tokens = generated[:, prompt_len:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for job, raw in zip(batch_jobs, decoded, strict=True):
                instruction = sanitize_breeze_instruction(raw)
                is_neutral = instruction == DEFAULT_NEUTRAL_INSTRUCTION
                results[str(job["index"])] = {
                    "engine": "qwen25_omni",
                    "label": "neutral" if is_neutral else "directed",
                    "instruction": instruction,
                    "raw_output": raw.strip(),
                    "reason": "neutral_fallback" if is_neutral else "generated",
                }
            progress.touch()

    del model, tokenizer, feature_extractor
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return results


def classify_emotions(
    engine: str, jobs: list[dict], models: dict[str, str], progress: Path
) -> dict[str, dict[str, Any]]:
    """按指定引擎分派原句情绪/语气识别任务。"""
    normalized = (engine or "emotion2vec").strip().lower()
    if normalized == "emotion2vec":
        return _classify_emotion2vec(jobs, models["model"], progress)
    if normalized == "bude_whisper":
        return _classify_bude_whisper(jobs, models, progress)
    if normalized == "midashenglm":
        return _classify_midashenglm(jobs, models, progress)
    if normalized == "qwen25_omni":
        return _classify_qwen25_omni(jobs, models, progress)
    raise ValueError(f"不支持的 Breeze 情绪识别引擎：{engine}")
