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

# Empathic-Insight-Voice 中参与声学风格增强的 4 个双极风格头（不参与主情绪竞选，但用于补充张力/压迫感/冷暖/相对音区）
_STYLE_BIPOLAR_HEADS = frozenset({
    "high-pitched vs. low-pitched",
    "monotone vs. expressive",
    "submissive vs. dominant",
    "warm vs. cold",
})

# Empathic-Insight-Voice 中非离散情绪的人口属性、录音质量与其余双极头（不参与主情绪竞选，减少无效加载）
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
    "amusement": "轻松逗趣",
    "anger": "不满",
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
    "hope enthusiasm optimism": "热情和期待",
    "impatience and irritability": "焦躁不耐烦",
    "infatuation": "着迷喜爱",
    "interest": "兴致",
    "intoxication altered states of consciousness": "恍惚迷离",
    "jealousy & envy": "羡慕嫉妒",
    "longing": "向往期盼",
    "malevolence malice": "阴冷恶意",
    "pain": "痛苦吃力",
    "pleasure ecstasy": "畅快亢奋",
    "pride": "自豪得意",
    "relief": "轻松释然",
    "sadness": "难过低落",
    "sexual lust": "炽热低哑",
    "shame": "羞愧难堪",
    "sourness": "酸溜溜不满",
    "surprise": "惊讶意外",
    "teasing": "调侃打趣",
    "thankfulness gratitude": "真诚感激",
    "triumph": "振奋",
}

# 部分情绪词的高强度形态本身自带程度语义（如“兴致勃勃”“愤怒”），按低/中/高三档单独选词，避免与程度副词叠成过火指令
_TIERED_EMOTION_PHRASES: dict[str, tuple[str, str, str]] = {
    "anger": ("略带不满", "带着不满", "愤怒"),
    "hope enthusiasm optimism": ("略带期待", "带着期待", "热情和期待"),
    "impatience and irritability": ("略带焦躁", "带着焦躁", "焦躁不耐烦"),
    "interest": ("略带兴致", "带着兴致", "兴致勃勃"),
    "triumph": ("略带振奋", "带着振奋", "自信振奋"),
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


def build_bude_instruction(
    scores: dict[str, float],
    *,
    speaker_pitch_median: float | None = None,
) -> dict[str, Any]:
    """将 Empathic-Insight 40 维连续情绪强度分（0~4 分）及双极声学风格头转化为中文导演词。"""
    # 分离出情绪分、唤醒度/效价与 4 个声学双极风格头
    arousal = None
    valence = None
    expressive = None
    dominant = None
    warm_cold = None
    pitch = None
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
        if low == "monotone vs. expressive":
            expressive = value
            continue
        if low == "submissive vs. dominant":
            dominant = value
            continue
        if low == "warm vs. cold":
            warm_cold = value
            continue
        if low == "high-pitched vs. low-pitched":
            pitch = value
            continue
        if low in _NON_EMOTION_HEADS:
            continue
        emotion_scores[name] = value

    ranked = sorted(emotion_scores.items(), key=lambda item: item[1], reverse=True)
    top5 = {name: round(val, 3) for name, val in ranked[:5]}
    style_meta = {
        k: round(v, 3)
        for k, v in (
            ("expressive", expressive),
            ("dominant", dominant),
            ("warm_cold", warm_cold),
            ("pitch", pitch),
        )
        if v is not None
    }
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

    # 低强度区间回退中性或按唤醒度/表现张力区分平静与紧凑解说
    if top_val < 1.10:
        if (expressive is not None and expressive >= 2.6) or (arousal is not None and arousal >= 2.3):
            instruction = "请用节奏紧凑、精神饱满的解说语气说这句话。"
        elif (expressive is not None and expressive <= 1.6) or (arousal is not None and arousal <= 1.2):
            instruction = "请用平静自然的语气说这句话。"
        else:
            instruction = DEFAULT_NEUTRAL_INSTRUCTION
        return {
            "engine": "bude_whisper",
            "label": "neutral",
            "instruction": instruction,
            "scores": top5,
            "arousal": round(arousal, 3) if arousal is not None else None,
            "valence": round(valence, 3) if valence is not None else None,
            **({"style": style_meta} if style_meta else {}),
            "reason": "neutral_fallback",
        }

    # 结合同说话人基线判定音区偏移，避免天生低音或高音的说话人每句都重复标注声线高低
    pitch_note: str | None = None
    if pitch is not None:
        if speaker_pitch_median is not None:
            delta = pitch - speaker_pitch_median
            if delta >= 0.45 or pitch >= 3.15:
                pitch_note = "声线偏低沉"
            elif delta <= -0.45 or pitch <= 0.85:
                pitch_note = "声线偏高"
        else:
            if pitch >= 2.8:
                pitch_note = "声线偏低沉"
            elif pitch <= 1.1:
                pitch_note = "声线偏高"

    # 判断是否属于“表现力克制但负效价明显”的低沉压抑态（防止沙哑低声因 arousal 虚高被误判为急促激动）
    restrained = expressive is not None and expressive <= 2.15
    grief_cluster = [
        (name, val)
        for name, val in ranked
        if name.lower() in ("sadness", "disappointment", "bitterness", "fatigue exhaustion", "helplessness")
        and val >= 1.40
    ]

    if restrained and valence is not None and valence <= -1.0 and grief_cluster:
        grief_zh = "与".join(_EMPATHIC_EMOTION_ZH[n.lower()] for n, _ in grief_cluster[:2])
        parts = ["克制压低", f"透着{grief_zh}"]
        # 低沉克制态最多补充 1 项音区/温度提示，保持自然克制不演过头
        if pitch_note:
            parts.append(pitch_note)
        elif warm_cold is not None and warm_cold <= -1.0:
            parts.append("语气偏冷")
        parts.append("语速稍慢")
        phrase = "，".join(parts)
    else:
        # 1. 按 0~4 分连续强度划分三档语气副词（保持自然克制，避免高服从模型过度夸张）
        high_energy = (expressive is not None and expressive >= 3.1) or (
            expressive is not None and arousal is not None and arousal >= 3.0
        )
        mid_energy = expressive is not None and (
            expressive >= 2.55 or (arousal is not None and arousal >= 2.35)
        )
        # Interest 是讲解类视频的日常底色，中档门槛略收紧，且表达克制、唤醒度偏低时不升到“带着兴致”
        is_interest = top_name.lower() == "interest"
        mid_threshold = 2.5 if is_interest else 2.2
        mid_energy_threshold = 2.2 if is_interest else 1.85
        interest_restrained = is_interest and restrained and (arousal is None or arousal < 2.35)

        if top_val >= 3.0 or (top_val >= 2.5 and high_energy):
            tier = 2
            degree = "强烈的" if expressive is not None else "强烈而富有感染力的"
        elif (not interest_restrained) and (
            top_val >= mid_threshold or (top_val >= mid_energy_threshold and mid_energy)
        ):
            tier = 1
            degree = "带着" if expressive is not None else "明显"
        else:
            tier = 0
            degree = "略带"

        tiered = _TIERED_EMOTION_PHRASES.get(top_name.lower())
        emo_phrase = tiered[tier] if tiered is not None else f"{degree}{top_zh}"

        # 若次高情绪也较显著且与主情绪接近，则融合复合语气（跳过纯中性 Interest 等，避免挤占真实情绪）
        neutral_like = {"interest", "concentration", "contemplation"}
        sec_threshold = 1.50 if expressive is not None else 1.85
        for sec_name, sec_val in ranked[1:4]:
            if expressive is not None and sec_name.lower() in neutral_like:
                continue
            sec_zh = _EMPATHIC_EMOTION_ZH.get(sec_name.lower(), sec_name)
            if sec_val >= sec_threshold and top_val - sec_val <= 0.65 and sec_zh != top_zh:
                emo_phrase += f"、夹杂一丝{sec_zh}"
                break

        # 2. 若启用了双极声学风格头，按优先级最多选取 2 项克制风格修饰，避免多层强词叠加过火
        if style_meta:
            style_notes: list[str] = []
            # 优先级 1：结合表达张力（抑扬顿挫）与唤醒度（能量高低）区分“高能外放”和“中能生动重音”
            if expressive is not None and expressive >= 3.2 and arousal is not None and arousal >= 3.0:
                style_notes.append("情绪饱满有力")
            elif expressive is not None and expressive >= 2.75:
                if arousal is not None and arousal >= 2.65:
                    style_notes.append("情绪起伏明显")
                else:
                    style_notes.append("语气生动、重音分明")
            elif expressive is not None and expressive >= 2.5 and arousal is not None and arousal >= 2.4:
                style_notes.append("语气鲜明")
            # 优先级 2：语速变化
            if arousal is not None and arousal >= 2.65 and not restrained:
                style_notes.append("语速偏快")
            elif arousal is not None and arousal <= 1.2:
                style_notes.append("语速稍慢")
            # 优先级 3：压迫感 / 冷暖态度（二选一，不重复堆叠）
            if dominant is not None and dominant >= 2.2:
                style_notes.append("语气强硬")
            elif warm_cold is not None and warm_cold <= -1.1:
                style_notes.append("语气偏冷")
            elif warm_cold is not None and warm_cold >= 1.1:
                style_notes.append("温暖亲切")
            # 优先级 4：相对音区偏移
            if pitch_note:
                style_notes.append(pitch_note)

            phrase = "，".join([emo_phrase, *style_notes[:2]])
        else:
            # 兼容仅传入基础情绪分+唤醒度的调用（如单元测试）
            phrase = emo_phrase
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
        **({"style": style_meta} if style_meta else {}),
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
        if (
            _parse_empathic_head_name(pth).lower() not in _NON_EMOTION_HEADS
            or _parse_empathic_head_name(pth).lower() in _STYLE_BIPOLAR_HEADS
        )
    ]
    print(f"正在运行 {len(selected_heads)} 个 Empathic-Insight 情绪与风格专家头", flush=True)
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

    # 按说话人统计音高中位数，用于计算单句相对音高变化（至少 3 句才启用基线，防单句/极短片失真）
    speaker_pitches: dict[str, list[float]] = {}
    for job, scores in zip(valid_jobs, per_job_scores, strict=True):
        spk_key = str(job.get("speaker_key") or job.get("speaker") or "all")
        for k, v in scores.items():
            if k.strip().lower() == "high-pitched vs. low-pitched" and math.isfinite(v):
                speaker_pitches.setdefault(spk_key, []).append(float(v))
                break
    speaker_pitch_medians: dict[str, float] = {}
    for spk_key, vals in speaker_pitches.items():
        if len(vals) >= 3:
            ordered = sorted(vals)
            mid = len(ordered) // 2
            speaker_pitch_medians[spk_key] = (
                ordered[mid] if len(ordered) % 2 == 1 else (ordered[mid - 1] + ordered[mid]) / 2.0
            )

    for job, scores in zip(valid_jobs, per_job_scores, strict=True):
        spk_key = str(job.get("speaker_key") or job.get("speaker") or "all")
        results[str(job["index"])] = build_bude_instruction(
            scores,
            speaker_pitch_median=speaker_pitch_medians.get(spk_key),
        )
    return results


# BUD-E-Whisper V1.2 / MiDashengLM 英文描述中的情绪词典（按长短语优先匹配，措辞保持自然克制）
_V12_EMOTION_PATTERNS: tuple[tuple[str, str, str], ...] = (
    ("anger", "不满", r"\b(?:anger|angry|furious|wrath|rage|hostility|hostile)\b"),
    ("contempt", "轻蔑嘲讽", r"\b(?:contempt|scorn(?:ful)?|disdain|sarcasm|sarcastic|mocking)\b"),
    ("disgust", "厌恶嫌弃", r"\b(?:disgust|disgusted|revulsion|loathing)\b"),
    ("elation", "兴奋热情", r"\b(?:elation|elated|excitement|excited|ecstasy|euphoria|exhilarat\w+)\b"),
    ("triumph", "振奋", r"\b(?:triumph(?:ant)?|victorious)\b"),
    ("pride", "自信笃定", r"\b(?:pride|proud|confident)\b"),
    ("hope", "充满期待", r"\b(?:enthusiasm|enthusiastic|optimism|optimistic|hope(?:ful)?)\b"),
    ("amusement", "轻松逗趣、带点笑意", r"\b(?:amusement|amused|playful|humorous|laughter|laughing|chuckl\w+)\b"),
    ("surprise", "惊讶意外", r"\b(?:astonishment|astonished|surprise|surprised|shock(?:ed)?|amazed|amazement)\b"),
    ("awe", "惊叹震撼", r"\b(?:awe|awestruck|wonder)\b"),
    ("disappointment", "失望惋惜", r"\b(?:disappointment|disappointed|regret(?:ful)?|letdown)\b"),
    ("sadness", "难过低落", r"\b(?:sadness|sad|somber|sorrow(?:ful)?|melanchol\w+|grief)\b"),
    ("helplessness", "无奈无助", r"\b(?:helplessness|helpless|resigned|defeated)\b"),
    ("fear", "恐惧紧张", r"\b(?:fear(?:ful)?|terror|panic|frightened|dread)\b"),
    ("distress", "焦急紧张", r"\b(?:distress(?:ed)?|anxiety|anxious|urgent|urgency|tense|tension)\b"),
    ("frustration", "沮丧不满", r"\b(?:frustrat\w+|irritat\w+|impatience|impatient|annoy\w+|bitterness|bitter)\b"),
    ("confusion", "疑惑不解", r"\b(?:confusion|confused|puzzled|bewildered|perplexed)\b"),
    ("doubt", "怀疑质疑", r"\b(?:doubt(?:ful)?|skeptic\w+|hesitant|hesitation|uncertain\w*)\b"),
    ("relief", "松了口气、释然", r"\b(?:relief|relieved)\b"),
    ("teasing", "调侃打趣", r"\b(?:teasing|banter)\b"),
    ("interest", "兴致", r"\b(?:interest(?:ed)?|curiosity|curious|intrigu\w+)\b"),
    ("contemplation", "思索沉稳", r"\b(?:contemplat\w+|thoughtful|reflective|pensive)\b"),
    ("concentration", "专注严肃", r"\b(?:concentrat\w+|focused|serious|determined|determination|stern|commanding)\b"),
    ("contentment", "平和满足", r"\b(?:contentment|content|satisfied|satisfaction|warmth|affection(?:ate)?)\b"),
    ("fatigue", "疲惫乏力", r"\b(?:fatigue|exhausted|exhaustion|tired(?:ness)?|weary)\b"),
    ("pain", "痛苦吃力", r"\b(?:pain(?:ful)?|agony|suffering)\b"),
)

# 紧邻否定（如 no anger / not excited）与同分句长距离否定（如 lacks the usual inflection that would suggest excitement）
_V12_NEGATION_RE = re.compile(r"\b(?:no|not|without|lack(?:s|ing|ed)?|devoid of|free of)\s+(?:\w+\s+){0,3}$", re.IGNORECASE)
_V12_CLAUSE_NEGATION_RE = re.compile(
    r"\b(?:lack(?:s|ing|ed)?|without|devoid of|free of|instead of|rather than|fails? to|"
    r"does(?:n't| not)|did(?:n't| not)|do(?:n't| not)|cannot|can't|never|hardly|barely|"
    r"no signs? of|no sense of|no hint of|no trace of|absent|minimal)\b",
    re.IGNORECASE,
)
_V12_CLAUSE_BOUNDARY_RE = re.compile(r"(?:[.?!;\n]|,\s*(?:but|yet|however|while|although)\b)", re.IGNORECASE)
_V12_STRONG_RE = re.compile(
    r"\b(?:strong|intense|high|deep|pronounced|overwhelming|powerful|heavy|marked|vivid|passionate)\b", re.IGNORECASE
)
_V12_MODERATE_RE = re.compile(r"\b(?:moderate|clear|notable|noticeable|distinct|evident|steady)\b", re.IGNORECASE)
_V12_MILD_RE = re.compile(
    r"\b(?:slight|subtle|mild|touch of|hint of|lingering|gentle|soft|somewhat|faint|subdued)\b", re.IGNORECASE
)
_V12_SHIFT_SPLIT_RE = re.compile(
    r"(?:as the (?:recording|audio|clip|speech) progresses|the second half|toward(?:s)? the end|later in the (?:recording|clip))",
    re.IGNORECASE,
)


def _extract_v12_emotions(segment: str) -> list[tuple[str, str, float]]:
    """从英文音频描述片段中抽取带强度权重的情绪列表，并过滤紧邻及同分句长距离否定。"""
    found: dict[str, tuple[str, float]] = {}
    for key, zh_label, pattern in _V12_EMOTION_PATTERNS:
        best = 0.0
        for match in re.finditer(pattern, segment, re.IGNORECASE):
            left = segment[max(0, match.start() - 48):match.start()]
            if _V12_NEGATION_RE.search(left):
                continue
            # 回溯到当前句子/转折分句起点，拦截如 "lacks ... that would suggest excitement" 的长距离否定
            clause_start = 0
            for sep in _V12_CLAUSE_BOUNDARY_RE.finditer(segment, 0, match.start()):
                clause_start = sep.end()
            preceding_clause = segment[clause_start:match.start()]
            if _V12_CLAUSE_NEGATION_RE.search(preceding_clause):
                continue
            window = segment[max(0, match.start() - 36):min(len(segment), match.end() + 18)]
            if _V12_STRONG_RE.search(window):
                weight = 3.0
            elif _V12_MODERATE_RE.search(window):
                weight = 2.0
            elif _V12_MILD_RE.search(window):
                weight = 1.2
            else:
                weight = 1.6
            if weight > best:
                best = weight
        if best > 0.0:
            found[key] = (zh_label, best)
    # 按强度降序，同权重保留词典优先顺序（具体情绪优于泛化情绪）
    ordered = sorted(found.items(), key=lambda item: item[1][1], reverse=True)
    return [(key, zh, score) for key, (zh, score) in ordered]


def _extract_v12_style_cues(segment: str) -> list[str]:
    """从 V1.2 描述片段中抽取语速、能量与表达风格提示（忽略音色与录音质量）。"""
    cues: list[str] = []
    low = segment.lower()
    if re.search(r"\b(?:fast[- ]paced|fast tempo|rapid|quick(?:er)? pace|brisk)\b", low):
        cues.append("语速较快")
    elif re.search(r"\b(?:slow[- ]paced|slow tempo|measured pace|deliberate pace|unhurried)\b", low):
        cues.append("语速偏慢")

    if re.search(r"\b(?:loud(?:er)?|forceful|commanding|booming|shouting|yelling|intense volume)\b", low):
        cues.append("音量饱满有力")
    elif re.search(r"\b(?:whisper\w*|hushed|quiet delivery|soft volume|low volume)\b", low):
        cues.append("压低声音轻柔")
    elif re.search(r"\b(?:high,\s*dynamic pitch|dynamic pitch range|highly expressive|energetic)\b", low):
        cues.append("语调起伏明显")
    elif re.search(r"\b(?:calm and controlled|subdued|composed|steady and calm)\b", low):
        cues.append("沉稳克制")
    return cues[:2]


def parse_bude_v12_caption(caption: str) -> dict[str, Any]:
    """解析 BUD-E-Whisper V1.2 英文音频描述，仅提取情绪、说话风格与句内起伏生成中文导演词。"""
    text = (caption or "").strip()
    if not text:
        return {
            "engine": "bude_whisper_v12",
            "label": "neutral",
            "instruction": DEFAULT_NEUTRAL_INSTRUCTION,
            "raw_caption": "",
            "reason": "neutral_fallback",
        }

    # 第一段通常描述录音质量与音色（Timbre），为避免干扰原声克隆仅解析第二段及之后
    paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n", text) if p.strip()]
    focus = "\n".join(paragraphs[1:]) if len(paragraphs) >= 2 else text
    if len(paragraphs) == 1:
        marker = re.search(r"\b(?:Initially|The speaker conveys|The emotional)\b", focus)
        if marker:
            focus = focus[marker.start():]

    parts = _V12_SHIFT_SPLIT_RE.split(focus, maxsplit=1)
    initial_part = parts[0]
    shift_part = parts[1] if len(parts) > 1 else ""

    init_emotions = _extract_v12_emotions(initial_part)
    shift_emotions = _extract_v12_emotions(shift_part) if shift_part else []
    style_cues = _extract_v12_style_cues(focus)

    if not init_emotions and not shift_emotions:
        if style_cues:
            instruction = f"请用{'、'.join(style_cues)}的中性语气说这句话。"
            return {
                "engine": "bude_whisper_v12",
                "label": "neutral",
                "instruction": instruction,
                "raw_caption": text,
                "style_cues": style_cues,
                "reason": "generated",
            }
        return {
            "engine": "bude_whisper_v12",
            "label": "neutral",
            "instruction": DEFAULT_NEUTRAL_INSTRUCTION,
            "raw_caption": text,
            "reason": "neutral_fallback",
        }

    primary_list = init_emotions or shift_emotions
    top_key, top_zh, top_w = primary_list[0]
    # 使用克制自然的中文强度副词，避免“强烈”导致 Breeze 在解说场景用力过猛
    tier = 2 if top_w >= 2.8 else (1 if top_w >= 1.9 else 0)
    degree = "明显" if tier == 2 else ("比较" if tier == 1 else "略带")
    tiered = _TIERED_EMOTION_PHRASES.get(top_key)
    phrase = tiered[tier] if tiered is not None else f"{degree}{top_zh}"

    # 若存在同段次高且语义不同的情绪，做轻量组合
    if len(primary_list) >= 2 and primary_list[1][2] >= 1.8 and primary_list[1][1] != top_zh:
        phrase += f"、带点{primary_list[1][1]}"

    # 融入说话风格与语速特征（最多取 1 个最核心提示，保持指令干练）
    if style_cues:
        phrase += f"且{style_cues[0]}"

    # 若后半句出现与前半句不同的显著情绪转折，补充句内起伏提示
    shift_note = ""
    if init_emotions and shift_emotions:
        shift_key, shift_zh, shift_w = shift_emotions[0]
        if shift_key != top_key and shift_w >= 1.6 and shift_zh != top_zh:
            shift_note = f"，后半句转为{shift_zh}"

    instruction = f"请用{phrase}{shift_note}的语气说这句话。"
    if len(instruction) > 42:
        instruction = f"请用{phrase}的语气说这句话。"

    return {
        "engine": "bude_whisper_v12",
        "label": top_key,
        "instruction": instruction,
        "raw_caption": text,
        "emotions": [k for k, _, _ in primary_list[:4]],
        "shift_emotions": [k for k, _, _ in shift_emotions[:2]],
        "style_cues": style_cues,
        "reason": "generated",
    }


def _classify_bude_whisper_v12(
    jobs: list[dict], models: dict[str, str], progress: Path
) -> dict[str, dict[str, Any]]:
    """使用 BUD-E-Whisper V1.2 生成音频描述并提取情绪、风格与起伏指令。"""
    import soundfile as sf
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    model_dir = Path(models["model"])
    results: dict[str, dict[str, Any]] = {}
    valid_jobs: list[dict] = []
    for job in jobs:
        if not job["text"]:
            continue
        if sf.info(job["emotion_audio"]).duration < 0.5:
            results[str(job["index"])] = {
                "engine": "bude_whisper_v12",
                "label": "neutral",
                "instruction": DEFAULT_NEUTRAL_INSTRUCTION,
                "raw_caption": "",
                "reason": "short_clip",
            }
            progress.touch()
        else:
            valid_jobs.append(job)

    if not valid_jobs:
        return results

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"正在加载 BUD-E-Whisper V1.2（{len(valid_jobs)} 句，设备={device}，精度={dtype}）", flush=True)
    processor = WhisperProcessor.from_pretrained(str(model_dir))
    model = WhisperForConditionalGeneration.from_pretrained(str(model_dir), dtype=dtype).to(device).eval()
    # V1.2 为自由音频描述模型，需清除 Whisper 默认语音转写语言前缀约束
    model.generation_config.forced_decoder_ids = None

    batch_size = 16 if device == "cuda" else 2
    with torch.inference_mode():
        for start in range(0, len(valid_jobs), batch_size):
            batch_jobs = valid_jobs[start:start + batch_size]
            waves = [_load_mono_16k(j["emotion_audio"], max_seconds=30.0) for j in batch_jobs]
            feats = processor.feature_extractor(
                waves, sampling_rate=16000, return_tensors="pt"
            ).input_features.to(device=device, dtype=dtype)
            generated = model.generate(feats, max_new_tokens=320, do_sample=False)
            captions = processor.tokenizer.batch_decode(generated, skip_special_tokens=True)
            for job, caption in zip(batch_jobs, captions, strict=True):
                results[str(job["index"])] = parse_bude_v12_caption(caption)
            progress.touch()

    del model, processor
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return results


_MIDASHENG_PROMPT = (
    "Describe the speaker's emotion, tone, speaking style, energy, and pacing in detail."
)

# MiDashengLM 英文描述专属的语调/风格短语映射（补充通用 V1.2 风格提示）
_MIDASHENG_STYLE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("尖锐犀利", r"\b(?:sharp and cutting|cutting tone|biting|acerbic|harsh tone)\b"),
    ("直接有力", r"\b(?:direct and forceful|forceful|assertive|emphatic|powerful delivery)\b"),
    ("沉稳威严", r"\b(?:formal and authoritative|authoritative|commanding|solemn|stern)\b"),
    ("轻快有活力", r"\b(?:upbeat and energetic|animated|lively|energetic|high energy|hyped[- ]up)\b"),
    ("急迫紧凑", r"\b(?:slightly rushed|rushed delivery|sense of urgency|urgent)\b"),
    ("语速较快", r"\b(?:fast[- ]paced|fast tempo|quick(?:er)? pace|slightly faster than normal|pacing is quick)\b"),
    ("语速偏慢", r"\b(?:slightly slow pace|slow[- ]paced|slow tempo|unhurried)\b"),
    ("压低声音轻柔", r"\b(?:whisper\w*|hushed|soft volume|quiet and gentle|soft tone)\b"),
    ("平静沉稳", r"\b(?:calm and composed|steady and measured|composed|steady pace)\b"),
)


def parse_midasheng_caption(caption: str) -> dict[str, Any]:
    """解析 MiDashengLM-7B 的英文声学与副语言描述，生成自然克制的中文 Breeze 导演词。"""
    text = (caption or "").strip()
    if not text:
        return {
            "engine": "midashenglm",
            "label": "neutral",
            "instruction": DEFAULT_NEUTRAL_INSTRUCTION,
            "raw_output": "",
            "reason": "neutral_fallback",
        }

    # 如果模型意外直接输出了中文导演词，回退到中文清洗逻辑
    if len(_CJK_RE.findall(text)) >= 6:
        instruction = sanitize_breeze_instruction(text)
        is_neutral = instruction == DEFAULT_NEUTRAL_INSTRUCTION
        return {
            "engine": "midashenglm",
            "label": "neutral" if is_neutral else "directed",
            "instruction": instruction,
            "raw_output": text,
            "reason": "neutral_fallback" if is_neutral else "generated",
        }

    emotions = _extract_v12_emotions(text)
    style_cues: list[str] = []
    for zh_cue, pattern in _MIDASHENG_STYLE_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE) and zh_cue not in style_cues:
            style_cues.append(zh_cue)

    # 区分是否明确标明中性情绪
    explicit_neutral = bool(re.search(r"\bneutral emotion\b", text, re.IGNORECASE))

    if not emotions or (explicit_neutral and emotions[0][2] < 2.0):
        # 无显著离散情绪时，保留沉稳/威严/语速等风格特征
        useful_cues = [c for c in style_cues if c != "平静沉稳"]
        if "沉稳威严" in style_cues:
            instruction = "请用沉稳威严、正式克制的语气说这句话。"
            label = "authoritative"
        elif "平静沉稳" in style_cues and useful_cues:
            instruction = f"请用平静沉稳、{useful_cues[0]}的语气说这句话。"
            label = "calm"
        elif "平静沉稳" in style_cues:
            instruction = "请用平静沉稳、吐字清晰的语气说这句话。"
            label = "calm"
        elif useful_cues:
            instruction = f"请用{'、'.join(useful_cues[:2])}的语气说这句话。"
            label = "directed"
        else:
            instruction = DEFAULT_NEUTRAL_INSTRUCTION
            label = "neutral"
        return {
            "engine": "midashenglm",
            "label": label,
            "instruction": instruction,
            "raw_output": text,
            "emotions": [k for k, _, _ in emotions[:3]],
            "style_cues": style_cues[:3],
            "reason": "neutral_fallback" if instruction == DEFAULT_NEUTRAL_INSTRUCTION else "generated",
        }

    top_key, top_zh, top_w = emotions[0]
    # 使用自然克制的中文强度档位，避免过度戏剧化
    tier = 2 if top_w >= 2.8 else (1 if top_w >= 1.9 else 0)
    degree = "明显" if tier == 2 else ("比较" if tier == 1 else "略带")
    tiered = _TIERED_EMOTION_PHRASES.get(top_key)
    phrase = tiered[tier] if tiered is not None else f"{degree}{top_zh}"

    if len(emotions) >= 2 and emotions[1][2] >= 1.6 and emotions[1][1] != top_zh:
        phrase += f"、带点{emotions[1][1]}"

    # 优先挑选最具表现力的风格短语（如尖锐犀利、直接有力、语速较快/偏慢）
    extra_cues = [c for c in style_cues if c != "平静沉稳" and c not in phrase]
    if extra_cues:
        phrase += f"且{'、'.join(extra_cues[:2])}"

    instruction = f"请用{phrase}的语气说这句话。"
    if len(instruction) > 42 and extra_cues:
        phrase_short = f"{degree}{top_zh}且{extra_cues[0]}"
        instruction = f"请用{phrase_short}的语气说这句话。"

    return {
        "engine": "midashenglm",
        "label": top_key,
        "instruction": instruction,
        "raw_output": text,
        "emotions": [k for k, _, _ in emotions[:4]],
        "style_cues": style_cues[:3],
        "reason": "generated",
    }


def _classify_midashenglm(
    jobs: list[dict], models: dict[str, str], progress: Path
) -> dict[str, dict[str, Any]]:
    """使用小米 MiDashengLM-7B (BF16) 批量理解原声副语言并映射为中文配音导演指令。"""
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

    # 省略 system 角色以沿用 MiDashengLM 默认提示词，使用原生英文描述避免中文退化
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
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            # MiDashengLM 使用 inputs_embeds 调用 decoder.generate，默认只返回新生成 token
            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
            for job, raw in zip(batch_jobs, decoded, strict=True):
                results[str(job["index"])] = parse_midasheng_caption(raw)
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
    # 显式传入 <|im_end|> 等终止符，避免 Qwen2.5-Omni 生成完首句指令后继续自问自答拖慢速度
    eos_ids = sorted({
        tid
        for tid in (
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<|im_end|>"),
            tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        )
        if isinstance(tid, int) and tid >= 0
    })
    eos_token_id = eos_ids if eos_ids else None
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
                max_new_tokens=48,
                do_sample=False,
                eos_token_id=eos_token_id,
                stop_strings=["\nHuman:", "。\n"],
                tokenizer=tokenizer,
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
    if normalized == "bude_whisper_v12":
        return _classify_bude_whisper_v12(jobs, models, progress)
    if normalized == "midashenglm":
        return _classify_midashenglm(jobs, models, progress)
    if normalized == "qwen25_omni":
        return _classify_qwen25_omni(jobs, models, progress)
    raise ValueError(f"不支持的 Breeze 情绪识别引擎：{engine}")
