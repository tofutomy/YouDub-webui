"""公共原声情绪识别与多 TTS 引擎情绪指令适配组件。

所有支持“固定原声音色 + 逐句自动情绪识别”的 TTS 引擎（Breeze TTS 2、VoxCPM2、
Drama-3、Fun-CosyVoice3）共用本模块：
1. 统一管理情绪识别引擎枚举、权重校验、子进程隔离运行（跑完自动释放显存）；
2. 在 session/metadata 下按“引擎 + 音频指纹 + 脚本指纹”缓存情绪识别结果，切换不同
   TTS 引擎对比时无需重复识别；
3. 为不同 TTS 引擎提供各自的指令适配格式（圆括号、方括号、System Prompt 等）。
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Literal

from ..config import DATA_DIR, REPO_ROOT
from .indextts import _file_stamp, _offline_env
from .youtube_assets import _save

DEFAULT_EMOTION_ENGINE = "bude_whisper"
EMOTION_ENGINES = ("emotion2vec", "bude_whisper", "bude_whisper_v12", "midashenglm", "qwen25_omni")
EmotionEngine = Literal["emotion2vec", "bude_whisper", "bude_whisper_v12", "midashenglm", "qwen25_omni"]

EMOTION_ENGINE_LABELS: dict[str, str] = {
    "emotion2vec": "Emotion2Vec+ Base",
    "bude_whisper": "BUD-E Whisper V1.0 + Empathic-Insight",
    "bude_whisper_v12": "BUD-E Whisper V1.2 (情绪/风格/起伏)",
    "midashenglm": "MiDashengLM-7B (BF16)",
    "qwen25_omni": "Qwen2.5-Omni-7B Thinker (BF16)",
}

_BASIC_INSTRUCTIONS: dict[str, str] = {
    "angry": "请用愤怒的语气说这句话。",
    "disgusted": "请用厌恶的语气说这句话。",
    "fearful": "请用恐惧的语气说这句话。",
    "sad": "请用难过的语气说这句话。",
    "happy": "请用高兴的语气说这句话。",
    "surprised": "请用惊讶的语气说这句话。",
    "neutral": "请用中性的语气说这句话。",
}
_DEFAULT_NEUTRAL_INSTRUCTION = _BASIC_INSTRUCTIONS["neutral"]
_WORKER_IDLE_SECONDS = 600


def normalize_emotion_engine(value: object, *, strict: bool = False) -> EmotionEngine:
    """将情绪识别引擎配置规整为合法枚举值。"""
    if value is None:
        return DEFAULT_EMOTION_ENGINE
    cleaned = str(value).strip().lower()
    if not cleaned:
        return DEFAULT_EMOTION_ENGINE
    if cleaned in EMOTION_ENGINES:
        return cleaned  # type: ignore[return-value]
    if strict:
        raise ValueError(
            f"不支持的情绪识别引擎：{value!r}，可选值：{', '.join(EMOTION_ENGINES)}"
        )
    return DEFAULT_EMOTION_ENGINE


def read_cached_emotion_engine(metadata: dict) -> EmotionEngine:
    """旧版配音缓存没有引擎字段，当时默认使用 Emotion2Vec。"""
    return normalize_emotion_engine(metadata.get("emotion_engine") or "emotion2vec")


def _collect_hf_weight_files(model_dir: Path, *, only_prefix: str | None = None) -> tuple[Path, ...]:
    """收集 HuggingFace 模型目录下的分片索引与权重文件，用于完整性检查与缓存签名。"""
    index_file = model_dir / "model.safetensors.index.json"
    if index_file.is_file():
        weight_map = json.loads(index_file.read_text(encoding="utf-8")).get("weight_map") or {}
        shards = sorted({
            shard for key, shard in weight_map.items()
            if only_prefix is None or key.startswith(only_prefix)
        })
        if not shards:
            shards = sorted(set(weight_map.values()))
        return (index_file, *(model_dir / shard for shard in shards))
    for single in ("model.safetensors", "pytorch_model.bin"):
        candidate = model_dir / single
        if candidate.is_file():
            return (candidate,)
    return (model_dir / "model.safetensors",)


def default_emotion_runtime_dir() -> Path:
    """返回本地情绪识别模型默认根目录（兼容原 BREEZE_TTS_RUNTIME_DIR 配置）。"""
    configured = os.getenv("EMOTION_RUNTIME_DIR") or os.getenv("BREEZE_TTS_RUNTIME_DIR")
    return Path(configured or (DATA_DIR / "breeze-tts2")).expanduser().resolve()


def resolve_emotion_runtime(
    engine: EmotionEngine,
    *,
    runtime: Path | None = None,
) -> tuple[dict[str, str], tuple[Path, ...]]:
    """解析指定情绪识别引擎的本地权重路径及待校验文件清单。"""
    base = (runtime or default_emotion_runtime_dir()).expanduser().resolve()
    if engine == "emotion2vec":
        model_dir = Path(os.getenv("BREEZE_EMOTION2VEC_DIR") or base / "emotion2vec-plus-base").expanduser().resolve()
        files = tuple(model_dir / name for name in ("model.pt", "config.yaml", "configuration.json", "tokens.txt"))
        return {"model": str(model_dir)}, files

    if engine == "bude_whisper":
        encoder_dir = Path(os.getenv("BREEZE_BUDE_WHISPER_DIR") or base / "bude-whisper").expanduser().resolve()
        heads_dir = Path(
            os.getenv("BREEZE_EMPATHIC_INSIGHT_DIR") or base / "empathic-insight-voice-large"
        ).expanduser().resolve()
        head_files = tuple(sorted(heads_dir.glob("*.pth"))) if heads_dir.is_dir() else ()
        if not head_files:
            # 用占位路径触发统一的缺失文件报错提示
            head_files = (heads_dir / "model_Amusement_best.pth",)
        files = (
            encoder_dir / "config.json",
            encoder_dir / "preprocessor_config.json",
            *_collect_hf_weight_files(encoder_dir),
            *head_files,
        )
        return {"encoder": str(encoder_dir), "heads": str(heads_dir)}, files

    if engine == "bude_whisper_v12":
        model_dir = Path(
            os.getenv("BREEZE_BUDE_WHISPER_V12_DIR") or base / "bude-whisper-v1.2"
        ).expanduser().resolve()
        files = (
            model_dir / "config.json",
            model_dir / "preprocessor_config.json",
            *_collect_hf_weight_files(model_dir),
        )
        return {"model": str(model_dir)}, files

    if engine == "midashenglm":
        model_dir = Path(
            os.getenv("BREEZE_MIDASHENGLM_DIR") or base / "midashenglm-7b-0804-bf16"
        ).expanduser().resolve()
        files = (
            model_dir / "config.json",
            model_dir / "modeling_midashenglm.py",
            model_dir / "processing_midashenglm.py",
            *_collect_hf_weight_files(model_dir),
        )
        return {"model": str(model_dir)}, files

    if engine == "qwen25_omni":
        model_dir = Path(
            os.getenv("BREEZE_QWEN25_OMNI_DIR") or base / "qwen2.5-omni-7b"
        ).expanduser().resolve()
        files = (
            model_dir / "config.json",
            model_dir / "preprocessor_config.json",
            *_collect_hf_weight_files(model_dir, only_prefix="thinker."),
        )
        return {"model": str(model_dir)}, files

    raise ValueError(f"不支持的情绪识别引擎：{engine}")


def _run_emotion_subprocess(
    python: str,
    runner: Path,
    manifest: Path,
    runtime: Path,
    log: Path,
    *,
    engine: str,
    progress_callback: Callable[[int, str], None] | None,
    check_cancelled: Callable[[], None] | None,
) -> None:
    """以独立子进程执行情绪识别并监控心跳与取消信号，避免显存残留。"""
    progress = manifest.with_suffix(".progress")
    progress.touch()
    last_stamp = progress.stat().st_mtime_ns
    if check_cancelled:
        check_cancelled()
    if progress_callback:
        engine_label = EMOTION_ENGINE_LABELS.get(engine, engine)
        progress_callback(0, f"正在识别原句情绪（{engine_label}）")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(
            [python, "-B", "-u", str(runner), str(manifest)],
            cwd=runtime if runtime.is_dir() else REPO_ROOT,
            env={**_offline_env(runtime), "USERNAME": os.environ.get("USERNAME") or "youdub"},
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            last_progress = time.monotonic()
            while process.poll() is None:
                if check_cancelled:
                    check_cancelled()
                stamp = progress.stat().st_mtime_ns
                if stamp != last_stamp:
                    last_stamp = stamp
                    last_progress = time.monotonic()
                elif time.monotonic() - last_progress >= _WORKER_IDLE_SECONDS:
                    raise TimeoutError(f"原声情绪识别超时，连续 {_WORKER_IDLE_SECONDS} 秒无进展。日志：{log}")
                try:
                    process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
    if process.returncode:
        lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        detail = lines[-1][:500] if lines else "无错误详情"
        raise RuntimeError(f"原声情绪识别失败（{process.returncode}）：{detail}。日志：{log}")


def detect_utterance_emotions(
    session: Path,
    jobs: list[dict[str, Any]],
    *,
    engine: str = DEFAULT_EMOTION_ENGINE,
    runtime: Path | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """对任务中所有有文本的句子执行原声情绪识别，并在 session 内按指纹缓存复用。

    每个 job 至少需要包含 ``index``、``text``，非空文本句还需包含 ``emotion_audio``，
    可选包含 ``src``（供音频大模型参考）和 ``speaker_key``（供同说话人相对音高基线计算）。
    """
    normalized = normalize_emotion_engine(engine, strict=True)
    runtime_dir = (runtime or default_emotion_runtime_dir()).expanduser().resolve()
    emotion_models, emotion_files = resolve_emotion_runtime(normalized, runtime=runtime_dir)
    if missing := next((file for file in emotion_files if not file.is_file()), None):
        raise FileNotFoundError(f"情绪识别模型文件缺失（{normalized}）：{missing}")

    runner = REPO_ROOT / "scripts" / "emotion_worker.py"
    engines_script = REPO_ROOT / "scripts" / "breeze_emotion_engines.py"
    audio_paths = sorted({
        Path(job["emotion_audio"])
        for job in jobs
        if job.get("text") and job.get("emotion_audio")
    })
    sig_jobs = [
        {
            "index": job["index"],
            "text": job.get("text", ""),
            "src": job.get("src", ""),
            "speaker_key": job.get("speaker_key") or job.get("speaker") or "",
            "emotion_audio": str(job.get("emotion_audio") or ""),
        }
        for job in jobs
    ]
    stamps = [_file_stamp(file) for file in (*emotion_files, runner, engines_script, *audio_paths)]
    digest = hashlib.sha256(
        json.dumps((normalized, sig_jobs, stamps), ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:20]

    metadata_dir = session / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    cache_file = metadata_dir / f"emotions.{normalized}.{digest}.json"
    if not cache_file.is_file():
        manifest = metadata_dir / f"emotion_req.{normalized}.{digest}.json"
        log_file = metadata_dir / f"emotion.{normalized}.log"
        request = {
            "emotion_engine": normalized,
            "emotion_models": emotion_models,
            "jobs": jobs,
            "output": str(cache_file),
        }
        python = os.getenv("EMOTION_WORKER_PYTHON") or os.getenv("BREEZE_TTS_PYTHON") or sys.executable
        _save(manifest, json.dumps(request, ensure_ascii=False).encode("utf-8"))
        try:
            _run_emotion_subprocess(
                python,
                runner,
                manifest,
                runtime_dir,
                log_file,
                engine=normalized,
                progress_callback=progress_callback,
                check_cancelled=check_cancelled,
            )
        finally:
            manifest.with_suffix(".progress").unlink(missing_ok=True)
            manifest.unlink(missing_ok=True)

    emotions = json.loads(cache_file.read_text(encoding="utf-8"))
    # 同步一份固定命名的最新结果方便前端/人工排障与 clear-stage 清理
    _save(
        metadata_dir / "tts_emotions.json",
        json.dumps({"engine": normalized, "cache": cache_file.name, "items": emotions}, ensure_ascii=False, indent=2).encode("utf-8"),
    )
    return emotions


# ---------------------------------------------------------------------------
# 各 TTS 引擎专属情绪指令适配函数
# ---------------------------------------------------------------------------

def resolve_canonical_instruction(record: dict[str, Any] | None) -> str:
    """将单句情绪识别结果统一解析为完整中文指令句（如“请用明显愤怒不满的语气说这句话。”）。"""
    if not record:
        return _DEFAULT_NEUTRAL_INSTRUCTION
    direct = str(record.get("instruction") or "").strip()
    if direct:
        if not direct.endswith(("。", "！", "？")):
            direct += "。"
        return direct
    label = str(record.get("label") or "neutral").strip().lower()
    return _BASIC_INSTRUCTIONS.get(label, _DEFAULT_NEUTRAL_INSTRUCTION)


def strip_instruction_shell(instruction: str) -> str:
    """剥离“请用…的语气说这句话。”外层模板，提取纯自然语言情绪/风格描写短语。"""
    text = (instruction or "").strip()
    if text.startswith("请用"):
        text = text[2:]
    for tail in ("的语气说这句话。", "的语气说这句话", "说这句话。", "说这句话"):
        if text.endswith(tail):
            text = text[: -len(tail)]
            break
    # 清理可能残留的括号或首尾标点，避免破坏下游 TTS 语法
    text = text.strip(" \t，,。；;！!()（）[]【】")
    return text


def is_neutral_emotion(record: dict[str, Any] | None) -> bool:
    """判断单句是否属于纯中性回退（此类句子对部分 TTS 不加前缀标签更稳）。"""
    if not record:
        return True
    instruction = resolve_canonical_instruction(record)
    if instruction == _DEFAULT_NEUTRAL_INSTRUCTION:
        return True
    label = str(record.get("label") or "").strip().lower()
    reason = str(record.get("reason") or "").strip().lower()
    return (
        label == "neutral"
        and reason in ("neutral_fallback", "short_clip")
        and strip_instruction_shell(instruction) in ("", "中性", "平静自然")
    )


def format_emotion_for_voxcpm(record: dict[str, Any] | None) -> str:
    """适配 VoxCPM2：返回圆括号风格前缀 ``(描写)``；纯中性句返回空串以防污染读音。"""
    if is_neutral_emotion(record):
        return ""
    desc = strip_instruction_shell(resolve_canonical_instruction(record))
    if not desc or desc == "中性":
        return ""
    # VoxCPM2 控制指令建议简洁自然，剔除嵌套圆括号避免语法冲突
    safe = desc.replace("(", "").replace(")", "").replace("（", "").replace("）", "")
    return f"({safe})"


def format_emotion_for_drama3(record: dict[str, Any] | None) -> str:
    """适配 Fish Drama-3：返回方括号内联导演指令 ``[描写]``；纯中性句返回空串。"""
    if is_neutral_emotion(record):
        return ""
    desc = strip_instruction_shell(resolve_canonical_instruction(record))
    if not desc or desc == "中性":
        return ""
    safe = desc.replace("[", "").replace("]", "").replace("【", "").replace("】", "")
    return f"[{safe}]"


def format_emotion_for_cosyvoice3(record: dict[str, Any] | None) -> str:
    """适配 Fun-CosyVoice3 `inference_instruct2`：返回完整 system prompt 指令串。"""
    if is_neutral_emotion(record):
        instruction = "请用自然平稳的语气说这句话。"
    else:
        instruction = resolve_canonical_instruction(record)
    safe = instruction.replace("<|endofprompt|>", "").strip()
    return f"You are a helpful assistant. {safe}<|endofprompt|>"
