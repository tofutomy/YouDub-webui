"""任务配置 Schema 定义模块（前后端与外部工作台的单一事实来源）。"""

from __future__ import annotations

from typing import Any

from . import database
from .adapters._emotion_recognition import DEFAULT_EMOTION_ENGINE
from .adapters.video_encoding import DEFAULT_VIDEO_ENCODER
from .glossary import list_glossary_options
from .languages import (
    DEFAULT_ASR_LANGUAGE,
    DEFAULT_DIRECTION,
    DEFAULT_TARGET_LANGUAGE,
    SUPPORTED_DIRECTIONS,
    normalize_config_fields,
)
from .task_config import TaskConfig

# Schema 协议版本号，结构发生不兼容变更时递增
TASK_CONFIG_SCHEMA_VERSION = 1

# 任务配置各字段的默认值（与前端新建任务默认表单保持一致）
DEFAULT_TASK_CONFIG: dict[str, Any] = {
    "asr_model": "",
    "asr_language": DEFAULT_ASR_LANGUAGE,
    "target_language": DEFAULT_TARGET_LANGUAGE,
    "add_subtitles": True,
    "video_encoder": DEFAULT_VIDEO_ENCODER,
    "enhance_dubbing_audio": "standard",
    "translate_mode": "sentence",
    "validate_translation": False,
    "stop_after_translate": False,
    "filter_fillers": False,
    "merge_short_sentences": True,
    "speaker_diarization": "off",
    "tts_mode": "controllable_clone",
    "breeze_emotion_engine": DEFAULT_EMOTION_ENGINE,
    "drama3_long_reference": False,
    "tts_short_ref_window": True,
    "tts_text_normalize": False,
    "translate_provider_id": "",
    "translation_glossary": "auto",
    "translation_terms": "",
    "demucs_model": "",
    "demucs_shifts": 1,
}

# 翻译方向的展示文案映射
_DIRECTION_LABELS: dict[str, dict[str, str]] = {
    "en-zh": {"zh": "英文 -> 中文", "en": "English -> Chinese"},
    "zh-en": {"zh": "中文 -> 英文", "en": "Chinese -> English"},
    "ja-zh": {"zh": "日文 -> 中文", "en": "Japanese -> Chinese"},
}

# 支持的语音识别模型列表（新增 ASR 模型时仅需在此处补充）
ASR_MODEL_OPTIONS: list[dict[str, Any]] = [
    {"value": "", "label": {"zh": "Whisper large-v3-turbo", "en": "Whisper large-v3-turbo"}},
    {"value": "whisper:large-v3", "label": {"zh": "Whisper large-v3", "en": "Whisper large-v3"}},
    {"value": "funasr:iic/SenseVoiceSmall", "label": {"zh": "SenseVoiceSmall", "en": "SenseVoiceSmall"}},
    {"value": "funasr:FunAudioLLM/Fun-ASR-Nano-2512", "label": {"zh": "Fun-ASR-Nano", "en": "Fun-ASR-Nano"}},
    {"value": "qwen3asr:Qwen/Qwen3-ASR-1.7B", "label": {"zh": "Qwen3-ASR", "en": "Qwen3-ASR"}},
    {"value": "arkasr:AutoArk-AI/ARK-ASR-3B", "label": {"zh": "ARK-ASR-3B（不适合多人）", "en": "ARK-ASR-3B (not suited to multiple speakers)"}},
    {"value": "mossaudio:MOSS-Audio-4B-Instruct", "label": {"zh": "MOSS-Audio-4B", "en": "MOSS-Audio-4B"}},
    {"value": "parakeet:tdt-0.6b-v3-int8", "label": {"zh": "Parakeet TDT 0.6B v3 INT8", "en": "Parakeet TDT 0.6B v3 INT8"}},
    {"value": "granite:5.0-470m-turboctc", "label": {"zh": "Granite Speech 5.0 470M TurboCTC", "en": "Granite Speech 5.0 470M TurboCTC"}},
    {"value": "granite:5.0-2b", "label": {"zh": "Granite Speech 5.0 2B", "en": "Granite Speech 5.0 2B"}},
    {"value": "cohere:transcribe-2.0", "label": {"zh": "Cohere Transcribe 2.0 (2B)", "en": "Cohere Transcribe 2.0 (2B)"}},
    {"value": "cohere:transcribe-2.0-nano", "label": {"zh": "Cohere Transcribe 2.0 Nano (450M)", "en": "Cohere Transcribe 2.0 Nano (450M)"}},
]


def _direction_options() -> list[dict[str, Any]]:
    """根据后端支持的语言方向列表动态生成组合下拉选项。"""
    options: list[dict[str, Any]] = []
    for direction in SUPPORTED_DIRECTIONS:
        asr_lang, target_lang = direction.split("-", 1)
        label = _DIRECTION_LABELS.get(direction, {"zh": direction, "en": direction})
        options.append(
            {
                "value": direction,
                "label": label,
                "patch": {"asr_language": asr_lang, "target_language": target_lang},
            }
        )
    return options


def _translate_provider_options() -> list[dict[str, Any]]:
    """从 SQLite 实时读取翻译提供商列表并拼装为下拉选项。"""
    options: list[dict[str, Any]] = [
        {
            "value": "",
            "label": {"zh": "默认提供商", "en": "Default provider"},
        }
    ]
    for provider in database.list_translate_providers():
        suffix = " ★" if provider.get("is_default") else ""
        model = provider.get("model") or ""
        display = f"{provider['name']} ({model}){suffix}" if model else f"{provider['name']}{suffix}"
        options.append(
            {
                "value": provider["id"],
                "label": {"zh": display, "en": display},
                "is_default": bool(provider.get("is_default")),
            }
        )
    return options


def build_task_config_schema() -> dict[str, Any]:
    """构建完整的任务配置 Schema（包含各阶段字段、控件类型、实时选项及默认值）。

    scope 字段含义：
    - global: 通用配置，YouDub 首页、任务弹窗及外部工作台全局预设均显示。
    - per_task: 逐任务配置（如翻译方向/原片语言、游戏术语表），外部工作台全局页默认隐藏。
    - manual_only: 仅人工单任务适用（如翻译后中止），不兼容自动化出片流程。
    """
    stages: list[dict[str, Any]] = [
        {
            "stage": "separate",
            "label": {"zh": "分离模式", "en": "Separation mode"},
            "fields": [
                {
                    "id": "separate_mode",
                    "type": "composite_select",
                    "keys": ["demucs_model", "demucs_shifts"],
                    "scope": "global",
                    "label": {"zh": "分离模式", "en": "Separation mode"},
                    "default": "balanced",
                    "options": [
                        {
                            "value": "balanced",
                            "label": {"zh": "均衡（默认）", "en": "Balanced (default)"},
                            "description": {
                                "zh": "速度快 3 倍，音质损失极小（shifts=1）。",
                                "en": "Fast 3x speed with minimal quality loss (shifts=1).",
                            },
                            "patch": {"demucs_model": "", "demucs_shifts": 1},
                        },
                        {
                            "value": "high_quality",
                            "label": {"zh": "高精度", "en": "High quality"},
                            "description": {
                                "zh": "最佳音质，处理较慢（shifts=3）。",
                                "en": "Best audio quality, slower processing (shifts=3).",
                            },
                            "patch": {"demucs_model": "", "demucs_shifts": 3},
                        },
                    ],
                }
            ],
        },
        {
            "stage": "translate",
            "label": {"zh": "翻译", "en": "Translate"},
            "fields": [
                {
                    "id": "translation_glossary",
                    "key": "translation_glossary",
                    "keys": ["translation_glossary"],
                    "type": "select",
                    "scope": "per_task",
                    "label": {"zh": "翻译术语表", "en": "Translation glossary"},
                    "default": "auto",
                    "options": list_glossary_options(),
                },
                {
                    "id": "translation_terms",
                    "key": "translation_terms",
                    "keys": ["translation_terms"],
                    "type": "textarea",
                    "scope": "global",
                    "label": {"zh": "自定义术语", "en": "Custom terms"},
                    "hint": {
                        "zh": "每行一组，可用制表符或 => 分隔。自定义译名优先。",
                        "en": "Enter one pair per line, separated by a tab or =>. Custom names override built-in names.",
                    },
                    "default": "",
                    "rows": 3,
                    "max_length": 12000,
                },
                {
                    "id": "translate_provider_id",
                    "key": "translate_provider_id",
                    "keys": ["translate_provider_id"],
                    "type": "select",
                    "scope": "global",
                    "label": {"zh": "翻译提供商", "en": "Translate provider"},
                    "default": "",
                    "options": _translate_provider_options(),
                },
                {
                    "id": "direction",
                    "type": "composite_select",
                    "keys": ["asr_language", "target_language"],
                    "scope": "per_task",
                    "label": {"zh": "翻译方向", "en": "Translation direction"},
                    "default": DEFAULT_DIRECTION,
                    "options": _direction_options(),
                },
                {
                    "id": "translate_mode",
                    "key": "translate_mode",
                    "keys": ["translate_mode"],
                    "type": "select",
                    "scope": "global",
                    "label": {"zh": "翻译模式", "en": "Translation mode"},
                    "default": "sentence",
                    "options": [
                        {
                            "value": "sentence",
                            "label": {"zh": "逐句（独立翻译，快）", "en": "Sentence (per-sentence, fast)"},
                        },
                        {
                            "value": "batch",
                            "label": {"zh": "分批（上下文感知，慢）", "en": "Batch (context-aware, slower)"},
                        },
                    ],
                },
                {
                    "id": "validate_translation",
                    "key": "validate_translation",
                    "keys": ["validate_translation"],
                    "type": "boolean",
                    "scope": "global",
                    "label": {
                        "zh": "翻译校验（自动修正问题）",
                        "en": "Validate translation (auto-correct issues)",
                    },
                    "default": False,
                },
                {
                    "id": "stop_after_translate",
                    "key": "stop_after_translate",
                    "keys": ["stop_after_translate"],
                    "type": "boolean",
                    "scope": "manual_only",
                    "label": {
                        "zh": "翻译后中止（仅字幕，不配音）",
                        "en": "Stop after translation (subtitles only, no dubbing)",
                    },
                    "default": False,
                },
            ],
        },
        {
            "stage": "asr",
            "label": {"zh": "语音识别", "en": "ASR"},
            "fields": [
                {
                    "id": "asr_model",
                    "key": "asr_model",
                    "keys": ["asr_model"],
                    "type": "select",
                    "scope": "global",
                    "label": {"zh": "语音识别模型", "en": "ASR model"},
                    "default": "",
                    "options": ASR_MODEL_OPTIONS,
                }
            ],
        },
        {
            "stage": "asr_fix",
            "label": {"zh": "切分句子", "en": "Split sentences"},
            "fields": [
                {
                    "id": "filter_fillers",
                    "key": "filter_fillers",
                    "keys": ["filter_fillers"],
                    "type": "boolean",
                    "scope": "global",
                    "label": {
                        "zh": "过滤语气词 & 重复短句（嗯、啊、um、uh…，重复的短字符也会合并）",
                        "en": "Filter filler words & repeated short utterances (um, uh, 嗯, 啊…, short repeated chars are merged)",
                    },
                    "default": False,
                },
                {
                    "id": "speaker_diarization",
                    "key": "speaker_diarization",
                    "keys": ["speaker_diarization"],
                    "type": "select",
                    "scope": "global",
                    "label": {"zh": "原声区分说话人", "en": "Identify speakers from source audio"},
                    "default": "off",
                    "options": [
                        {
                            "value": "off",
                            "label": {"zh": "关闭", "en": "Off"},
                            "description": {
                                "zh": "不做原声分人，默认按单人处理分句与参考音频。",
                                "en": "Disable speaker diarization and process sentences as a single speaker.",
                            },
                        },
                        {
                            "value": "campplus",
                            "label": {"zh": "CAM++（本地声纹聚类）", "en": "CAM++ (local voiceprint clustering)"},
                            "description": {
                                "zh": "在分句前用本地 CAM++ 提取声纹并聚类，不限人数，合句与参考音频限于同一人。",
                                "en": "Uses local CAM++ embeddings and clustering with unlimited speakers.",
                            },
                        },
                        {
                            "value": "nemotron3",
                            "label": {"zh": "Nemotron-3（端到端，最多 8 人）", "en": "Nemotron-3 (end-to-end, up to 8 speakers)"},
                            "description": {
                                "zh": "使用 NVIDIA Nemotron-3-Diarization 10ms 帧级端到端分人，无聚类漂移，换人边界与多人插话更准。",
                                "en": "Uses NVIDIA Nemotron-3-Diarization 10ms end-to-end diarization for accurate turn boundaries and overlap handling.",
                            },
                        },
                    ],
                },
                {
                    "id": "merge_short_sentences",
                    "key": "merge_short_sentences",
                    "keys": ["merge_short_sentences"],
                    "type": "boolean",
                    "scope": "global",
                    "label": {
                        "zh": "合并相邻短句（多人对话建议关闭）",
                        "en": "Merge adjacent short segments (consider disabling for dialogue)",
                    },
                    "default": True,
                },
            ],
        },
        {
            "stage": "tts",
            "label": {"zh": "语音合成", "en": "TTS"},
            "fields": [
                {
                    "id": "tts_mode",
                    "key": "tts_mode",
                    "keys": ["tts_mode"],
                    "type": "select",
                    "scope": "global",
                    "label": {"zh": "TTS 克隆模式", "en": "TTS clone mode"},
                    "default": "controllable_clone",
                    "options": [
                        {
                            "value": "controllable_clone",
                            "label": {"zh": "VoxCPM2 可控声音克隆（默认）", "en": "VoxCPM2 controllable clone (default)"},
                            "description": {
                                "zh": "原生 48kHz，从参考音频提取音色克隆，支持风格控制指令。",
                                "en": "Native 48kHz. Clones timbre from reference audio and supports style control instructions.",
                            },
                        },
                        {
                            "value": "hifi_clone",
                            "label": {"zh": "VoxCPM2 高保真克隆", "en": "VoxCPM2 Hi-Fi clone"},
                            "description": {
                                "zh": "使用参考音频+精确文本实现最高保真度克隆，控制指令会被忽略。",
                                "en": "Uses reference audio + transcript for maximum fidelity. Style control is ignored.",
                            },
                        },
                        {
                            "value": "voxcpm_emotion",
                            "label": {"zh": "VoxCPM2 原视频音色 + 自动情绪", "en": "VoxCPM2 original voice + automatic emotion"},
                            "description": {
                                "zh": "原生 48kHz，按说话人固定原声音色，通过公共情绪识别组件为每句注入括号情绪指令。未指定分人引擎时自动使用 CAM++。",
                                "en": "Native 48kHz. Uses a fixed source voice per speaker with automatic per-line parenthetical emotion tags from the shared emotion recognizer.",
                            },
                        },
                        {
                            "value": "drama3_emotion",
                            "label": {"zh": "Fish Drama-3 原视频音色 + 自动情绪", "en": "Fish Drama-3 original voice + automatic emotion"},
                            "description": {
                                "zh": "原生 44.1kHz（audio.cpp CUDA + GGUF），按说话人固定原声音色和原文，通过公共情绪识别组件注入方括号自然语言表演指令。未指定分人引擎时自动使用 CAM++。",
                                "en": "Native 44.1kHz (audio.cpp CUDA + GGUF). Uses a fixed source voice per speaker with natural-language bracket stage directions from the shared emotion recognizer.",
                            },
                        },
                        {
                            "value": "cosyvoice3_emotion",
                            "label": {"zh": "Fun-CosyVoice3 原视频音色 + 自动情绪", "en": "Fun-CosyVoice3 original voice + automatic emotion"},
                            "description": {
                                "zh": "原生 24kHz（独立虚拟环境），按说话人固定原声音色，通过公共情绪识别组件驱动 instruct2 自然语言语气控制。未指定分人引擎时自动使用 CAM++。",
                                "en": "Native 24kHz (isolated venv). Uses a fixed source voice per speaker with instruct2 natural-language emotion control from the shared emotion recognizer.",
                            },
                        },
                        {
                            "value": "qwen3_xvec",
                            "label": {"zh": "Qwen3-TTS 声纹克隆（抗炸麦）", "en": "Qwen3-TTS x-vector clone (clean)"},
                            "description": {
                                "zh": "Qwen3-TTS-1.7B-Base 仅提取声纹向量克隆，不依赖原文，不易复刻炸麦与底噪，中英混读更稳。",
                                "en": "Qwen3-TTS-1.7B-Base using speaker embedding only; avoids copying mic clipping/noise with stable pronunciation.",
                            },
                        },
                        {
                            "value": "qwen3_icl",
                            "label": {"zh": "Qwen3-TTS 高保真克隆（ICL）", "en": "Qwen3-TTS ICL clone (expressive)"},
                            "description": {
                                "zh": "Qwen3-TTS-1.7B-Base 结合参考音频与原文克隆，情绪和韵律更饱满（短句自动回退声纹模式）。",
                                "en": "Qwen3-TTS-1.7B-Base using reference audio + transcript for richer prosody and emotion.",
                            },
                        },
                        {
                            "value": "indextts25",
                            "label": {"zh": "IndexTTS 2.5 固定音色 + 原句情绪", "en": "IndexTTS 2.5 fixed voice + source emotion"},
                            "description": {
                                "zh": "开启原声分人后按说话人匹配固定音色，每句参考对应原声的情绪。",
                                "en": "Uses a fixed voice per identified speaker and the matching source clip for each line's emotion.",
                            },
                        },
                        {
                            "value": "indextts25_source",
                            "label": {"zh": "IndexTTS 2.5 原视频音色 + 原句情绪", "en": "IndexTTS 2.5 original voice + source emotion"},
                            "description": {
                                "zh": "从视频中为每位已识别的说话人选一段固定原声，每句参考当句原声情绪。未指定分人引擎时自动使用 CAM++。",
                                "en": "Uses a fixed reference from the video for each identified speaker and each line's audio for emotion. Defaults to CAM++ when no diarization engine is selected.",
                            },
                        },
                        {
                            "value": "breeze_voice_direction",
                            "label": {"zh": "Breeze TTS 2 原视频音色 + 自动情绪", "en": "Breeze TTS 2 original voice + automatic emotion"},
                            "description": {
                                "zh": "按说话人使用固定原声和转写，自动判断逐句语气。未指定分人引擎时自动使用 CAM++。用于中文配音，本地权重和产出按上游许可限研究及非商用。",
                                "en": "Uses a fixed source voice and transcript per speaker with automatic line emotion for Chinese dubbing. Local weights and outputs are licensed for research and noncommercial use.",
                            },
                        },
                        {
                            "value": "breeze_sentence_reference",
                            "label": {"zh": "Breeze TTS 2 逐句原声 + 标准普通话", "en": "Breeze TTS 2 per-line source + standard Mandarin"},
                            "description": {
                                "zh": "每句用自己的原声和原文作参考，仅添加标准普通话提示词。用于中文配音，本地权重及产出限研究和非商用。",
                                "en": "Uses each line’s own source audio and transcript with a standard Mandarin prompt. Local weights and outputs are limited to research and noncommercial use.",
                            },
                        },
                    ],
                },
                {
                    "id": "breeze_emotion_engine",
                    "key": "breeze_emotion_engine",
                    "keys": ["breeze_emotion_engine"],
                    "type": "select",
                    "scope": "global",
                    "label": {"zh": "原声情绪识别引擎", "en": "Source emotion recognition engine"},
                    "hint": {
                        "zh": "公共情绪识别组件，适用于所有「原视频音色 + 自动情绪」模式（VoxCPM2 / Drama-3 / Fun-CosyVoice3 / Breeze TTS 2），同一任务切换 TTS 引擎可复用缓存。",
                        "en": "Shared emotion recognizer for all original-voice + automatic-emotion modes (VoxCPM2 / Drama-3 / Fun-CosyVoice3 / Breeze TTS 2), with cross-TTS caching per task.",
                    },
                    "default": DEFAULT_EMOTION_ENGINE,
                    "options": [
                        {
                            "value": "emotion2vec",
                            "label": {
                                "zh": "Emotion2Vec+ Base（默认，7 类基础情绪）",
                                "en": "Emotion2Vec+ Base (default, 7 basic emotions)",
                            },
                            "description": {
                                "zh": "轻量 CPU 分类，映射 7 种固定基础语气标签。",
                                "en": "Lightweight CPU classifier mapped to 7 fixed emotion labels.",
                            },
                        },
                        {
                            "value": "bude_whisper",
                            "label": {
                                "zh": "BUD-E Whisper V1.0 + Empathic-Insight（40 维细情绪 + 强度）",
                                "en": "BUD-E Whisper V1.0 + Empathic-Insight (40 fine emotions + intensity)",
                            },
                            "description": {
                                "zh": "Whisper-Small 情感编码器配合 40 维强度专家头，英文原声细腻（约 1GB 显存）。",
                                "en": "Whisper-Small affect encoder with 40-dimension intensity heads; fine-grained for English speech (~1GB VRAM).",
                            },
                        },
                        {
                            "value": "bude_whisper_v12",
                            "label": {
                                "zh": "BUD-E Whisper V1.2（情绪 + 风格 + 起伏，极快）",
                                "en": "BUD-E Whisper V1.2 (emotion + style + temporal, fast)",
                            },
                            "description": {
                                "zh": "单模型 0.9GB 直接解析原声情绪、语速风格与句内起伏（忽略音色避免干扰克隆），速度极快。",
                                "en": "Single ~0.9GB model extracting emotion, delivery style, and temporal shifts without fighting cloned timbre.",
                            },
                        },
                        {
                            "value": "midashenglm",
                            "label": {
                                "zh": "MiDashengLM-7B（BF16，声学与副语言理解）",
                                "en": "MiDashengLM-7B (BF16, acoustic & paralinguistic understanding)",
                            },
                            "description": {
                                "zh": "小米 7B 通用音频大模型，变长 5Hz 声学编码，听声扎实、速度快（约 16-18GB 显存）。",
                                "en": "Xiaomi 7B audio-language model with variable-length 5Hz Dasheng encoding for fast, faithful prosody/paralinguistics (~16-18GB VRAM).",
                            },
                        },
                        {
                            "value": "qwen25_omni",
                            "label": {
                                "zh": "Qwen2.5-Omni-7B Thinker（BF16，音频 + 台词导演词）",
                                "en": "Qwen2.5-Omni-7B Thinker (BF16, audio + text voice direction)",
                            },
                            "description": {
                                "zh": "仅加载 Thinker 推理端，结合原声、原文与译文直接生成自然中文配音导演指令（约 16-19GB 显存）。",
                                "en": "Loads Thinker only to combine source audio, transcript, and Chinese line into natural Mandarin voice direction (~16-19GB VRAM).",
                            },
                        },
                    ],
                },
                {
                    "id": "drama3_long_reference",
                    "key": "drama3_long_reference",
                    "keys": ["drama3_long_reference"],
                    "type": "boolean",
                    "scope": "per_task",
                    "visible_when": {"tts_mode": "drama3_emotion"},
                    "label": {"zh": "使用长参考句（8–11 秒）", "en": "Use a longer voice reference (8–11 seconds)"},
                    "hint": {
                        "zh": "只应用于本任务。优先用同一说话人的完整长句，找不到合适长句时使用常规参考。已合成的任务需从「语音合成」重跑。",
                        "en": "Applies to this task. Prefers a complete longer line by the same speaker, with the standard selection as a fallback. Rerun from speech synthesis to apply it to an existing output.",
                    },
                    "default": DEFAULT_TASK_CONFIG["drama3_long_reference"],
                },
                {
                    "id": "tts_short_ref_window",
                    "key": "tts_short_ref_window",
                    "keys": ["tts_short_ref_window"],
                    "type": "boolean",
                    "scope": "global",
                    "label": {
                        "zh": "短句参考音频扩窗（自动拼入同人邻句稳音色，保留本句情绪）",
                        "en": "Short reference windowing (pad short clips with adjacent same-speaker speech for stable timbre)",
                    },
                    "default": True,
                },
                {
                    "id": "tts_text_normalize",
                    "key": "tts_text_normalize",
                    "keys": ["tts_text_normalize"],
                    "type": "boolean",
                    "scope": "global",
                    "label": {
                        "zh": "TTS 词条口语化预处理（配音前将 +1/-10%/10~20 等游戏符号转为口语读法，不改字幕）",
                        "en": "TTS game stat normalization (speak +1/-10%/10~20 as natural Chinese words without changing subtitles)",
                    },
                    "default": False,
                },
            ],
        },
        {
            "stage": "merge_video",
            "label": {"zh": "视频合成", "en": "Merge video"},
            "fields": [
                {
                    "id": "add_subtitles",
                    "key": "add_subtitles",
                    "keys": ["add_subtitles"],
                    "type": "boolean",
                    "scope": "global",
                    "label": {"zh": "添加字幕", "en": "Add subtitles"},
                    "default": True,
                },
                {
                    "id": "video_encoder",
                    "key": "video_encoder",
                    "keys": ["video_encoder"],
                    "type": "select",
                    "scope": "global",
                    "label": {"zh": "成片编码", "en": "Video encoder"},
                    "default": DEFAULT_VIDEO_ENCODER,
                    "options": [
                        {
                            "value": "gpu_h264",
                            "label": {"zh": "GPU H.264（默认）", "en": "GPU H.264 (default)"},
                            "description": {
                                "zh": "NVIDIA NVENC，根据原片视频轨码率计算目标。硬件不可用时回退 CPU H.264。",
                                "en": "NVIDIA NVENC with a source-based bitrate. Falls back to CPU H.264 if unavailable.",
                            },
                        },
                        {
                            "value": "gpu_av1",
                            "label": {"zh": "GPU AV1", "en": "GPU AV1"},
                            "description": {
                                "zh": "根据原片视频轨码率计算目标。需要支持 AV1 编码的 NVIDIA 显卡。",
                                "en": "Source-based bitrate. Requires an NVIDIA GPU with AV1 encoding support.",
                            },
                        },
                        {
                            "value": "cpu_h264",
                            "label": {"zh": "CPU H.264（CRF 23）", "en": "CPU H.264 (CRF 23)"},
                            "description": {
                                "zh": "使用原有的 CPU 恒定质量编码。",
                                "en": "Uses the existing constant-quality CPU encoder.",
                            },
                        },
                    ],
                },
                {
                    "id": "enhance_dubbing_audio",
                    "key": "enhance_dubbing_audio",
                    "keys": ["enhance_dubbing_audio"],
                    "type": "select",
                    "scope": "global",
                    "label": {"zh": "配音圆润与防炸修复", "en": "Smooth dubbing & de-clip audio"},
                    "default": "standard",
                    "options": [
                        {
                            "value": "off",
                            "label": {"zh": "关闭", "en": "Off"},
                            "description": {
                                "zh": "不做额外润色与动态修复，保持原始配音轨直接与背景音混音。",
                                "en": "Keep the raw dubbing track untouched and mix directly with BGM.",
                            },
                        },
                        {
                            "value": "standard",
                            "label": {"zh": "标准（默认）", "en": "Standard (default)"},
                            "description": {
                                "zh": "按音频刺耳度自适应去削波、柔化刺耳频段并防破音，正常人声几乎无影响。",
                                "en": "Adaptively de-clips, smooths harsh upper-mid grit, and limits peaks without dulling clean voices.",
                            },
                        },
                        {
                            "value": "strong",
                            "label": {"zh": "强力", "en": "Strong"},
                            "description": {
                                "zh": "更强的防炸修复、暖润塑形与动态收敛，适合明显炸麦、毛躁或尖锐刺耳的音频。",
                                "en": "Stronger de-clip/de-click repair, warmer EQ smoothing, and tighter peak control for harsh or clipped audio.",
                            },
                        },
                    ],
                },
            ],
        },
    ]
    return {
        "version": TASK_CONFIG_SCHEMA_VERSION,
        "defaults": dict(DEFAULT_TASK_CONFIG),
        "stages": stages,
    }


def validate_task_config(config: TaskConfig) -> dict[str, Any]:
    """校验任务配置并返回规范化的 JSON 字典（保留原始布尔/整型/字符串类型）。"""
    # 先验证语言方向成对合法性（非法时抛出 LanguageConfigError）
    normalized_db = normalize_config_fields(config, only_set=True)
    result = config.model_dump(exclude_unset=True)
    # 若传入了语言方向，则使用规范化后的成对语言值
    if "asr_language" in normalized_db:
        result["asr_language"] = normalized_db["asr_language"]
    if "target_language" in normalized_db:
        result["target_language"] = normalized_db["target_language"]
    return result
