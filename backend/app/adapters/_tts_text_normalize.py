"""TTS 配音前置文本规范化（仅改写送入语音合成引擎的文本，不修改字幕原文）。

面向游戏攻略/词条类中文配音场景，将 VoxCPM2 等端到端 TTS 容易读糊或漏读的
数值前缀符号（如 ``+1``、``+2``、``-10%``、``10~20``、``×2``）转为自然中文口语。
"""

from __future__ import annotations

import re

# 中文字符检测：未显式传入 target_language 时用于判断是否为中文语境
_ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")

# 保护 URL，避免改写链接参数中的符号
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)

# 匹配最内层半角/全角括号备注（通过迭代剥离兼容嵌套与混用括号）
_INNER_PAREN_RE = re.compile(r"[（(][^()（）]*[）)]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([,.;:!?，。！？；：、])")
_DUP_PAUSE_PUNCT_RE = re.compile(r"([,，、;；])[ \t]*\1+")
# 判断清洗后是否仍包含可朗读的文字或数字（排除仅剩孤立标点的情况）
_SPEAKABLE_CHAR_RE = re.compile(r"[A-Za-z0-9\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")

# 1) 紧贴数字的前置/运算加号：+1 / +2 / +15% / 所有技能+1 / (+1) / +1/+2 / 1+1 / HP+50
#    排除 ++（如 C++）与科学计数法 1e+5 / 1E+5；不匹配后置加号（100+ / S+ / A+）
_TIGHT_PLUS_RE = re.compile(r"(?<![+＋])(?<!\d[eE])[+＋](?=\d)")

# 2) 加号与数字间有空格且加号不在字母/数字之后：如「技能 + 1」「(+ 2)」
#    排除「100+ 200」这类后置加号后紧跟空格和另一数字的场景
_SPACED_PLUS_RE = re.compile(r"(?:^|(?<=[\s（(\[【「『，,。！？；：、/\u4e00-\u9fff]))[+＋][ \t]+(?=\d)")

# 3) 紧贴数字的词条减号/负号：-10% / 抗性-20% / -5 魔力消耗 / （-2 秒冷却）
#    排除范围（10-20、10 - 20、10%-20%）、日期（2026-12-09）、代号（GPT-4、PoE-2）、
#    科学计数法（1e-5）、双横杠（--1）以及带空格的分隔符（核心思路 - 1.）
_TIGHT_MINUS_RE = re.compile(r"(?<![A-Za-z0-9%％\-－−])(?<!\d[ \t])(?<![%％][ \t])[-－−](?=\d)")

# 4) 数字区间波浪号：10~20 / 10%~20% / 1.5～2.5 -> 10到20 / 10%到20% / 1.5到2.5
_RANGE_TILDE_RE = re.compile(r"(?<=\d)[ \t]*([%％]?)[ \t]*[~～][ \t]*(?=\d)")

# 5) 乘号 ×：×2 -> 乘2、3×4 -> 3乘4、2×伤害 -> 2倍伤害（仅匹配 Unicode 乘号，不碰英文字母 x）
_PREFIX_OR_INFIX_TIMES_RE = re.compile(r"[ \t]*×[ \t]*(?=\d)")
_SUFFIX_TIMES_RE = re.compile(r"(?<=\d)[ \t]*×(?![ \t]*\d)")


def _is_chinese_target(text: str, target_language: str | None) -> bool:
    """判断当前文本是否应按中文配音规则做前置规范化。"""
    lang = (target_language or "").strip().lower()
    if lang:
        return lang.startswith("zh")
    return bool(_ZH_CHAR_RE.search(text))


def _normalize_zh_fragment(fragment: str) -> str:
    """对非 URL 的中文片段执行确定性符号口语化替换。"""
    # 先处理区间波浪号，避免后续规则干扰数字边界
    result = _RANGE_TILDE_RE.sub(r"\1到", fragment)
    # 前置/紧贴加号转「加」
    result = _TIGHT_PLUS_RE.sub("加", result)
    result = _SPACED_PLUS_RE.sub("加", result)
    # 词条紧贴负号转「减」
    result = _TIGHT_MINUS_RE.sub("减", result)
    # Unicode 乘号转「乘 / 倍」
    result = _PREFIX_OR_INFIX_TIMES_RE.sub("乘", result)
    result = _SUFFIX_TIMES_RE.sub("倍", result)
    return result


def _strip_parentheticals_fragment(fragment: str) -> str:
    """剥离非 URL 片段中的中英文括号备注，并收敛多余空格与标点。"""
    cleaned = fragment
    # 逐层剥离最内层括号，兼容嵌套括号（最多 8 层避免极端异常输入）
    for _ in range(8):
        updated = _INNER_PAREN_RE.sub("", cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _DUP_PAUSE_PUNCT_RE.sub(r"\1", cleaned)
    return cleaned


def strip_tts_parentheticals(text: str) -> str:
    """去掉译文中供阅读参考的括号内备注（`(...)` / `（...）`），仅用于配音输入。

    若整句仅剩括号备注或剥离后不再包含可朗读字符，则返回空串（由 TTS 输出极短静音）。
    """
    if not text or not any(ch in text for ch in "()（）"):
        return text.strip()

    parts: list[str] = []
    cursor = 0
    for match in _URL_RE.finditer(text):
        if match.start() > cursor:
            parts.append(_strip_parentheticals_fragment(text[cursor:match.start()]))
        parts.append(match.group(0))
        cursor = match.end()
    if cursor < len(text):
        parts.append(_strip_parentheticals_fragment(text[cursor:]))

    result = _MULTI_SPACE_RE.sub(" ", "".join(parts)).strip()
    result = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", result)
    result = _DUP_PAUSE_PUNCT_RE.sub(r"\1", result)
    if not _SPEAKABLE_CHAR_RE.search(result):
        return ""
    return result


def prepare_tts_text(
    text: str,
    *,
    target_language: str | None = None,
    text_normalize: bool = False,
) -> str:
    """统一预处理送入 TTS 引擎的配音文本（不改动原译文与字幕）。

    1. 始终去掉括号内备注，避免配音把译注/英文原名一并读出；
    2. 开启 ``text_normalize`` 时进一步将游戏词条符号转为自然中文口语。
    """
    cleaned = strip_tts_parentheticals(text)
    if cleaned and text_normalize:
        cleaned = normalize_tts_text(cleaned, target_language=target_language)
    return cleaned


def normalize_tts_text(text: str, *, target_language: str | None = None) -> str:
    """将译文中的游戏词条/数值符号规整为适合中文 TTS 朗读的口语文本。

    注意：返回值仅用于语音合成输入，调用方不得写回译文或字幕文件。
    """
    if not text or not _is_chinese_target(text, target_language):
        return text

    # 仅改写非 URL 片段，避免破坏链接内容
    parts: list[str] = []
    cursor = 0
    for match in _URL_RE.finditer(text):
        if match.start() > cursor:
            parts.append(_normalize_zh_fragment(text[cursor:match.start()]))
        parts.append(match.group(0))
        cursor = match.end()
    if cursor < len(text):
        parts.append(_normalize_zh_fragment(text[cursor:]))
    return "".join(parts)
