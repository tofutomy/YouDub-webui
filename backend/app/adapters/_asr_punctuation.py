"""ASR 数字内部标点与时间戳边界。"""

from __future__ import annotations

import re

_NUMERIC_PUNCTUATION = {".", "．", ",", "，"}


def is_numeric_punctuation(text: str, index: int) -> bool:
    if not 0 < index < len(text) - 1 or text[index] not in _NUMERIC_PUNCTUATION:
        return False
    if not (text[index - 1].isdigit() and text[index + 1].isdigit()):
        return False
    if text[index] in {".", "．"}:
        return True
    # 千位分隔符后必须恰好有三个数字。
    end = index + 4
    return (end <= len(text) and text[index + 1:end].isdigit()
            and (end == len(text) or not text[end].isdigit()))


def numeric_alignment(parts: list[str], source: str) -> tuple[list[set[int]], set[int]]:
    """从原文映射数字标点和紧接小数部分的 token 边界。"""
    source = re.sub(r"<\|[^|>]+\|>", "", source)
    positions = [m.start() for m in re.finditer(r"[^\s▁]", source)]
    compact = ["".join(ch for ch in part if not ch.isspace() and ch != "▁") for part in parts]
    punctuation: list[set[int]] = [set() for _ in parts]
    join_before: set[int] = set()
    # 只在文本完全对应时用原文决定边界，保留 “2. 5” 这种真空格。
    if "".join(compact) != "".join(source[i] for i in positions):
        return punctuation, join_before
    cursor = 0
    for i, part in enumerate(parts):
        for j, char in enumerate(part):
            if char.isspace() or char == "▁":
                continue
            source_index = positions[cursor]
            if is_numeric_punctuation(source, source_index):
                punctuation[i].add(j)
            if (j == 0 and i and char.isdigit() and source_index >= 1
                    and is_numeric_punctuation(source, source_index - 1)):
                join_before.add(i)
            cursor += 1
    return punctuation, join_before


def merge_source_decimal_splits(utterances: list[dict], source: str) -> list[dict]:
    """修复已有 ASR 文件里原文确认为数字的跨段边界。"""
    parts = [u.get("text", "").strip() for u in utterances]
    _, joins = numeric_alignment(parts, source)
    if not joins:
        return utterances
    result: list[dict] = []
    for i, (utterance, text) in enumerate(zip(utterances, parts)):
        if i in joins and parts[i - 1][-1:] in _NUMERIC_PUNCTUATION:
            previous = result[-1]
            result[-1] = {
                **previous,
                "text": previous["text"].rstrip() + text,
                "end_time": max(previous["end_time"], utterance["end_time"]),
                "words": (previous.get("words") or []) + (utterance.get("words") or []),
            }
        else:
            result.append(utterance)
    return result
