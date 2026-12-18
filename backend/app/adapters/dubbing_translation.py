"""在校验后的中英译文里修复证据明确的句中切点。"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any

from .youtube_assets import _save

_DUBBING_FILE = "translation.dub.zh.json"
_MAX_JOINED_MS = 15_000
# 前句被跨句语序搬空导致字数严重偏稀时，适度放宽合并时长上限以消除半句长静音。
_MAX_UNDERFILLED_JOINED_MS = 18_000
_MAX_JOINED_ZH_CHARS = 75
_UNDERFILLED_CHARS_PER_SEC = 3.0
_ZH_PUNCT_BOUNDARY = frozenset("。！？.!?,，、；;：:…—-\"'”’)]}》」』】")
_ELLIPSIS_RESTART_PREFIXES = (
    "这", "那", "我", "你", "他", "她", "它", "但", "不过", "所以", "而且", "因为", "如果",
)
_ENOUGH_TAIL = re.compile(r"(?:\bnot|n['’]t)\s+(?:really|quite)$", re.I)
_GAIN_TAIL = re.compile(r"\b(?:get(?:ting)?|gain(?:ing)?|receiv(?:e|ing)|obtain(?:ing)?)$", re.I)
_DEGREE = re.compile(r"(并不|不)(?:太|怎么|是很)(?:…+|\.{3,})?$")
_GAIN = re.compile(
    r"(?:^|(?<=[。！？；，,]))\s*(?:(?:而且|另外|此外|同时)[，,]?\s*)?"
    r"(?:我们|你们|他们)?(?:也|还)?(?:可以|能|会|将)?(?:获得|得到|拿到)(?:…+|\.{3,})?$"
)
_GAIN_CONTINUATION = re.compile(r"^(?:(?:此外|另外|同时)[，,]?\s*)?(?:还有|还会获得|还可获得)[，,]?\s*")

_RESULT_TAIL_EN = re.compile(r"[.!?]\s+(so\s+(?:having|using|adding|get(?:ting)?)\b.+)$", re.I)
_RESULT_TAIL_ZH = re.compile(r"[。！？]\s*((?:所以|因此)[^。！？]+)$")
_PREDICATE_EN = re.compile(r"^(?:is|are|will|would|could|can)\b", re.I)
_PREDICATE_ZH = re.compile(r"^(?:就会|会|将|能|可以|让|使)")
_WORD = re.compile(r"\w+")


def _non_punct_len(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace() and ch not in _ZH_PUNCT_BOUNDARY)


def _is_underfilled_left(left: dict[str, Any]) -> bool:
    """判断前句译文相对于原片时长是否明显过稀（典型如批量翻译把后半句语义挪到了下一行）。"""
    duration_ms = int(left["end_time"]) - int(left["start_time"])
    if duration_ms < 3000:
        return False
    chars = _non_punct_len(left.get("dst") or "")
    return chars / (duration_ms / 1000.0) < _UNDERFILLED_CHARS_PER_SEC


def _join_unfinished_clause(left: dict[str, Any], right: dict[str, Any]) -> str | None:
    """在不改动翻译规则的前提下，后处理合并证据明确的中文未完结半句与紧邻续句。"""
    first_dst, next_dst = (left.get("dst") or "").strip(), (right.get("dst") or "").strip()
    if not first_dst or not next_dst:
        return None
    if len("".join(first_dst.split())) + len("".join(next_dst.split())) > _MAX_JOINED_ZH_CHARS:
        return None

    # 1. 前句以裸中文/字母收尾（无任何标点），说明译文明确停在半句中（如 "所以它不能" + "在0.66秒内..."）。
    if first_dst[-1] not in _ZH_PUNCT_BOUNDARY and next_dst[0] not in _ZH_PUNCT_BOUNDARY:
        if first_dst[-1] == next_dst[0]:
            return None
        if len(first_dst) >= 2 and next_dst.startswith(first_dst[-2:]):
            return None
        return first_dst + next_dst

    # 2. 前句以省略号收尾（如 "他们正在重做……" + "施法武器……" 或 "还有大规模的……" + "……调整"）。
    if first_dst.endswith(("……", "...")):
        prefix = first_dst.rstrip("….").rstrip()
        if not prefix or prefix[-1] in _ZH_PUNCT_BOUNDARY:
            return None
        has_leading_ellipsis = next_dst.startswith(("……", "..."))
        suffix = next_dst.lstrip("….").lstrip()
        if not suffix or suffix[0] in _ZH_PUNCT_BOUNDARY:
            return None
        # 避免把口语重启/重复词（如 "最激动人心的时刻……" + "……打游戏的时刻"）硬拼出叠词。
        if prefix[-1] == suffix[0]:
            return None
        if len(prefix) >= 2 and prefix[-2:] in suffix[:8]:
            return None
        if not has_leading_ellipsis and suffix.startswith(_ELLIPSIS_RESTART_PREFIXES):
            return None
        return prefix + suffix

    return None


def _joined_text(left: dict[str, Any], right: dict[str, Any]) -> str | None:
    first_src, next_src = left["src"].strip(), right["src"].strip()
    first_dst, next_dst = left["dst"].strip(), right["dst"].strip()
    if _ENOUGH_TAIL.search(first_src) and re.match(r"^enough\b", next_src, re.I) and next_dst.startswith("足以"):
        if degree := _DEGREE.search(first_dst):
            return first_dst[:degree.start()] + degree[1] + next_dst
    if _GAIN_TAIL.search(first_src) and (tail := _GAIN.search(first_dst)):
        duplicate = _GAIN_CONTINUATION.match(next_dst)
        if duplicate and next_dst[duplicate.end():].strip():
            prefix = first_dst[:tail.start()].rstrip()
            if prefix.endswith((",", "，")):
                prefix = prefix[:-1] + "。"
            return prefix + "此外，" + next_dst[duplicate.end():]
    return _join_unfinished_clause(left, right)


def _candidate(left: dict[str, Any], right: dict[str, Any], max_gap: int) -> str | None:
    if any(row.get("src_lang") != "en" or row.get("dst_lang") != "zh" for row in (left, right)):
        return None
    if left.get("speaker") != right.get("speaker"):
        return None
    if not 0 <= right["start_time"] - left["end_time"] <= max_gap:
        return None
    max_span = _MAX_UNDERFILLED_JOINED_MS if _is_underfilled_left(left) else _MAX_JOINED_MS
    if not right["start_time"] < right["end_time"] <= left["start_time"] + max_span:
        return None
    return _joined_text(left, right)


def _complete_result_clause(merged: dict, right: dict, following: dict, asr_file: Path) -> tuple[dict, dict] | None:
    """把句末悬空的结果从句与下一段的谓语一起配音。"""
    src, dst = following["src"].strip(), following["dst"].strip()
    if not (_RESULT_TAIL_EN.search(right["src"].strip()) and _RESULT_TAIL_ZH.search(merged["dst"])
            and _PREDICATE_EN.match(src) and _PREDICATE_ZH.match(dst)):
        return None
    src_parts = re.split(r"(?<=[.!?])\s+", src, maxsplit=1)
    dst_parts = re.split(r"(?<=[。！？])\s*", dst, maxsplit=1)
    if len(src_parts) != 2 or len(dst_parts) != 2 or not dst_parts[1]:
        return None
    try:
        utterances = json.loads(asr_file.read_bytes())["result"]["utterances"]
    except (OSError, UnicodeError, ValueError, KeyError, TypeError):
        return None
    words = [
        (token, word["start_time"])
        for row in utterances
        for word in row.get("words", [])
        if following["start_time"] <= word["start_time"] < following["end_time"]
        for token in _WORD.findall(word["text"].casefold())
    ]
    suffix = _WORD.findall(src_parts[1].casefold())
    if not suffix or len(words) <= len(suffix) or [token for token, _ in words[-len(suffix):]] != suffix:
        return None
    cut = words[-len(suffix)][1]
    if not following["start_time"] < cut < following["end_time"] or cut - merged["start_time"] > 18_000:
        return None
    return (
        {
            **merged,
            "src": merged["src"] + " " + src_parts[0],
            "dst": merged["dst"] + dst_parts[0],
            "end_time": cut,
        },
        {
            **following,
            "src": src_parts[1],
            "dst": dst_parts[1],
            "start_time": cut,
        },
    )


def _join_rows(
    rows: list[dict[str, Any]], vocals_file: Path, asr_file: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from .audio import CONTIGUOUS_SOURCE_GAP_MS, _detect_contiguous_boundaries

    candidates = [_candidate(left, right, CONTIGUOUS_SOURCE_GAP_MS) for left, right in zip(rows, rows[1:])]
    if not any(candidates):
        return rows, []

    contiguous = _detect_contiguous_boundaries(rows, vocals_file)
    rows = list(rows)
    result = []
    joins = []
    index = 0
    while index < len(rows):
        left = rows[index]
        if index < len(candidates) and candidates[index] and contiguous[index]:
            right = rows[index + 1]
            merged = {
                **left,
                "src": left["src"].rstrip() + " " + right["src"].strip(),
                "dst": candidates[index],
                "end_time": right["end_time"],
                "dubbing_joined": True,
            }
            hints = left.get("subtitle_term_hints", []) + right.get("subtitle_term_hints", [])
            if hints:
                merged["subtitle_term_hints"] = hints
            edit = {"rows": [index + 1, index + 2], "start_time": left["start_time"], "end_time": right["end_time"]}
            if index + 2 < len(rows) and contiguous[index + 1]:
                following = rows[index + 2]
                if following.get("speaker") == right.get("speaker"):
                    moved = _complete_result_clause(merged, right, following, asr_file)
                    if moved:
                        merged, rows[index + 2] = moved
                        if following_hints := following.get("subtitle_term_hints"):
                            merged["subtitle_term_hints"] = hints + following_hints
                        edit["end_time"] = merged["end_time"]
                        edit["continued_in_row"] = index + 3
                        if index + 2 < len(candidates):
                            candidates[index + 2] = None
            result.append(merged)
            joins.append(edit)
            index += 2
        else:
            result.append(left)
            index += 1
    return result, joins


def prepare_dubbing_translation(base: Path, vocals_file: Path) -> Path:
    """保留原始译文行号，另写供配音与字幕使用的译文。"""
    if not base.name.endswith(".zh.json") or not vocals_file.is_file():
        return base
    original = base.read_bytes()
    payload = json.loads(original)
    rows, joins = _join_rows(payload["translation"], vocals_file, base.with_name("asr.json"))
    output = base.with_name(_DUBBING_FILE)
    if not joins:
        output.unlink(missing_ok=True)
        return base
    content = json.dumps({
        **payload,
        "translation": rows,
        "dubbing_joins": joins,
        "dubbing_source_sha256": sha256(original).hexdigest(),
    }, ensure_ascii=False, indent=2).encode("utf-8")
    if not output.is_file() or output.read_bytes() != content:
        _save(output, content)
    return output


def get_dubbing_translation(base: Path) -> Path:
    """校验译文发生变化后，旧配音分段不能继续被复用。"""
    if not base.name.endswith(".zh.json"):
        return base
    output = base.with_name(_DUBBING_FILE)
    if not output.is_file() or not base.is_file():
        return base
    try:
        payload = json.loads(output.read_bytes())
        if payload.get("dubbing_source_sha256") == sha256(base.read_bytes()).hexdigest():
            return output
    except (OSError, UnicodeError, ValueError, AttributeError):
        pass
    return base


def dubbing_segment_dir(session: Path, translation_file: Path, kind: str) -> Path:
    directory = session / "segments" / kind
    if translation_file.name == _DUBBING_FILE:
        # 句子合并会改变后续编号，按译文内容隔离参考音频和 TTS 缓存。
        return directory / sha256(translation_file.read_bytes()).hexdigest()[:20]
    return directory
