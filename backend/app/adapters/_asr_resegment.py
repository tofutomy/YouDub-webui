"""基于词级时间戳与人声停顿的 ASR 句界重组。

Whisper 等模型原生按约 4~6 秒字幕块输出 segments，经常在完整句子中间断开
（甚至在段内已有句号的情况下跨过句号带走下一句开头几个词），或者在连贯口语中
丢失标点。本模块利用词级时间戳把跨段残句重新拼回完整句子，并对超长句或无标点
连续语音结合人声静音停顿和词法边界进行自然切分。
"""

from __future__ import annotations

from bisect import bisect_right
from pathlib import Path
import re
from typing import Any

import numpy as np

# 句末与次级标点集合
_TERMINAL_PUNCT = frozenset(".!?。！？")
_CLAUSE_STRONG_PUNCT = frozenset(";:；：")
_CLAUSE_SOFT_PUNCT = frozenset(",，、")
_CLOSING_WRAPPERS = "\"'”’)]}》」』】"
_ATTACH_LEADING_PUNCT = frozenset(".,!?;:。，！？；：、%)]}'\"”’")

# 常见英文缩写（末尾句点不视为句界）
_EN_ABBREVIATIONS = frozenset({
    "mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "vs.", "etc.",
    "e.g.", "i.e.", "fig.", "no.", "vol.", "approx.", "jr.", "sr.",
    "u.s.", "u.k.", "a.m.", "p.m.", "v.",
})

# 英文禁止留在前句末尾的悬空词（会造成明显的句中硬断）
_EN_DETERMINERS = frozenset({
    "a", "an", "the", "my", "your", "his", "her", "its", "our", "their",
    "this", "that", "these", "those", "some", "any", "every", "each",
    "no", "another", "such", "whose",
})
_EN_PREPOSITIONS = frozenset({
    "of", "in", "on", "to", "for", "with", "from", "at", "by", "about",
    "into", "onto", "through", "within", "between", "among", "under",
    "over", "above", "below", "without", "against", "toward", "towards",
    "during", "including", "regarding", "per", "than", "as",
})
_EN_CONJUNCTIONS = frozenset({
    "and", "or", "but", "so", "because", "if", "when", "whenever",
    "where", "while", "although", "though", "unless", "until", "since",
    "whether", "which", "who", "whom",
})
_EN_AUX_AND_MODIFIERS = frozenset({
    "is", "are", "was", "were", "be", "been", "being", "am",
    "will", "would", "can", "could", "shall", "should", "may", "might", "must",
    "have", "has", "had", "do", "does", "did",
    "don't", "doesn't", "didn't", "won't", "wouldn't", "can't", "couldn't",
    "shouldn't", "haven't", "hasn't", "hadn't", "isn't", "aren't", "wasn't", "weren't",
    "going", "gonna", "wanna", "gotta", "trying", "want", "need", "able",
    "not", "very", "really", "pretty", "super", "kind", "sort", "just",
    "also", "only", "even", "still", "already", "more", "most", "less",
    "all", "both", "like", "got", "get", "getting", "make", "making",
    "take", "taking", "give", "giving", "keep", "keeping", "let", "let's",
    "i'm", "you're", "we're", "they're", "he's", "she's", "it's", "that's", "there's",
    "i've", "you've", "we've", "they've", "i'll", "you'll", "we'll", "they'll",
    "i'd", "you'd", "we'd", "they'd", "i", "we", "you", "they", "he", "she",
})

# 英文固定短语：禁止在两词中间断开
_EN_TIGHT_BIGRAMS = frozenset({
    ("kind", "of"), ("sort", "of"), ("lot", "of"), ("lots", "of"), ("out", "of"),
    ("going", "to"), ("want", "to"), ("need", "to"), ("have", "to"), ("has", "to"),
    ("had", "to"), ("able", "to"), ("used", "to"), ("trying", "to"), ("order", "to"),
    ("supposed", "to"), ("how", "to"), ("as", "well"), ("well", "as"),
    ("you", "know"), ("i", "mean"), ("of", "course"), ("for", "example"),
    ("for", "instance"), ("at", "least"), ("at", "all"), ("in", "fact"),
    ("right", "now"), ("up", "to"), ("a", "lot"), ("a", "bit"), ("a", "little"),
    ("a", "few"), ("each", "other"), ("no", "matter"), ("so", "far"),
})

# 英文自然新句/从句起始词
_EN_STRONG_STARTERS = frozenset({
    "so", "now", "but", "however", "also", "then", "because", "although",
    "though", "while", "whereas", "otherwise", "instead", "basically",
    "actually", "honestly", "anyways", "anyway", "additionally", "furthermore",
    "meanwhile", "obviously", "personally", "ultimately", "unfortunately",
    "fortunately", "specifically", "especially", "next", "first", "second",
    "third", "finally", "lastly", "overall", "plus", "besides",
})
_EN_CLAUSE_STARTERS = frozenset({
    "and", "or", "if", "when", "whenever", "where", "which", "unless",
    "until", "before", "after", "since", "once", "even", "maybe", "perhaps",
})
_EN_SUBJECT_STARTERS = frozenset({
    "this", "that", "that's", "there", "there's", "it", "it's", "they",
    "they're", "we", "we're", "you", "you're", "i", "i'm", "i've", "i'd",
    "he", "she", "here", "here's", "one", "another",
})
# "and" 后紧跟这些词时大概率开启新从句，而非并列动名词/名词短语（如 "freezing and shattering"）
_EN_AND_CLAUSE_FOLLOWERS = frozenset({
    "then", "i", "i'm", "i've", "i'll", "you", "you're", "we", "they", "he",
    "she", "it", "it's", "this", "that", "that's", "there", "there's", "here",
    "here's", "now", "so", "if", "when", "also", "just", "like", "what",
})
# 不宜作为子句开头的黏着介词/副词小品词（避免把 "jump | to the next..." 拦腰切断）
_EN_STICKY_RIGHT_WORDS = frozenset({
    "of", "to", "in", "on", "at", "for", "with", "from", "by", "than", "as",
    "about", "into", "onto", "out", "up", "down", "off", "over",
})
# 英文分词结果状语起始词（常自然开启后半子句，如 "allowing me to..."）
_EN_PARTICIPLE_STARTERS = frozenset({
    "allowing", "making", "causing", "leaving", "giving", "creating",
    "leading", "resulting", "forcing", "letting", "meaning",
})
# 允许 "then" 出现在句尾的时间状语前词（其余如 "which then" / "and then" 均视为悬空连接词）
_EN_THEN_ALLOWED_PREV = frozenset({
    "until", "since", "back", "by", "from", "till", "before", "after",
})
# 常位于 "-ly" 副词之前、要求后续接动词的助动词/情态词（用于识别伪句号，如 "can instantly." | "create"）
_EN_MODAL_OR_AUX_BEFORE_ADVERB = frozenset({
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "is", "are", "was", "were", "be", "been", "have", "has", "had",
    "do", "does", "did", "to", "just", "not",
})

# 可作代词或宾语独立结束句子的限定词（如 "miss this." / "one each." / "not enough for that."），
# 不可无条件视为伪句号，仅在下一句首词为小写时按悬空词候选处理
_EN_ENDING_CAPABLE_DETERMINERS = frozenset({
    "this", "that", "these", "those", "some", "any", "each", "another", "no", "his", "her",
})

# 英文必然未完结的词尾（即便下一块被 ASR 大写首字母，末尾孤立句号也应视为伪句号）
_EN_ALWAYS_DANGLING_TAILS = (
    (_EN_DETERMINERS - _EN_ENDING_CAPABLE_DETERMINERS)
    | _EN_PREPOSITIONS
    | _EN_CONJUNCTIONS
    | frozenset({
        "just", "very", "gonna", "wanna", "gotta", "being", "trying",
        "making", "getting", "taking", "giving", "keeping", "letting", "causing", "allowing",
        "it's", "that's", "there's", "here's", "i'm", "you're", "we're", "they're",
        "he's", "she's", "i've", "you've", "we've", "they've",
        "i'll", "you'll", "we'll", "they'll", "i'd", "you'd", "we'd", "they'd",
    })
)
_EN_COPULA_AUX_TAILS = frozenset({"be", "been", "were", "was", "are", "is"})
_EN_IRREGULAR_PARTICIPLES = frozenset({
    "done", "gone", "made", "taken", "given", "shown", "known", "seen",
    "built", "kept", "left", "sent", "broken", "chosen", "written", "spoken",
    "driven", "drawn", "thrown", "grown", "blown", "worn", "torn",
})
_EN_MODAL_BEFORE_ADVERB_STRICT = frozenset({
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "to", "just", "not",
})
# 强制对齐器常剥离的标点与连字符，用于将原文标点无损投影回词级时间戳
_ALIGN_STRIPPABLE_PUNCT = frozenset(".,!?;:。，！？；：、-\"'“”‘’()[]{}—–…")

# 切分与重组参数（毫秒 / 词数）
_MAX_JOIN_GAP_MS = 1500        # 超过该静音间隔视为新段落，不跨静音拼句
_HARD_PAUSE_SPLIT_MS = 1200    # 重组块内部词间静音超过此值视为强断句边界
_DANGLING_PAUSE_SPLIT_MS = 1800  # 左词为悬空尾词时提高强断静音门槛，避免把主播想词停顿劈开
_TURN_BOUNDARY_TOLERANCE_MS = 400  # 字幕换人标记（>>）匹配到边界的容差
_SOFT_MAX_DURATION_MS = 13000  # 已有句末标点的完整句超过此时长才考虑内部拆分
_SOFT_MAX_WORDS = 45           # 完整句超过此词数才考虑内部拆分
_UNPUNCT_MAX_DURATION_MS = 11000  # 无标点长流拆分的上限时长
_UNPUNCT_MAX_WORDS = 36           # 无标点长流拆分的上限词数
_MIN_CHUNK_DURATION_MS = 2400  # 拆分后前半段最小时长
_MIN_CHUNK_WORDS = 6           # 拆分后前半段最小词数
_MIN_TAIL_DURATION_MS = 2000   # 避免在末尾留下过短尾巴
_MIN_TAIL_WORDS = 5
_IDEAL_CHUNK_DURATION_MS = 7000

_MULTI_SPACE_RE = re.compile(r"\s{2,}")


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3400 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
    )


def _compact(text: str) -> str:
    """去除所有空白字符，用于校验词序列还原的文本与原文一致。"""
    return "".join(ch for ch in text if not ch.isspace())


def _normalize_word_token(word: str) -> str:
    """提取小写词干（去掉前后标点与引号），用于英文词法边界判断。"""
    cleaned = word.strip().replace("’", "'").replace("‘", "'")
    cleaned = cleaned.strip("\"'”’“()[]{}.,!?;:。，！？；：、")
    return cleaned.casefold()


def _speaker(utterance: dict[str, Any]) -> str | None:
    speaker = utterance.get("speaker")
    additions = utterance.get("additions")
    if isinstance(additions, dict):
        speaker = additions.get("speaker", speaker)
    return None if speaker is None else str(speaker)


def _join_words_text(words: list[dict[str, Any]], language: str) -> str:
    """无损拼接词列表为自然文本，保留小数（1.0）、域名（Maxroll.GG）和缩写（I'm）。"""
    if not words:
        return ""
    # 判断是否属于 Whisper 风格（词文本自身携带前导空格）
    has_leading_space = any(
        isinstance(w.get("text"), str) and w["text"] and w["text"][0].isspace()
        for w in words[1:]
    )
    parts: list[str] = []
    for idx, word in enumerate(words):
        raw = str(word.get("text") or "")
        if not raw:
            continue
        if idx == 0:
            parts.append(raw.lstrip())
            continue
        if has_leading_space:
            # Whisper 风格：非空格开头（如 .0 / .GG / 're / %）直接紧贴前词
            if raw[0].isspace() or raw[0] in _ATTACH_LEADING_PUNCT or raw[0] == "-":
                parts.append(raw)
            else:
                prev_tail = parts[-1][-1] if parts and parts[-1] else ""
                if (not prev_tail
                        or prev_tail.isspace()
                        or prev_tail in "([{\"'“/-"
                        or _is_cjk_char(prev_tail)
                        or _is_cjk_char(raw[0])):
                    parts.append(raw)
                else:
                    parts.append(" " + raw)
        else:
            token = raw.strip()
            if not token:
                continue
            prev_tail = parts[-1][-1] if parts and parts[-1] else ""
            if (not prev_tail
                    or token[0] in _ATTACH_LEADING_PUNCT
                    or (token[0] == "-" and len(token) > 1)
                    or prev_tail in "([{\"'“/-"
                    or (language in {"zh", "ja"} and (_is_cjk_char(prev_tail) or _is_cjk_char(token[0])))):
                parts.append(token)
            else:
                parts.append(" " + token)
    return _MULTI_SPACE_RE.sub(" ", "".join(parts)).strip()


def _restore_words_punctuation(
    utterance: dict[str, Any], language: str,
) -> list[dict[str, Any]] | None:
    """校验词级时间戳；若强制对齐词表缺少标点/连字符，则从原文无损投影补回。"""
    words = utterance.get("words")
    if not isinstance(words, list) or not words:
        return None
    text = (utterance.get("text") or "").strip()
    if not text:
        return None
    for w in words:
        if not isinstance(w, dict):
            return None
        if "text" not in w or "start_time" not in w or "end_time" not in w:
            return None
    rebuilt = _join_words_text(words, language)
    if rebuilt and _compact(rebuilt) == _compact(text):
        return words

    # 强制对齐器（如 Qwen3-ForcedAligner）输出的 words 不含标点与连字符，
    # 按原文单调扫描把被剥离的标点无损挂回对应词元，避免重组时丢失标点或整段跳过。
    pos = 0
    n = len(text)
    restored: list[dict[str, Any]] = []
    total_words = len(words)
    for idx, word in enumerate(words):
        raw_token = str(word.get("text") or "")
        core = "".join(ch for ch in raw_token if not ch.isspace() and ch not in _ALIGN_STRIPPABLE_PUNCT)
        if not core:
            clean_tok = raw_token.strip()
            if not clean_tok:
                continue
            while pos < n and text[pos].isspace():
                pos += 1
            if not text.startswith(clean_tok, pos):
                return None
            restored.append({**word, "text": clean_tok})
            pos += len(clean_tok)
            continue

        while pos < n and text[pos].isspace():
            pos += 1
        slice_start = pos
        while pos < n and text[pos] in _ALIGN_STRIPPABLE_PUNCT:
            pos += 1
        for ch in core:
            while pos < n and text[pos] in _ALIGN_STRIPPABLE_PUNCT:
                pos += 1
            if pos >= n or text[pos].casefold() != ch.casefold():
                return None
            pos += 1

        if idx == total_words - 1:
            tail = pos
            while tail < n and text[tail] in _ALIGN_STRIPPABLE_PUNCT:
                tail += 1
            pos = tail
        else:
            tail = pos
            while tail < n and text[tail] in _ALIGN_STRIPPABLE_PUNCT:
                tail += 1
            if tail > pos and (tail == n or text[tail].isspace()):
                pos = tail

        restored.append({**word, "text": text[slice_start:pos]})

    if text[pos:].strip():
        return None
    rebuilt_restored = _join_words_text(restored, language)
    if not rebuilt_restored or _compact(rebuilt_restored) != _compact(text):
        return None
    return restored


def _has_valid_words(utterance: dict[str, Any], language: str) -> bool:
    """校验 utterance 的词级时间戳可用且能无损还原原文字符与标点。"""
    return _restore_words_punctuation(utterance, language) is not None


def _ends_with_terminal_punct(text: str, next_text: str = "") -> bool:
    """判断文本末尾是否为真正的句末标点，排除小数、域名、省略号与常见缩写。"""
    stripped = text.strip().rstrip(_CLOSING_WRAPPERS)
    if not stripped or stripped[-1] not in _TERMINAL_PUNCT:
        return False
    if stripped[-1] != ".":
        return True
    # 后词紧贴（无前导空格）说明点号属于小数、版本号或域名内部
    if next_text and not next_text[0].isspace():
        return False
    # 省略号后接小写词视为句内停顿而非句末
    if stripped.endswith(".."):
        nxt_clean = next_text.strip()
        if nxt_clean and nxt_clean[0].islower():
            return False
        return True
    # 排除常见英文缩写（如 Mr. / Dr. / vs. / etc. / U.S.）
    last_token = stripped.rsplit(None, 1)[-1].casefold()
    if last_token in _EN_ABBREVIATIONS:
        return False
    # 单字母缩写（如 "U." 后接 "S." 或大写专名）
    if len(last_token) == 2 and last_token[0].isalpha() and stripped[-2].isupper():
        nxt_clean = next_text.strip()
        if nxt_clean and nxt_clean[0].isupper():
            return False
    return True


def _is_word_terminal(words: list[dict[str, Any]], index: int) -> bool:
    """判断词列表中第 index 个词是否构成真正的句末边界。"""
    cur = str(words[index].get("text") or "")
    nxt = str(words[index + 1].get("text") or "") if index + 1 < len(words) else ""
    return _ends_with_terminal_punct(cur, nxt)


class _VocalPauseIndex:
    """按需加载人声轨 RMS 能量包络，查询词边界附近的真实静音停顿时长。"""

    def __init__(self, vocals_file: Path | None):
        self._vocals_file = vocals_file
        self._loaded = False
        self._silent: np.ndarray | None = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self._vocals_file is None or not self._vocals_file.is_file():
            return
        try:
            import soundfile as sf
        except ImportError:
            return
        try:
            with sf.SoundFile(self._vocals_file, "r") as handle:
                sr = handle.samplerate
                if sr <= 0 or handle.frames <= 0:
                    return
                step = max(1, round(sr * 0.01))  # 10ms 帧步长
                # 每次读取 10 秒，避免大视频一次性占过多内存
                block_frames = step * 1000
                rms_chunks: list[np.ndarray] = []
                while True:
                    data = handle.read(block_frames, dtype="float32", always_2d=True)
                    if not len(data):
                        break
                    mono = data.mean(axis=1)
                    count = len(mono) // step
                    if count <= 0:
                        continue
                    frames = mono[:count * step].reshape(count, step)
                    rms_chunks.append(np.sqrt(np.mean(frames * frames, axis=1)))
        except (OSError, RuntimeError, ValueError):
            return
        if not rms_chunks:
            return
        rms = np.concatenate(rms_chunks)
        voiced = rms[rms > 0.002]
        if voiced.size == 0:
            return
        ref = float(np.percentile(voiced, 70))
        threshold = max(0.003, ref * 0.12)
        self._silent = rms < threshold

    def pause_ms(self, prev_end_ms: int, next_start_ms: int) -> int:
        """测量边界附近与核心区重叠的最长连续静音段（毫秒）。"""
        self._ensure_loaded()
        if self._silent is None:
            return 0
        count = len(self._silent)
        mid = (prev_end_ms + next_start_ms) // 2
        lo = max(0, min(count - 1, (mid - 150) // 10))
        hi = max(lo, min(count - 1, (mid + 150) // 10))
        scan_lo = max(0, lo - 60)
        scan_hi = min(count, hi + 60)
        silent = self._silent
        longest = 0
        idx = scan_lo
        while idx < scan_hi:
            if not silent[idx]:
                idx += 1
                continue
            run_start = idx
            while idx < scan_hi and silent[idx]:
                idx += 1
            run_end = idx - 1
            if run_end >= lo and run_start <= hi:
                longest = max(longest, (run_end - run_start + 1) * 10)
        return longest


def _is_dangling_en_tail(word_text: str) -> bool:
    """判断英文词是否属于不宜留在句尾的悬空词。"""
    norm = _normalize_word_token(word_text)
    return (
        norm in _EN_DETERMINERS
        or norm in _EN_PREPOSITIONS
        or norm in _EN_CONJUNCTIONS
        or norm in _EN_AUX_AND_MODIFIERS
    )


def _has_turn_near(turns: list[int], left_ms: int, right_ms: int) -> bool:
    """判断换人标记是否落在 [left_ms, right_ms] 边界附近。"""
    if not turns:
        return False
    lo = left_ms - _TURN_BOUNDARY_TOLERANCE_MS
    hi = right_ms + _TURN_BOUNDARY_TOLERANCE_MS
    pos = bisect_right(turns, lo - 1)
    return pos < len(turns) and turns[pos] <= hi


def _boundary_score(
    words: list[dict[str, Any]],
    index: int,
    language: str,
    target_ms: int,
    pause_index: _VocalPauseIndex,
    turns: list[int],
) -> float:
    """对在 words[index] 之后切分的自然程度打分，分越高越适合断句。"""
    cur_word = words[index]
    nxt_word = words[index + 1]
    cur_raw = str(cur_word.get("text") or "")
    nxt_raw = str(nxt_word.get("text") or "")
    cur_stripped = cur_raw.strip().rstrip(_CLOSING_WRAPPERS)

    score = 0.0

    # 1. 绝不拆开紧贴词元（如 1 + .0、Maxroll + .GG、you + 're）
    if nxt_raw and not nxt_raw[0].isspace() and any(
        str(w.get("text") or "").startswith(" ") for w in words[1:min(len(words), 10)]
    ):
        score -= 200.0

    # 2. 标点加分
    if cur_stripped:
        tail = cur_stripped[-1]
        if _is_word_terminal(words, index):
            score += 120.0
        elif tail in _CLAUSE_STRONG_PUNCT:
            score += 75.0
        elif tail in _CLAUSE_SOFT_PUNCT:
            score += 55.0

    # 2.5 字幕换人标记（>>）落在词边界附近时给予高分引导
    if _has_turn_near(turns, int(cur_word["end_time"]), int(nxt_word["start_time"])):
        score += 95.0

    # 3. 词间停顿 + 真实人声静音加分
    word_gap = max(0, int(nxt_word["start_time"]) - int(cur_word["end_time"]))
    audio_pause = pause_index.pause_ms(int(cur_word["end_time"]), int(nxt_word["start_time"]))
    effective_pause = max(word_gap, audio_pause)
    if effective_pause >= 180:
        # 180ms~800ms 停顿映射为 20~90 分
        score += min(90.0, 20.0 + (effective_pause - 180) * 0.115)

    # 4. 英文词法边界：保护不可断尾词，奖励从句/新句起始词
    if language == "en":
        cur_norm = _normalize_word_token(cur_raw)
        nxt_norm = _normalize_word_token(nxt_raw)
        prev_norm = _normalize_word_token(str(words[index - 1].get("text") or "")) if index > 0 else ""
        if (cur_norm, nxt_norm) in _EN_TIGHT_BIGRAMS:
            score -= 150.0
        if cur_norm == "how" and nxt_norm in _EN_SUBJECT_STARTERS and effective_pause < 350:
            score -= 100.0
        if cur_norm in _EN_DETERMINERS:
            score -= 120.0
        elif cur_norm in _EN_PREPOSITIONS:
            score -= 110.0
        elif cur_norm in _EN_CONJUNCTIONS:
            score -= 100.0
        elif cur_norm == "then" and prev_norm not in _EN_THEN_ALLOWED_PREV:
            # 阻止把 "which then" / "and then" 等承接副词留在前句末尾（保留 "until then" 等合法结尾）
            score -= 100.0
        elif cur_norm in _EN_AUX_AND_MODIFIERS:
            score -= 85.0

        # 避免在黏着介词前硬切（如 "jump | to the next mob pack"）
        if nxt_norm in _EN_STICKY_RIGHT_WORDS:
            score -= 55.0

        # 新句或从句起始词加分；如果刚好伴随真实停顿，置信度更高
        if nxt_norm in _EN_STRONG_STARTERS:
            score += 38.0 + (18.0 if effective_pause >= 180 else 0.0)
        elif nxt_norm == "and":
            after_nxt = _normalize_word_token(str(words[index + 2].get("text") or "")) if index + 2 < len(words) else ""
            if after_nxt in _EN_AND_CLAUSE_FOLLOWERS:
                score += 26.0 + (18.0 if effective_pause >= 180 else 0.0)
            else:
                # 并列词组（如 "freezing and shattering"）仅给很弱的加分，优先让位给真正从句边界
                score += 6.0 + (10.0 if effective_pause >= 180 else 0.0)
        elif nxt_norm in _EN_CLAUSE_STARTERS:
            score += 26.0 + (18.0 if effective_pause >= 180 else 0.0)
        elif nxt_norm in _EN_PARTICIPLE_STARTERS:
            score += 22.0 + (16.0 if effective_pause >= 180 else 0.0)
        elif nxt_norm in _EN_SUBJECT_STARTERS and effective_pause >= 220:
            score += 18.0

    # 5. 时长均衡偏置（温和扣分，避免在同等边界下切出头重脚轻的片段）
    chunk_dur = max(0, int(cur_word["end_time"]) - int(words[0]["start_time"]))
    score -= abs(chunk_dur - target_ms) / 1000.0 * 4.0
    return score


def _split_long_word_chunk(
    words: list[dict[str, Any]],
    language: str,
    pause_index: _VocalPauseIndex,
    turns: list[int],
    *,
    has_terminal_end: bool,
    sentence_limits: tuple[int, int] | None = None,
) -> list[list[dict[str, Any]]]:
    """将超长句或无标点连续词流按最自然边界拆分为多个时长适中的片段。"""
    default_limits = (
        (_SOFT_MAX_DURATION_MS, _SOFT_MAX_WORDS) if has_terminal_end else
        (_UNPUNCT_MAX_DURATION_MS, _UNPUNCT_MAX_WORDS)
    )
    max_dur, max_words = sentence_limits or default_limits

    result: list[list[dict[str, Any]]] = []
    remaining = words

    while remaining:
        total_dur = max(0, int(remaining[-1]["end_time"]) - int(remaining[0]["start_time"]))
        if total_dur <= max_dur and len(remaining) <= max_words:
            result.append(remaining)
            break

        # 确定目标切分时长：如果总量在 1~2 倍上限之间，尽量对半切避免留下过短尾段
        if total_dur <= max_dur * 1.9:
            target_ms = total_dur // 2
        else:
            target_ms = _IDEAL_CHUNK_DURATION_MS

        # 在可行窗口内挑选综合得分最高的切点
        start_ms = int(remaining[0]["start_time"])
        end_ms = int(remaining[-1]["end_time"])
        candidates: list[int] = []
        fallback_candidates: list[int] = []
        for idx in range(len(remaining) - 1):
            left_words = idx + 1
            right_words = len(remaining) - left_words
            left_dur = int(remaining[idx]["end_time"]) - start_ms
            right_dur = end_ms - int(remaining[idx + 1]["start_time"])
            if left_words < _MIN_CHUNK_WORDS or left_dur < _MIN_CHUNK_DURATION_MS:
                continue
            if right_words < _MIN_TAIL_WORDS or right_dur < _MIN_TAIL_DURATION_MS:
                continue
            if left_dur <= max_dur + 2000 and left_words <= max_words + 6:
                candidates.append(idx)
            elif not candidates and left_dur <= max_dur + 5000:
                fallback_candidates.append(idx)

        pool = candidates or fallback_candidates
        if not pool:
            result.append(remaining)
            break

        best_idx = max(
            pool,
            key=lambda i: _boundary_score(remaining, i, language, target_ms, pause_index, turns),
        )
        result.append(remaining[:best_idx + 1])
        remaining = remaining[best_idx + 1:]

    return result


def _split_word_run(
    words: list[dict[str, Any]],
    language: str,
    pause_index: _VocalPauseIndex,
    turns: list[int],
    sentence_limits: tuple[int, int] | None = None,
) -> list[list[dict[str, Any]]]:
    """先按句末标点与大静音切出完整句子，再对超长句/无标点流按自然边界细分。"""
    if not words:
        return []

    raw_sentences: list[tuple[list[dict[str, Any]], bool]] = []
    start = 0
    for idx in range(len(words) - 1):
        terminal = _is_word_terminal(words, idx)
        word_gap = int(words[idx + 1]["start_time"]) - int(words[idx]["end_time"])
        pause_threshold = (
            _DANGLING_PAUSE_SPLIT_MS
            if language == "en" and _is_dangling_en_tail(str(words[idx].get("text") or ""))
            else _HARD_PAUSE_SPLIT_MS
        )
        if terminal or word_gap >= pause_threshold:
            raw_sentences.append((words[start:idx + 1], terminal))
            start = idx + 1
    tail = words[start:]
    if tail:
        raw_sentences.append((tail, _is_word_terminal(tail, len(tail) - 1)))

    chunks: list[list[dict[str, Any]]] = []
    for sentence_words, has_terminal in raw_sentences:
        chunks.extend(
            _split_long_word_chunk(
                sentence_words, language, pause_index, turns,
                has_terminal_end=has_terminal, sentence_limits=sentence_limits,
            )
        )
    return chunks


def _build_utterance(
    words: list[dict[str, Any]],
    template: dict[str, Any],
    language: str,
) -> dict[str, Any] | None:
    text = _join_words_text(words, language)
    if not text:
        return None
    start_time = int(words[0]["start_time"])
    end_time = max(start_time, *(int(w["end_time"]) for w in words))
    row: dict[str, Any] = {
        "text": text,
        "start_time": start_time,
        "end_time": end_time,
        "words": words,
    }
    for key in ("speaker", "additions"):
        if key in template:
            row[key] = template[key]
    return row


def _has_spurious_period_split(prev_text: str, next_text: str) -> bool:
    """判断英文前句末尾孤立句号是否属于块边界伪标点（如 "they just make." | "sense ..."）。"""
    stripped = prev_text.strip()
    nxt = next_text.strip()
    if not stripped.endswith(".") or stripped.endswith("...") or not nxt:
        return False
    tokens = stripped[:-1].strip().split()
    if not tokens:
        return False
    last = _normalize_word_token(tokens[-1])
    if last in _EN_ALWAYS_DANGLING_TAILS:
        return True
    prev = _normalize_word_token(tokens[-2]) if len(tokens) >= 2 else ""
    if nxt[0].islower():
        if last in _EN_AUX_AND_MODIFIERS or last in _EN_ENDING_CAPABLE_DETERMINERS:
            return True
        return last.endswith("ly") and len(last) >= 5 and prev in _EN_MODAL_OR_AUX_BEFORE_ADVERB
    # 下一块首词被 ASR 独立大写时，仅对高置信度伪句号（情态+副词、系动词+分词）放行
    nxt_first = _normalize_word_token(nxt.split(None, 1)[0])
    if (
        last.endswith("ly")
        and len(last) >= 5
        and prev in _EN_MODAL_BEFORE_ADVERB_STRICT
        and nxt_first not in (_EN_STRONG_STARTERS | _EN_SUBJECT_STARTERS)
    ):
        return True
    if last in _EN_COPULA_AUX_TAILS and (
        (nxt_first.endswith(("ed", "ing")) and len(nxt_first) >= 5)
        or nxt_first in _EN_IRREGULAR_PARTICIPLES
    ):
        return True
    return False


def _repair_spurious_period_boundaries(
    utterances: list[dict[str, Any]],
    language: str,
    turns: list[int],
) -> list[dict[str, Any]]:
    """剥离紧邻段边界处的伪句号，让后续词级重组能把被截断的完整句重新接回并自然断句。"""
    if language != "en" or len(utterances) < 2:
        return utterances
    repaired = list(utterances)
    for idx in range(len(repaired) - 1):
        prev = repaired[idx]
        nxt = repaired[idx + 1]
        if _speaker(prev) != _speaker(nxt):
            continue
        gap = int(nxt["start_time"]) - int(prev["end_time"])
        if not (-100 <= gap <= 450):
            continue
        if _has_turn_near(turns, int(prev["end_time"]), int(nxt["start_time"])):
            continue
        if not _has_spurious_period_split(prev.get("text") or "", nxt.get("text") or ""):
            continue
        prev_words = _restore_words_punctuation(prev, language)
        nxt_words = _restore_words_punctuation(nxt, language)
        if not prev_words or not nxt_words:
            continue
        # 复制并剥离伪句号，仅当词级时间戳仍可无损还原文本时生效，避免丢失其它标点
        new_text = (prev.get("text") or "").rstrip()[:-1].rstrip()
        new_words = [dict(w) for w in prev_words]
        last_word_text = str(new_words[-1].get("text") or "")
        if last_word_text.rstrip().endswith(".") and not last_word_text.rstrip().endswith("..."):
            new_words[-1]["text"] = last_word_text.rstrip()[:-1]
        candidate = {**prev, "text": new_text, "words": new_words}
        if _has_valid_words(candidate, language):
            repaired[idx] = candidate
            repaired[idx + 1] = {**nxt, "words": [dict(w) for w in nxt_words]}
    return repaired


def _speaker_word_groups(text, words, timeline, split_speakers, turn_starts, pause_index):
    from itertools import accumulate

    from .audio import CONTIGUOUS_MID_SENTENCE_VOCAL_PAUSE_MS

    labels = [timeline.speaker_at(int(word["start_time"]), int(word["end_time"])) for word in words]
    unconfirmed = [label is None and timeline.has_unconfirmed(int(word["start_time"]), int(word["end_time"]))
                   for word, label in zip(words, labels)]
    boundaries = set()
    caption_boundaries = set()
    pause_boundaries = set()
    source_spaces = set(accumulate(map(len, text.split())))
    offset = 0
    for index, (left, right) in enumerate(zip(words, words[1:]), 1):
        left_start, left_end = int(left["start_time"]), int(left["end_time"])
        right_start = int(right["start_time"])
        offset += len(_compact(left["text"]))
        cue = bisect_right(turn_starts, left_start)
        if cue < len(turn_starts) and turn_starts[cue] <= right_start:
            boundaries.add(index)
            caption_boundaries.add(index)
        elif unconfirmed[index - 1] or unconfirmed[index]:
            # 对离群词只在原句内部承接，保留独立回应、完整句尾和明显停顿。
            next_text = (" " if offset in source_spaces else "") + right["text"].lstrip()
            pause = max(right_start - left_end, pause_index.pause_ms(left_end, right_start))
            if _ends_with_terminal_punct(left["text"], next_text) or pause >= _HARD_PAUSE_SPLIT_MS:
                boundaries.add(index)
            elif pause >= CONTIGUOUS_MID_SENTENCE_VOCAL_PAUSE_MS:
                # 短气口削弱同人归属的证据，沿用原分句的强停顿门槛决定是否断开。
                pause_boundaries.add(index)

    assignment_boundaries = boundaries | pause_boundaries
    for index, word in enumerate(words):
        if unconfirmed[index] and index not in assignment_boundaries and index + 1 not in assignment_boundaries:
            labels[index] = timeline.speaker_at(int(word["start_time"]), int(word["end_time"]), include_candidates=True)
            unconfirmed[index] = labels[index] is None

    groups = []
    group_label = None
    group_unconfirmed = False
    previous_caption_speaker = None
    for index, (word, label, uncertain) in enumerate(zip(words, labels, unconfirmed)):
        speaker_changed = group_label is not None and label is not None and label != group_label
        uncertainty_changed = group_unconfirmed != uncertain and (group_label is not None or label is not None)
        if not groups or index in boundaries or (split_speakers and (speaker_changed or uncertainty_changed)):
            previous_caption_speaker = groups[-1][0] if groups and index in caption_boundaries else None
            groups.append([None, []])
            group_label = None
            group_unconfirmed = False
        group_label = group_label or label
        group_unconfirmed |= uncertain
        # 字幕明确换人而声纹仍重复时，保留接话边界并暂不认领说话人。
        groups[-1][0] = None if group_unconfirmed or group_label == previous_caption_speaker else group_label
        groups[-1][1].append(word)
    return groups


def apply_speaker_timeline(utterances, language, timeline, *, turn_starts=(), pause_index=None):
    """先按换人断开可用的词流，再把音频说话人标签写给后续分句。"""
    result = []
    changes = timeline.changes
    pause_index = pause_index or _VocalPauseIndex(None)
    for index, utterance in enumerate(utterances):
        start, end = int(utterance["start_time"]), int(utterance["end_time"])
        speaker = timeline.speaker_at(start, end)
        split_speakers = any(start < boundary < end for boundary in changes)
        unconfirmed = timeline.has_unconfirmed(start, end)
        if split_speakers or unconfirmed or any(start < cue < end for cue in turn_starts):
            restored_words = _restore_words_punctuation(utterance, language)
            if restored_words is not None:
                groups = _speaker_word_groups(utterance["text"], restored_words, timeline, split_speakers, turn_starts, pause_index)
                if language == "en" and split_speakers:
                    for (left_label, head), (right_label, tail) in zip(groups, groups[1:]):
                        if not head or len(tail) < 2 or left_label is None or right_label is None or left_label == right_label:
                            continue
                        word = tail[0]
                        gap = int(word["start_time"]) - int(head[-1]["end_time"])
                        near_change = any(abs(int(word["start_time"]) - cut) < 120 for cut in changes)
                        # 换人点可能略早，保留介词后的句尾词，同时保护已确认的单词接话。
                        if (near_change and gap < 100
                                and not _has_turn_near(turn_starts, int(head[-1]["end_time"]), int(word["start_time"]))
                                and _normalize_word_token(head[-1]["text"]) in (_EN_PREPOSITIONS | _EN_DETERMINERS)
                                and _ends_with_terminal_punct(word["text"])):
                            head.append(tail.pop(0))
                if len(groups) > 1:
                    for group, (label, words) in enumerate(groups):
                        row = _build_utterance(words, utterance, language)
                        if row is not None:
                            result.append(_set_audio_speaker(row, label or f"unknown-{index}-{group}"))
                    continue
                speaker = groups[0][0]
            elif unconfirmed:
                speaker = None
        result.append(_set_audio_speaker(utterance, speaker or f"unknown-{index}"))
    return result


def _set_audio_speaker(utterance, speaker):
    row = {**utterance, "speaker": speaker}
    if isinstance(row.get("additions"), dict):
        row["additions"] = {**row["additions"], "speaker": speaker}
    return row


def resegment_utterances(
    utterances: list[dict[str, Any]],
    language: str = "en",
    *,
    turn_starts: list[int] | None = None,
    vocals_file: Path | None = None,
    sentence_limits: tuple[int, int] | None = None,
    pause_index: _VocalPauseIndex | None = None,
) -> list[dict[str, Any]]:
    """对存在句中切分或超长无标点流的 utterances 按词级时间戳重新切句。

    对于已经以句末标点干净闭合、且长度适中的单个 utterance，原样保留以避免
    不必要的扰动；对于末尾无句末标点的连续段，合并词流后按句末标点、人声停顿
    和英文词法边界重新切分。
    """
    if not utterances:
        return utterances

    turns = turn_starts or []
    utterances = _repair_spurious_period_boundaries(utterances, language, turns)
    pause_index = pause_index or _VocalPauseIndex(vocals_file)
    result: list[dict[str, Any]] = []
    idx = 0
    total = len(utterances)

    while idx < total:
        current = utterances[idx]
        cur_words = _restore_words_punctuation(current, language)
        if cur_words is None:
            result.append(current)
            idx += 1
            continue

        # 收集需要联合重组的连续段：前段未以句末标点结尾时，向后吸收同一说话人的后续段
        run: list[tuple[dict[str, Any], list[dict[str, Any]]]] = [(current, cur_words)]
        while idx + 1 < total:
            prev, _ = run[-1]
            nxt = utterances[idx + 1]
            nxt_words = _restore_words_punctuation(nxt, language)
            if nxt_words is None:
                break
            if _ends_with_terminal_punct(prev.get("text") or ""):
                break
            gap = int(nxt["start_time"]) - int(prev["end_time"])
            if gap > _MAX_JOIN_GAP_MS:
                break
            if _speaker(prev) != _speaker(nxt):
                break
            # 仅当字幕换人标记（>>）正好落在相邻两段边界附近时阻断跨段拼接
            if _has_turn_near(turns, int(prev["end_time"]), int(nxt["start_time"])):
                break
            run.append((nxt, nxt_words))
            idx += 1

        idx += 1

        # 单个已闭合且不过长的 utterance 保持原样，不改变原有干净句界
        if len(run) == 1:
            only, only_words = run[0]
            dur = int(only["end_time"]) - int(only["start_time"])
            wcount = len(only_words)
            ended = _ends_with_terminal_punct(only.get("text") or "")
            closed_duration, closed_words = sentence_limits or (_SOFT_MAX_DURATION_MS, _SOFT_MAX_WORDS)
            open_duration, open_words = sentence_limits or (_UNPUNCT_MAX_DURATION_MS, _UNPUNCT_MAX_WORDS)
            if ended and dur <= closed_duration and wcount <= closed_words:
                result.append(only)
                continue
            if not ended and dur <= open_duration and wcount <= open_words:
                # 单段末尾无标点但已无后续可接（如静音后或片尾），若内部无句末标点也无需拆
                if not any(_is_word_terminal(only_words, i) for i in range(len(only_words) - 1)):
                    result.append(only)
                    continue

        combined_words = [w for _, words_list in run for w in words_list]
        chunks = _split_word_run(combined_words, language, pause_index, turns, sentence_limits)
        for chunk in chunks:
            built = _build_utterance(chunk, run[0][0], language)
            if built is not None:
                result.append(built)

    return result
