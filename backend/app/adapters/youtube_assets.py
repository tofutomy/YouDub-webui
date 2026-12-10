"""下载 YouTube 原始英文字幕和封面，并对齐已有转录校对用词。"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from difflib import SequenceMatcher
from html import unescape
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import parse_qs, urlsplit

from yt_dlp.networking.exceptions import RequestError

from ..config import ffmpeg_binary
from ..glossary import Glossary

CAPTION = Path("metadata/source.en.vtt")
CAPTION_INFO = Path("metadata/source.en.info.json")
COVER = Path("media/cover_source.jpg")
_MAX_CAPTION_BYTES = 4_000_000
_MAX_COVER_BYTES = 12_000_000
_TIMESTAMP = r"(?:\d{2,}:)?\d{2}:\d{2}\.\d{3}"
_CUE = re.compile(rf"^({_TIMESTAMP})\s+-->\s+({_TIMESTAMP})(?:\s|$)")
_INLINE = re.compile(rf"<{_TIMESTAMP}>")
_WORD = re.compile(r"[a-zA-Z]+(?:['’][a-zA-Z]+)*|\d+(?:[.,]\d+)*")
_TAG = re.compile(r"<[^>]+>")
_SELF_INTRO = re.compile(
    r"\b(?:hi|hey|hello|this\s+is)[,!.]?\s+(?:this\s+is\s+)?"
    r"(?P<name>[a-z][a-z0-9'’.-]*(?:\s+[a-z0-9'’.-]+){0,3})[,.]?\s+"
    r"here\s+(?P<after>with\s+[a-z]+\b|again\b)",
    re.I,
)
_MEANING_WORDS = {"no", "not", "never", "without", "only"}
_CAPTION_HESITATIONS = {"um", "uh", "erm", "hmm"}
_CAPTION_SOUND = re.compile(r"\[(?:music|applause|laughter|cheering|inaudible)\]", re.I)
_SHORT_FUNCTION_WORDS = {"a", "an", "and", "are", "at", "by", "for", "in", "is", "it", "of", "on", "or", "our", "the", "to"}
_ARTICLES = {"a", "an", "the"}
_UNITS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_DIGIT_WORD = "|".join(_UNITS[1:10])
_UNDER_HUNDRED = rf"(?:(?:{'|'.join(_TENS)})(?:[ -]+(?:{_DIGIT_WORD}))?|{'|'.join(_UNITS)})"
_SPOKEN_NUMBER = rf"(?:{_DIGIT_WORD})\s+hundred(?:\s+(?:and\s+)?{_UNDER_HUNDRED})?|{_UNDER_HUNDRED}"
_NUMBER_VALUES = {word: value for value, word in enumerate(_UNITS)} | dict(zip(_TENS, range(20, 100, 10)))
_ALIGNMENT_NUMBER = re.compile(
    rf"(?<![\w.,])(?:(?P<digits>\d+(?:[.,]\d+)*)|(?P<spoken>{_SPOKEN_NUMBER}))\b"
    r"(?P<percent>\s*(?:%|per\s*cent\b))?",
    re.I,
)


@dataclass(frozen=True)
class Cue:
    start: int
    end: int
    text: str


def _time_ms(value: str) -> int:
    *clock, seconds = value.split(":")
    whole, ms = seconds.split(".")
    clock = [0, *map(int, clock)] if len(clock) == 1 else list(map(int, clock))
    return ((clock[0] * 60 + clock[1]) * 60 + int(whole)) * 1000 + int(ms)


def read_cues(text: str, *, automatic: bool = False) -> list[Cue]:
    text = text.lstrip("\ufeff").replace("\r\n", "\n")
    if not text.startswith("WEBVTT"):
        return []
    cues = []
    # YouTube 的滚动字幕有时用单个空格填充行，真正的块分隔是空行。
    for block in re.split(r"\n\n+", text):
        lines = block.splitlines()
        timing = next((i for i, line in enumerate(lines[:2]) if _CUE.match(line.strip())), None)
        if timing is None:
            continue
        match = _CUE.match(lines[timing].strip())
        start, end = map(_time_ms, match.groups())
        body = [line for line in lines[timing + 1:] if line.strip()]
        timed_lines = [line for line in body if _INLINE.search(line)] if automatic else []
        if timed_lines:
            # 滚动字幕会重复上一行，只取带有新词时间戳的行。
            body = timed_lines
        elif automatic:
            if end - start <= 50:
                continue
            if len(body) > 1 and cues and start <= cues[-1].end + 150:
                first = " ".join(unescape(_TAG.sub("", body[0])).split())
                if first.casefold() == cues[-1].text.casefold():
                    body = body[1:]
        cleaned = " ".join(unescape(_TAG.sub("", " ".join(body))).split())
        if end <= start or not _WORD.search(cleaned):
            continue
        if cues and cues[-1].text.casefold() == cleaned.casefold() and start <= cues[-1].end + 150:
            # 重复的声音标签仍覆盖当前区间，例如贯穿开场的多段音乐字幕。
            if cleaned.startswith("[") and cleaned.endswith("]"):
                cues[-1] = Cue(cues[-1].start, max(cues[-1].end, end), cues[-1].text)
            continue
        cues.append(Cue(start, end, cleaned))
    return sorted(cues, key=lambda cue: cue.start)


def read_session_cues(session: Path) -> list[Cue]:
    try:
        kind = json.loads((session / CAPTION_INFO).read_text(encoding="utf-8")).get("kind")
        if kind in {"manual", "automatic"}:
            return read_cues((session / CAPTION).read_text(encoding="utf-8-sig"), automatic=kind == "automatic")
    except (OSError, ValueError, AttributeError):
        pass
    return []


def _save(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".source-", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_bytes(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _fetch(ydl, url: str, maximum: int) -> bytes:
    with ydl.urlopen(url) as response:
        data = response.read(maximum + 1)
    if not data or len(data) > maximum:
        raise ValueError("无效的原视频附属文件")
    return data


def _english_vtt(info):
    for kind, key in (("manual", "subtitles"), ("automatic", "automatic_captions")):
        tracks = info.get(key) or {}
        languages = [name for name in tracks if re.fullmatch(r"en(?:[-_][a-zA-Z0-9]+)*", name, re.I)]
        languages.sort(key=lambda name: (name.lower() not in {"en", "en-orig"}, name.lower()))
        seen = set()
        for language in languages:
            for track in tracks[language]:
                url = track.get("url", "")
                if (track.get("ext") != "vtt" or not url or url in seen
                        or "tlang" in parse_qs(urlsplit(url).query, keep_blank_values=True)):
                    continue
                seen.add(url)
                yield kind, language, url


def _download_caption(ydl, info, session: Path) -> None:
    if (session / CAPTION).is_file() and (session / CAPTION_INFO).is_file():
        return
    for kind, language, url in _english_vtt(info):
        try:
            raw = _fetch(ydl, url, _MAX_CAPTION_BYTES)
            if not read_cues(raw.decode("utf-8-sig"), automatic=kind == "automatic"):
                continue
            _save(session / CAPTION, raw)
            _save(session / CAPTION_INFO, json.dumps({"kind": kind, "language": language}).encode())
            return
        except (RequestError, OSError, ValueError):
            continue


def _jpeg(raw: bytes) -> bytes:
    if raw.startswith(b"\xff\xd8"):
        return raw
    process = subprocess.run(
        [ffmpeg_binary(), "-v", "error", "-i", "pipe:0", "-frames:v", "1", "-f", "image2pipe",
         "-vcodec", "mjpeg", "-q:v", "2", "pipe:1"],
        input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=12, check=True,
    )
    if not process.stdout.startswith(b"\xff\xd8"):
        raise ValueError("封面文件无法解码")
    return process.stdout


def _download_cover(ydl, info, session: Path) -> None:
    if (session / COVER).is_file():
        return
    thumbs = [item for item in info.get("thumbnails", []) if item.get("url")]
    if not thumbs and info.get("thumbnail"):
        thumbs.append({"url": info["thumbnail"]})
    thumbs.sort(key=lambda thumb: (
        (thumb.get("width") or 0) * (thumb.get("height") or 0),
        urlsplit(thumb["url"]).path.lower().endswith((".jpg", ".jpeg")),
    ), reverse=True)
    for thumb in thumbs[:5]:
        try:
            _save(session / COVER, _jpeg(_fetch(ydl, thumb["url"], _MAX_COVER_BYTES)))
            return
        except (RequestError, OSError, ValueError, subprocess.SubprocessError):
            continue


def download_youtube_assets(ydl, info, session: Path) -> None:
    _download_caption(ydl, info, session)
    _download_cover(ydl, info, session)


def _tokens(text: str):
    return [word.group().casefold().replace("’", "'") for word in _WORD.finditer(text)]


def _known_caption_term(ref: list[str], start: int, end: int, glossary: Glossary, *,
                        min_words: int = 1) -> tuple[str, int, int] | None:
    # 字幕中确认的词条必须完整覆盖被替换的片段。
    for left in range(max(0, end - 6), start + 1):
        for right in range(max(end, left + min_words), min(len(ref), left + 6) + 1):
            pair = glossary.term(" ".join(ref[left:right]))
            if pair:
                return pair[0], left, right
    return None


@dataclass(frozen=True)
class _AlignmentToken:
    key: str
    start: int
    end: int
    term: str = ""


def _number_key(match: re.Match) -> str:
    if digits := match["digits"]:
        return digits + ("%" if match["percent"] else "")
    words = match["spoken"].lower().replace("-", " ").split()
    hundreds = 0
    if "hundred" in words:
        hundreds = _NUMBER_VALUES[words[0]] * 100
        words = words[2:]
    value = hundreds + sum(_NUMBER_VALUES[word] for word in words if word != "and")
    return str(value) + ("%" if match["percent"] else "")


def _alignment_tokens(text: str, glossary: Glossary, spellings: dict[str, str]) -> list[_AlignmentToken]:
    from .game_term_correction import _term_spans

    # 匹配走规范词名，保留原字符区间，替换时不重写周围的数字和标点。
    terms = {start: (end, term) for _, _, start, end, (term, _) in _term_spans(text, glossary, spellings)}
    numbers = {match.start(): match for match in _ALIGNMENT_NUMBER.finditer(text)}
    tokens = []
    end = 0
    for match in _WORD.finditer(text):
        start = match.start()
        if start < end:
            continue
        if start in terms:
            end, term = terms[start]
            tokens.append(_AlignmentToken(term.casefold(), start, end, term))
            continue
        if number := numbers.get(start):
            end = number.end()
            tokens.append(_AlignmentToken(_number_key(number), start, end))
            continue
        end = match.end()
        tokens.append(_AlignmentToken(match.group().casefold().replace("’", "'"), start, end))
    return tokens


def _unique_term_slot(words: list[str], start: int, end: int) -> bool:
    slot = words[start - 2:end + 2]
    return sum(words[i:i + len(slot)] == slot for i in range(len(words) - len(slot) + 1)) == 1


def _caption_slots(heard: list[str], written: list[str], opcodes, first: int, last: int):
    # 只返回两侧都有定位词、在当前窗口中唯一的短差异。
    for previous, op, following in zip(opcodes, opcodes[1:], opcodes[2:]):
        kind, a, b, c, d = op
        if (kind != "replace" or not first <= a < b <= last or b - a > 3 or d - c > 3
                or previous[0] != "equal" or a - previous[1] < 2
                or following[0] != "equal" or following[2] - b < 2):
            continue
        if _unique_term_slot(heard, a, b) and _unique_term_slot(written, c, d):
            yield a, b, c, d, a - previous[1], following[2] - b


def _caption_term_edits(text: str, draft: list[_AlignmentToken], first: int, last: int,
                        caption_text: str, caption: list[_AlignmentToken]):
    heard = [token.key for token in draft]
    written = [token.key for token in caption]
    opcodes = SequenceMatcher(None, heard, written, autojunk=False).get_opcodes()
    for a, b, c, d, before, after in _caption_slots(heard, written, opcodes, first, last):
        if d - c != 1 or not caption[c].term or any(token.term for token in draft[a:b]):
            continue
        name = caption[c].term
        name_words = _tokens(name)
        observed = heard[a:b]
        if (_MEANING_WORDS.intersection([*observed, *name_words]) or not all(word.isalpha() for word in observed)
                or not any(token.term or token.key.isalpha() for token in draft[a - 2:a])
                or not any(token.term or token.key.isalpha() for token in draft[b:b + 2])):
            continue
        # 原句的冠词即使被字幕漏掉，也不属于需要替换的术语。
        edit_start = a
        if len(observed) > 1 and observed[0] in _ARTICLES and name_words[0] not in _ARTICLES:
            edit_start += 1
        left, right = draft[edit_start].start, draft[b - 1].end
        if not re.fullmatch(r"[a-zA-Z]+(?:[ -]+[a-zA-Z]+)*", text[left:right]):
            continue
        shown = caption_text[caption[c].start:caption[c].end]
        shown_words = _tokens(shown)
        observed = heard[edit_start:b]
        listed = ((heard[a - 1] in {"and", "or"} and draft[a - 2].term)
                  or (heard[b] in {"and", "or"} and draft[b + 1].term))
        # 单独使用的自然简称只有在明确的术语并列中才展开。
        if len(observed) < len(shown_words) and observed == shown_words[:len(observed)] and not listed:
            continue
        similarity = SequenceMatcher(None, "".join(observed), "".join(shown_words), autojunk=False).ratio()
        if len(name_words) == 1 and len(name_words[0]) <= 5:
            # 短词要有更强的拼写近似，或有较长的共同上下文和已知术语并列。
            strong_spelling = len(name_words[0]) == 5 and similarity >= 0.75
            if (b - a != 1 or heard[first:last].count(heard[a]) != 1
                    or heard[a] in _SHORT_FUNCTION_WORDS
                    or (not strong_spelling and (not listed or min(before, after) < 3))):
                continue
        else:
            # 留有相同的长词尾，且两边合计有充分的定位词时，允许名称前半听得更偏。
            shared_tail = (len(observed) > 1 and len(shown_words) > 1 and len(shown_words[-1]) >= 5
                           and observed[-1] == shown_words[-1])
            enough_context = before + after >= 7
            if similarity < (0.58 if shared_tail and enough_context else 0.60):
                continue
        plural = "".join(shown_words) == "".join(name_words) + "s" and observed[-1].endswith("s")
        yield left, right, name + "s" if plural else name, name, shown


def _author_edit(text: str, reference: list[str], authors: dict[str, str]) -> tuple[int, int, str] | None:
    heard = _SELF_INTRO.search(text)
    if not heard:
        return None
    heard_name = " ".join(_tokens(heard["name"]))
    if heard_name in authors:
        return None
    for match in _SELF_INTRO.finditer(" ".join(reference)):
        key = " ".join(_tokens(match["name"]))
        if (key in authors and match["after"].casefold() == heard["after"].casefold()
                and SequenceMatcher(None, heard_name, key).ratio() >= 0.50):
            start, end = heard.span("name")
            return start, end, authors[key]
    return None


def correct_terms(utterances, cues: list[Cue], *, automatic: bool, glossary: Glossary,
                  authors: tuple[str, ...] = ()):
    author_names = {" ".join(_tokens(name)): name for name in authors}
    texts = [utterance["text"] for utterance in utterances]
    words = [_tokens(text) for text in texts]
    alignments = []
    if cues and (glossary.expanded or glossary.custom):
        from .game_term_correction import _spelling_index

        spellings = _spelling_index(tuple(glossary.canonical_names) + tuple(glossary.custom))
        alignments = [_alignment_tokens(text, glossary, spellings) for text in texts]
    cue_index = 0
    corrections = []
    for index, utterance in enumerate(utterances):
        start, end = utterance["start_time"], utterance["end_time"]
        while cue_index < len(cues) and cues[cue_index].end < start - 1200:
            cue_index += 1
        reference = []
        aligned_cues = []
        for position in range(cue_index, len(cues)):
            cue = cues[position]
            if cue.start > end + 1200:
                break
            # 自动字幕的语气词可以紧贴术语，先从比对用的字幕词序列中略去。
            reference.extend(match.group() for match in _WORD.finditer(cue.text)
                             if not automatic or match.group().casefold() not in _CAPTION_HESITATIONS)
            aligned_cues.append(cue)
        if not reference or not words[index]:
            continue
        before = words[index - 1][-8:] if index else []
        after = words[index + 1][:8] if index + 1 < len(words) else []
        draft = before + words[index] + after
        caption = [word.casefold().replace("’", "'") for word in reference]
        opcodes = SequenceMatcher(None, draft, caption, autojunk=False).get_opcodes()
        locations = list(_WORD.finditer(texts[index]))
        edits = []
        if author_names and (author := _author_edit(texts[index], reference, author_names)):
            left, right, name = author
            edits.append(author)
            corrections.append({"start_time": start, "from": texts[index][left:right], "to": name})
        # 同一术语里的两处误听，中间仍可能保留几个正确的词。
        checks = []
        for previous, first, shared, second, following in zip(
            opcodes, opcodes[1:], opcodes[2:], opcodes[3:], opcodes[4:]
        ):
            if (first[0], shared[0], second[0]) == ("replace", "equal", "replace") and shared[2] - shared[1] >= 2:
                checks.append((previous, ("replace", first[1], second[2], first[3], second[4]),
                               following, shared[2] - shared[1]))
        checks.extend((*span, 0) for span in zip(opcodes, opcodes[1:], opcodes[2:]))
        for previous, op, following, inner_shared in checks:
            kind, a, b, c, d = op
            limit = 6 if inner_shared else 3
            if (kind != "replace" or not (1 <= b - a <= limit and 1 <= d - c <= limit)
                    or not len(before) <= a < b <= len(before) + len(locations)
                    or previous[0] != "equal" or previous[2] - previous[1] < 2
                    or following[0] != "equal" or following[2] - following[1] < 2):
                continue
            single = b - a == d - c == 1
            term = _known_caption_term(caption, c, d, glossary, min_words=2)
            term_details = {}
            full_term_match = False
            if term:
                name, caption_left, caption_right = term
                # 用两端共同对齐的词还原完整术语，并保护已识别出的其他有效术语。
                lead, tail = c - caption_left, caption_right - d
                first, last = a - len(before) - lead, b - len(before) + tail
                if 0 <= first < last <= len(locations) and lead <= c - previous[3] and tail <= following[4] - d:
                    old_name = texts[index][locations[first].start():locations[last - 1].end()]
                    old_term = glossary.term(old_name)
                    if old_term and old_term[0].casefold() != name.casefold():
                        continue
                    shared = lead + tail + inner_shared
                    # 仅在术语有共同词干且全称相近时放宽局部拼写要求。
                    similarity = SequenceMatcher(
                        None, "".join(draft[a - lead:b + tail]), "".join(caption[caption_left:caption_right])
                    ).ratio()
                    full_term_match = shared >= 1 and similarity >= (0.80 if shared == 1 else 0.75)
                    term_details = {"utterance": index, "term": name, "observed_term": old_name}
            if (inner_shared and not full_term_match) or _MEANING_WORDS.intersection(draft[a:b] + caption[c:d]):
                continue
            if single:
                if (not draft[a].isalpha() or not caption[c].isalpha()
                        or (not full_term_match and SequenceMatcher(None, draft[a], caption[c]).ratio() < 0.69)):
                    continue
                if automatic and not term and not _known_caption_term(caption, c, d, glossary):
                    continue
            else:
                # 合词或拆词仅用于已知专名，且两端仍由原句和字幕共同定位。
                heard, written = ("".join(tokens).replace("'", "") for tokens in (draft[a:b], caption[c:d]))
                if (not term or not heard.isalpha() or not written.isalpha()
                        or (not full_term_match and SequenceMatcher(None, heard, written).ratio() < 0.72)):
                    continue
            left = locations[a - len(before)].start()
            right = locations[b - len(before) - 1].end()
            if any(left < edit_end and edit_start < right for edit_start, edit_end, _ in edits):
                continue
            if not single and _tokens(texts[index][left:right]) != texts[index][left:right].lower().replace("’", "'").split():
                continue
            replacement = " ".join(reference[c:d])
            edits.append((left, right, replacement))
            corrections.append({"start_time": start, "from": texts[index][left:right], "to": replacement, **term_details})
        if alignments:
            earlier = alignments[index - 1][-8:] if index and start - utterances[index - 1]["end_time"] <= 1200 else []
            later = (alignments[index + 1][:8]
                     if index + 1 < len(alignments) and utterances[index + 1]["start_time"] - end <= 1200 else [])
            caption_text = _CAPTION_SOUND.sub(" ", " ".join(
                (". " if i and cue.start - aligned_cues[i - 1].end > 1200 else "") + cue.text
                for i, cue in enumerate(aligned_cues)
            ))
            caption_tokens = _alignment_tokens(caption_text, glossary, spellings)
            for left, right, replacement, name, shown in _caption_term_edits(
                texts[index], earlier + alignments[index] + later, len(earlier), len(earlier) + len(alignments[index]),
                caption_text, caption_tokens,
            ):
                if any(left < edit_end and edit_start < right for edit_start, edit_end, _ in edits):
                    continue
                observed = texts[index][left:right]
                edits.append((left, right, replacement))
                corrections.append({"start_time": start, "utterance": index, "from": observed, "to": replacement,
                                    "term": name, "observed_term": observed, "caption_term": shown})
        for left, right, new in sorted(edits, reverse=True):
            utterance["text"] = utterance["text"][:left] + new + utterance["text"][right:]
    return corrections


def apply_caption_corrections(path: Path, session: Path, glossary_id: str | None, custom: str) -> int:
    from ..glossary import select_glossary

    caption = session / CAPTION
    info = session / CAPTION_INFO
    if not caption.is_file() or not info.is_file():
        return 0
    try:
        kind = json.loads(info.read_text(encoding="utf-8")).get("kind")
        if kind not in {"manual", "automatic"}:
            return 0
        cues = read_cues(caption.read_text(encoding="utf-8-sig"), automatic=kind == "automatic")
        if not cues:
            return 0
        meta = json.loads((session / "metadata" / "ytdlp_info.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    result = json.loads(path.read_text(encoding="utf-8"))
    glossary = select_glossary(glossary_id, meta, custom)
    authors = tuple(dict.fromkeys(name.strip() for key in ("channel", "uploader")
                                  if isinstance(name := meta.get(key), str) and name.strip()))
    edits = correct_terms(result["result"]["utterances"], cues, automatic=kind == "automatic", glossary=glossary,
                          authors=authors)
    if edits:
        result["result"]["text"] = " ".join(row["text"] for row in result["result"]["utterances"])
        result["source_caption_corrections"] = edits
        _save(path, json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8"))
    return len(edits)
