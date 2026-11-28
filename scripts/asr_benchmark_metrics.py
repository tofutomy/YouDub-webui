"""ASR 评测的字幕读取、归一和词对齐。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from decimal import Decimal
import re
import statistics
import unicodedata

import numpy as np

from backend.app.adapters.asr_sentence_fixer import _apply_padding, _normalize
from backend.app.adapters.youtube_assets import (
    _CUE as _CAPTION_CUE,
    _INLINE as _CAPTION_INLINE,
    _TAG as _CAPTION_TAG,
    _time_ms as _caption_time,
    read_cues as _read_project_cues,
)

FORMATTED_NUMBER = re.compile(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b")
TAG = re.compile(r"<\|[^|<>]*\|>")
WORD = re.compile(r"\d+(?:\.\d+)?[a-z]*|[^\W\d_]+(?:'[^\W\d_]+)*", re.UNICODE)


def read_cues(text, *, automatic=False):
    if not automatic:
        return _read_project_cues(text)
    # YouTube 的第一行可能是用于定位的空白占位。
    text = re.sub(r"(?m)^[ \t]+$", "<c></c>", text.replace("\r\n", "\n"))
    blocks = re.split(r"\n\n+", text)
    previous_lines = set()
    previous_end = -1000
    for index, block in enumerate(blocks):
        lines = block.splitlines()
        timing_index = next((i for i, line in enumerate(lines[:2]) if _CAPTION_CUE.match(line.strip())), None)
        if timing_index is None:
            continue
        start, end = map(_caption_time, _CAPTION_CUE.match(lines[timing_index].strip()).groups())
        body = lines[timing_index + 1:]
        visible = [(i, " ".join(_CAPTION_TAG.sub("", line).casefold().split()))
                   for i, line in enumerate(body)]
        visible = [(i, clean) for i, clean in visible if clean]
        if start - previous_end <= 80 and not any(_CAPTION_INLINE.search(line) for line in body):
            kept = visible[:]
            while len(kept) > 1 and kept[0][1] in previous_lines:
                kept.pop(0)
            if len(kept) < len(visible):
                blocks[index] = "\n".join(lines[:timing_index + 1] + body[kept[0][0]:])
        previous_end = end
        previous_lines = {clean for _, clean in visible}
    return _read_project_cues("\n\n".join(blocks), automatic=True)


@dataclass(frozen=True)
class Unit:
    text: str
    start: int
    end: int


TOKEN = re.compile(r"\d+(?:\.\d+)?[a-z]*|[^\W\d_]+(?:'[^\W\d_]+)*|%|\$|£|€|(?<!\w)[+-](?=\d)", re.UNICODE)
DIGITS = dict(zip("zero one two three four five six seven eight nine".split(), range(10)))
TEENS = dict(zip("ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(10, 20)))
TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
ORDINALS = dict(zip("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split(),
                    "1st 2nd 3rd 4th 5th 6th 7th 8th 9th 10th 11th 12th".split()))
# 只收录评测语料中明确等值的拆写和常见缩约。
SPACING = {
    "lifeforce": "life force", "strongbox": "strong box", "allflame": "all flame",
    "endgame": "end game", "uberkey": "uber key", "hitbox": "hit box", "cooldown": "cool down",
    "bubblegum": "bubble gum", "deadeye": "dead eye", "voidcard": "void card",
    "halfway": "half way", "worthwhile": "worth while", "walkthrough": "walk through",
    "warpath": "war path", "unequip": "un equip", "autocast": "auto cast",
    "rowkeeper": "row keeper", "sweatshop": "sweat shop",
    "fourlink": "four link", "overinvest": "over invest", "eblade": "e blade",
    "doomslayer": "doom slayer", "hideout": "hide out", "downtime": "down time",
    "goddamn": "god damn", "lowkey": "low key", "bladefall": "blade fall",
    "thevault": "the vault", "avault": "a vault", "expectedand": "expected and",
    "newvaults": "new vaults", "superjuiced": "super juiced",
    "getum": "get um", "warrioring": "warrior ing",
    **{stem + "ignite": stem + " ignite" for stem in ("much", "and", "each", "the", "us", "some", "of", "to", "with")},
}
ACRONYMS = "ggg mtx pob poe aoe dps npc rng gpu gcp gcps fps vfx tft rpg arpg xp aoe ui pc afk hp es rf dd".split()
REPLACEMENTS: dict[tuple[str, ...], tuple[str, ...]] = {
    tuple(phrase.split()): (word,) for word, phrase in SPACING.items()
}
REPLACEMENTS.update({tuple(k): (k,) for k in ACRONYMS})
REPLACEMENTS.update({
    ("alright",): ("all", "right"), ("ok",): ("okay",), ("o", "k"): ("okay",),
    ("gonna",): ("going", "to"), ("wanna",): ("want", "to"), ("gotta",): ("got", "to"),
    ("kinda",): ("kind", "of"), ("sorta",): ("sort", "of"), ("cuz",): ("because",), ("coz",): ("because",),
    ("armour",): ("armor",), ("colour",): ("color",), ("colours",): ("colors",),
    ("centre",): ("center",), ("defence",): ("defense",), ("favour",): ("favor",),
    ("favourite",): ("favorite",), ("favourites",): ("favorites",), ("judgement",): ("judgment",),
    ("travelling",): ("traveling",), ("traveller",): ("traveler",),
    ("per", "cent"): ("percent",),
    ("umm",): ("um",), ("uhh",): ("uh",),
})
for spelling, expansion in {
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "can't": "can not", "cannot": "can not", "couldn't": "could not",
    "won't": "will not", "wouldn't": "would not", "shouldn't": "should not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "haven't": "have not", "hasn't": "has not", "hadn't": "had not",
    "i'm": "i am", "we're": "we are", "they're": "they are", "you're": "you are",
    "i've": "i have", "we've": "we have", "they've": "they have", "you've": "you have",
    "i'll": "i will", "we'll": "we will", "they'll": "they will", "you'll": "you will",
}.items():
    REPLACEMENTS[(spelling,)] = tuple(expansion.split())
    if "'" in spelling:
        REPLACEMENTS[tuple(spelling.split("'"))] = tuple(expansion.split())
for ambiguous in ("it's", "he's", "she's", "that's", "what's", "there's", "i'd", "you'd", "we'd",
                  "they'd", "he'd", "she'd", "let's", "who's", "here's", "where's"):
    REPLACEMENTS[tuple(ambiguous.split("'"))] = (ambiguous,)

QUANTITY = re.compile(r"(\d+(?:\.\d+)?)([a-z]+)$")
KEEP_SUFFIX = {"c", "d", "h", "m", "b", "s", "sec", "min", "ms", "x", "kg"}
CURRENCY = {"%": "percent", "$": "dollar", "£": "pound", "€": "euro", "-": "minus", "+": "plus"}
SCALE = {"billion": 1000000000, "million": 1000000, "thousand": 1000}


@dataclass(frozen=True)
class Word:
    text: str
    start: int
    end: int
    unit: int


def originals(units, lower, upper):
    output = []
    for i, u in enumerate(units):
        text = unicodedata.normalize("NFKC", TAG.sub("", u.text)).casefold().replace("’", "'")
        text = re.sub(r"(?<![\w])'cause\b", "because", text)
        text = FORMATTED_NUMBER.sub(lambda hit: hit[0].replace(",", ""), text)
        text = re.sub(r"(?<=\d)\s+\.\s*(?=\d)", ".", text)
        text = text.replace("&", " and ")
        words = TOKEN.findall(text)
        for k, token in enumerate(words):
            position = u.start + (u.end - u.start) * (k + 0.5) / len(words)
            if lower <= position <= upper:
                output.append(Word(CURRENCY.get(token, token), u.start, u.end, i))
    return output


def scaled(number, suffix):
    if suffix == "k":
        total = Decimal(number) * 1000
        formatted = format(total, "f")
        return (formatted.rstrip("0").rstrip(".") if "." in formatted else formatted,)
    return (number, suffix)


def close(parts):
    return all(a.unit == b.unit or b.start - a.end <= 500 for a,b in zip(parts, parts[1:]))


def small(tokens, start):
    if start == len(tokens):
        return None
    token = tokens[start]
    if token in TENS:
        step = start + 1
        if step < len(tokens) and tokens[step] in DIGITS and DIGITS[tokens[step]]:
            return TENS[token] + DIGITS[tokens[step]], step + 1
        return TENS[token], step
    if token in DIGITS:
        return DIGITS[token], start + 1
    if token in TEENS:
        return TEENS[token], start + 1
    return None


def hundred(tokens, at):
    if at + 1 < len(tokens) and (tokens[at] in DIGITS or tokens[at] == "a") and tokens[at+1] == "hundred":
        base = DIGITS.get(tokens[at], 1) * 100
        pos = at + 2
        skip_and = int(pos < len(tokens) and tokens[pos] == "and")
        tail = small(tokens, pos + skip_and)
        return (base + tail[0], tail[1]) if tail else (base, pos)
    return small(tokens, at)


def integer(tokens, start):
    if start >= len(tokens):
        return None
    item = hundred(tokens, start)
    if not item and start + 1 < len(tokens) and tokens[start] == "a" and tokens[start+1] in SCALE:
        item = (1, start+1)
    if not item:
        return None
    then = item[1]
    total = 0
    previous = 10**12
    while then < len(tokens) and tokens[then] in SCALE and SCALE[tokens[then]] < previous:
        previous = SCALE[tokens[then]]
        total += item[0] * previous
        then += 1
        skipped = int(then < len(tokens) and tokens[then] == "and")
        item = hundred(tokens, then + skipped)
        if not item:
            return total, then
        then = item[1]
    return total + item[0], then


def number(tokens, pos):
    if pos >= len(tokens):
        return None
    token = tokens[pos]
    if token.isdigit() or re.fullmatch(r"\d+\.\d+", token):
        value, end = token, pos + 1
    else:
        r = integer(tokens, pos)
        if r is None:
            return None
        value, end = str(r[0]), r[1]
        if end < len(tokens) and tokens[end] == "point":
            tail, ptr = [], end + 1
            while ptr < len(tokens) and tokens[ptr] in DIGITS:
                tail.append(str(DIGITS[tokens[ptr]]))
                ptr += 1
            if not tail:
                r = small(tokens, end + 1)
                if r:
                    tail = [str(r[0])]
                    ptr = r[1]
            if tail:
                value, end = value + "." + "".join(tail), ptr
        if tokens[end:end+3] == ["and", "a", "half"] and "." not in value:
            value, end = value + ".5", end + 3
    if end < len(tokens) and tokens[end] == "k":
        return scaled(value, "k"), end+1
    return (value,), end


def canonical(source):
    words = [w.text for w in source]
    out = []
    i = 0
    while i < len(words):
        w = source[i]
        seen = None
        for n in range(min(5, len(words)-i), 0, -1):
            k = tuple(words[i:i+n])
            if k in REPLACEMENTS and close(source[i:i+n]):
                seen = REPLACEMENTS[k], i+n
                break
        if not seen and w.text in ORDINALS and w.text != "second":
            seen = (ORDINALS[w.text],), i+1
        q = QUANTITY.fullmatch(w.text)
        if not seen and q and q[2] in KEEP_SUFFIX | {"k"}:
            seen = scaled(*q.groups()), i+1
        if not seen:
            last = i+1
            while last < min(len(words), i+18) and source[last].unit == w.unit:
                last += 1
            parsed = number(words[i:last], 0)
            if parsed:
                seen = parsed[0], i + parsed[1]
        if not seen:
            seen = (w.text,), i+1
        dest, end = seen
        last = source[end-1]
        out.extend(Word(v, w.start, max(w.end,last.end),w.unit) for v in dest)
        i = end
    return out


def match_split_digits(ref, hyp, alignment):
    exact = {j: i for i,j in alignment if i is not None and j is not None and ref[i].text == hyp[j].text}
    cursor = -1
    rewrites = []
    for i,j in alignment:
        if j is not None:
            cursor = j
        if i is None or (j is not None and j in exact):
            continue
        target = ref[i]
        number_text = target.text
        if not re.fullmatch(r"[1-9]\d{1,6}", number_text):
            continue
        length = len(number_text)
        candidates = []
        for k in range(max(0,cursor-4), min(len(hyp)-length+1,cursor+5)):
            if rewrites and k < rewrites[-1][1]:
                continue
            bits = hyp[k:k+length]
            if any(t.unit != bits[0].unit for t in bits) or "".join(t.text for t in bits) != number_text:
                continue
            if any(slot in exact for slot in range(k,k+length)):
                continue
            if bits[0].start > target.end+1200 or target.start > bits[-1].end+1200:
                continue
            candidates.append(k)
        if len(candidates) == 1:
            k = candidates[0]
            rewrites.append((k,k+length,replace(hyp[k],text=number_text)))
    for begin,end,value in reversed(rewrites):
        hyp[begin:end] = [value]
    return len(rewrites)


def align(reference, hypothesis):
    """计算精确词编辑路径，同代价时先对角、再删除。"""
    if not reference or not hypothesis:
        return [(i, None) for i in range(len(reference))] + [
            (None, j) for j in range(len(hypothesis))
        ]
    ids = {word: i for i, word in enumerate(dict.fromkeys(reference + hypothesis))}
    ref = [ids[w] for w in reference]
    hyp = np.array([ids[w] for w in hypothesis], dtype=np.int32)
    columns = np.arange(hyp.size + 1, dtype=np.int32)
    row = columns.copy()
    trace = np.empty((len(ref), hyp.size), dtype=np.uint8)
    candidates = np.empty(hyp.size + 1, dtype=np.int32)
    for i, symbol in enumerate(ref, 1):
        diagonal = row[:-1] + (hyp != symbol)
        delete = row[1:] + 1
        base = np.minimum(diagonal, delete)
        candidates[0] = i
        candidates[1:] = base - columns[1:]
        row = np.minimum.accumulate(candidates) + columns
        trace[i - 1] = np.where(row[1:] < base, 2, np.where(diagonal <= delete, 0, 1))

    i, j = len(ref), hyp.size
    path = []
    while i and j:
        direction = trace[i - 1, j - 1]
        if direction == 0:
            i -= 1
            j -= 1
            path.append((i, j))
        elif direction == 1:
            i -= 1
            path.append((i, None))
        else:
            j -= 1
            path.append((None, j))
    path.extend((k, None) for k in range(i - 1, -1, -1))
    path.extend((None, k) for k in range(j - 1, -1, -1))
    path.reverse()
    return path


def clock(ms: int) -> str:
    return f"{ms // 60000:02d}:{ms % 60000 / 1000:06.3f}"


def raw_words(units):
    words = []
    for i, unit in enumerate(units):
        text = unicodedata.normalize("NFKC", TAG.sub("", unit.text)).casefold()
        text = text.replace("’", "'").replace("&", " and ")
        text = FORMATTED_NUMBER.sub(lambda m: m[0].replace(",", ""), text)
        words.extend(Word(w, unit.start, unit.end, i) for w in WORD.findall(text))
    return words


def edit_counts(ref, hyp, pairs):
    return {
        "replacements": sum(i is not None and j is not None and ref[i].text != hyp[j].text for i, j in pairs),
        "deletions": sum(j is None for _, j in pairs),
        "insertions": sum(i is None for i, _ in pairs),
    }


def word_context(words, units):
    return "  │  ".join(units[i].text for i in dict.fromkeys(w.unit for w in words))


def detail_rows(ref, hyp, refs, uts, pairs, offset):
    rows = []
    block = []
    previous = None
    longest_loss = None
    loss = []

    def emit_loss():
        nonlocal longest_loss
        if loss and (longest_loss is None or len(loss) > longest_loss["words"]):
            longest_loss = {"words": len(loss), "start_ms": loss[0].start + offset,
                            "end_ms": loss[-1].end + offset,
                            "text": " ".join(w.text for w in loss)}
        loss.clear()

    def emit():
        left = [ref[i] for i, _ in block if i is not None]
        right = [hyp[j] for _, j in block if j is not None]
        anchor = left[0] if left else previous
        kind = "漏词" if not right else "多词" if not left else "替换或混合"
        edits = edit_counts(ref, hyp, block)
        tokens = {w.text for w in left + right}
        if any(re.fullmatch(r"\d+(?:\.\d+)?", w) for w in tokens) or "percent" in tokens:
            hint = "数字或单位"
        elif tokens & {"not", "never", "no", "without", "can", "could", "should", "must"}:
            hint = "否定或情态"
        else:
            hint = "词句或覆盖"
        rows.append({
            "type": kind, "hint": hint, **edits,
            "reference_ms": anchor.start + offset if anchor else None,
            "asr_ms": right[0].start + offset if right else None,
            "reference": " ".join(w.text for w in left),
            "asr": " ".join(w.text for w in right),
            "reference_context": word_context(left or ([anchor] if anchor else []), refs),
            "asr_context": word_context(right, uts),
        })
        block.clear()

    for i, j in pairs:
        if j is None:
            loss.append(ref[i])
        else:
            emit_loss()
        if i is not None and j is not None and ref[i].text == hyp[j].text:
            if block:
                emit()
            previous = ref[i]
        else:
            block.append((i, j))
    if block:
        emit()
    emit_loss()
    return rows, longest_loss


def compare_tokens(ref, hyp):
    return align([w.text for w in ref], [w.text for w in hyp])


def score_case(refs, utterances, offset):
    lower = refs[0].start
    upper = max(u.end for u in refs)
    # 粗时间戳只用于挑选重叠整段，防止按比例裁掉真实片头词。
    outputs = [u for u in utterances if u.end >= lower and u.start < upper]
    raw_ref, raw_hyp = raw_words(refs), raw_words(outputs)
    reference = canonical(originals(refs, 0, upper))
    # 归一化完整重叠段，保留越过字幕边界的词。
    hypothesis = canonical(originals(outputs, -float("inf"), float("inf")))
    if not raw_ref or not reference:
        raise ValueError("参考字幕没有可评分的词")
    raw_counts = edit_counts(raw_ref, raw_hyp, compare_tokens(raw_ref, raw_hyp))
    pairs = compare_tokens(reference, hypothesis)
    if match_split_digits(reference, hypothesis, pairs):
        pairs = compare_tokens(reference, hypothesis)
    counts = edit_counts(reference, hypothesis, pairs)
    details, loss = detail_rows(reference, hypothesis, refs, outputs, pairs, offset)
    return {
        "raw": {"reference_words": len(raw_ref), **raw_counts,
                "wer": sum(raw_counts.values()) / len(raw_ref)},
        "filtered": {"reference_words": len(reference), **counts,
                     "wer": sum(counts.values()) / len(reference)},
        "longest_deleted": loss, "edits": details,
        "outside_reference_segments": len(utterances) - len(outputs),
    }


def segment_metrics(raw, duration, minimum_reference):
    # 复用生产 ASR 修整，按切人声的前扩 80 ms、后扩 160 ms 口径估算。
    fixed = _apply_padding(_normalize(raw), duration, 100, 300)
    lengths = [
        max(0, min(duration, u["end_time"] + 160) - max(0, u["start_time"] - 80))
        for u in fixed
    ]
    return {
        "segments": len(raw), "reference_segments": len(lengths),
        "invalid_timestamps": sum(u["start_time"] < 0 or u["end_time"] <= u["start_time"]
                                  or u["end_time"] > duration + 1000 for u in raw),
        "median_reference_ms": statistics.median(lengths) if lengths else None,
        "short_reference_count": sum(ms < minimum_reference for ms in lengths),
        "long_reference_count": sum(ms >= 15000 for ms in lengths),
    }


def decimal_splits(refs, utterances, offset):
    found = []
    for a, b in zip(utterances, utterances[1:]):
        start = re.search(r"(\d+)\.$", a.text.strip())
        tail = re.match(r"\s*(\d+)(?=\W|[kK]|\Z)", b.text)
        if not start or not tail or b.start - a.end > 1500:
            continue
        number = start[1] + "." + tail[1]
        if any(r.start <= b.end + 1500 and r.end >= a.start - 1500
               and re.search(r"(?<!\d)" + re.escape(number) + r"(?!\d)", r.text) for r in refs):
            found.append({"time_ms": a.start + offset, "number": number,
                          "asr": a.text + " │ " + b.text})
    return found
