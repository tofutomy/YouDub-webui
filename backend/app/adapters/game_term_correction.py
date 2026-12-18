"""用带时间的字幕和游戏词条校正英文转录中的专名。"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from ..glossary import Glossary, _normalize, _phrase_pattern, select_glossary
from .youtube_assets import _CAPTION_SOUND, _MEANING_WORDS, _alignment_tokens, _caption_slots, _save, read_session_cues

_WORD = re.compile(r"[a-z0-9]+(?:['’][a-z]+)?", re.I)
_NAME_GAP = re.compile(r"[ \t:\-]*")
_NAME_LIMIT = 6
_MAX_MODEL_CASES = 24
_MAX_EXPANDED_MODEL_CASES = 32
_FUZZY_COMMON_PHRASES = frozenset({
    "going", "is going", "are going", "was going", "were going", "the passive tree",
})
_CONTEXT_WINDOW_MS = 40000
_CANDIDATE_WINDOW_MS = 15000
_MAX_SIMILAR_CANDIDATES = 3
_LEADING_WORDS = frozenset({"a", "an", "the", "on", "of"})
_ENGLISH_RUN = re.compile(r"[A-Za-z][A-Za-z0-9'’\-]*(?:[ \t]+[A-Za-z][A-Za-z0-9'’\-]*)*")
_COMMON_ENGLISH = frozenset({"boss", "bosses", "youtube", "twitch", "craft of exile", "path of exile", "es on block"})


def _words(text: str) -> tuple[str, ...]:
    return tuple(_normalize(match.group()) for match in _WORD.finditer(text))


def _contains(words: tuple[str, ...], phrase: tuple[str, ...]) -> bool:
    return bool(phrase) and any(words[i:i + len(phrase)] == phrase for i in range(len(words) - len(phrase) + 1))


def _compact(words: tuple[str, ...]) -> str:
    return "".join(words).replace("'", "")


@lru_cache(maxsize=12)
def _spelling_index(names: tuple[str, ...]) -> dict[str, str]:
    # 同一写法对应多个词条时，仅保留完整写法的直接查表结果。
    found = defaultdict(set)
    for name in names:
        words = _words(name)
        for spelling in (words, words[1:] if words[:1] == ("the",) else ()):
            key = _compact(spelling)
            if len(key) >= 6:
                found[key].add(name)
    return {key: next(iter(values)) for key, values in found.items() if len(values) == 1}


def _phrase_spans(text: str):
    locations = list(_WORD.finditer(text))
    words = tuple(_normalize(match.group()) for match in locations)
    for start, first in enumerate(locations):
        for end in range(start, min(len(words), start + _NAME_LIMIT)):
            last = locations[end]
            if end > start and not _NAME_GAP.fullmatch(text[locations[end - 1].end():last.start()]):
                break
            yield start, end + 1, first.start(), last.end(), words[start:end + 1]


def _term_spans(text: str, glossary: Glossary, spellings: dict[str, str]):
    """找词表里的完整名称、大小写和合词变体，优先完整的长词条。"""
    matches = []
    for start, end, left, right, words in _phrase_spans(text):
        compact = _compact(words)
        key = spellings.get(compact)
        if not key and words[-1].endswith("s"):
            key = spellings.get(compact[:-1])
        pair = glossary.term(" ".join(words)) or (glossary.term(key) if key else None)
        if pair:
            matches.append((start, end, left, right, pair))
    occupied = set()
    for start, end, left, right, pair in sorted(matches, key=lambda item: (item[2] - item[3], item[0])):
        indices = range(start, end)
        if occupied.isdisjoint(indices):
            occupied.update(indices)
            yield start, end, left, right, pair


def _sound_key(text: str) -> str:
    # 这里的近音键只用于收窄候选，最终仍需要字幕或原片资料提供佐证。
    text = text.replace("ph", "f").replace("ck", "k").replace("gh", "g").replace("wr", "r").replace("y", "i")
    return re.sub(r"(.)\1+", r"\1", re.sub(r"[aeiou]", "", text))


def _near_name(heard: tuple[str, ...], name: tuple[str, ...]) -> bool:
    left, right = ("".join(words).replace("'", "") for words in (heard, name))
    if (min(len(left), len(right)) < 5 or not left.isalpha() or not right.isalpha()
            or left in (right + "s", right + "es")):
        return False
    # 已经完整出现的词名及其复数不需要把邻近限定词吞进候选。
    if any(_contains(heard, (*name[:-1], name[-1] + ending)) for ending in ("", "s", "es")):
        return False
    similarity = SequenceMatcher(None, left, right, autojunk=False).ratio()
    if len(heard) > 1 and len(name) > 1 and heard[-1] in (name[-1], name[-1] + "s"):
        # 多词名称的末尾相同，还要确认前半段确实相近。
        left_prefix, right_prefix = ("".join(words[:-1]).replace("'", "") for words in (heard, name))
        keys = [_sound_key(prefix).replace("v", "b") for prefix in (left_prefix, right_prefix)]
        return (SequenceMatcher(None, left_prefix, right_prefix).ratio() >= 0.60 or similarity >= 0.86
                or (len(keys[0]) >= 2 and keys[0] == keys[1]))
    sound = _sound_key(left)
    return similarity >= 0.86 or (len(sound) >= 3 and sound == _sound_key(right) and similarity >= 0.62)


def _context_matches(words: tuple[str, ...], groups: list[list[str]]) -> list[str]:
    return [next((phrase for phrase in group if _contains(words, _words(phrase))), "") for group in groups]


def _aligned_captions(utterances: list[dict], cues, margin=0):
    first = 0
    for row in utterances:
        start, end = row["start_time"], row["end_time"]
        while first < len(cues) and cues[first].end < start - margin:
            first += 1
        relevant = []
        for index in range(first, len(cues)):
            if cues[index].start > end + margin:
                break
            if cues[index].end >= start - margin:
                relevant.append(cues[index].text)
        yield " ".join(relevant)


@lru_cache(maxsize=256)
def _written_acronym(alias: str):
    if not re.fullmatch(r"[A-Za-z]{2,4}", alias):
        return None
    letters = r"[ \t]*".join(alias.upper())
    return re.compile(r"(?<![A-Za-z0-9])" + letters + r"s?(?![A-Za-z0-9])")


def _has_neighboring_full_name(words: tuple[str, ...], start: int, end: int, canon: tuple[str, ...]) -> bool:
    # 简称已包含在全名中，或紧邻全名时，展开会产生重复词。
    left = max(0, start - len(canon))
    right = min(len(words), end + len(canon))
    return _contains(words[left:right], canon)


def _community_matches(glossary: Glossary, words: tuple[str, ...], caption: str):
    """只用同句语境或同时间字幕支持的叫法来自动展开简称。"""
    for alias, rule in glossary.community_aliases.items():
        term = glossary.term(rule["term"])
        if not term:
            continue
        canon = _words(term[0])
        acronym = _written_acronym(alias)
        from_caption = bool(acronym and acronym.search(caption))
        review_only = rule.get("review_only", False)
        variants = dict.fromkeys(_words(value) for value in [alias, *rule.get("variants", ())])
        for phrase in variants:
            for start in range(len(words) - len(phrase) + 1):
                end = start + len(phrase)
                if words[start:end] != phrase:
                    continue
                if _has_neighboring_full_name(words, start, end, canon):
                    continue
                left = _context_matches(words[:start], rule["context"])
                right = _context_matches(words[end:], rule["context"])
                context = [before or after for before, after in zip(left, right)]
                from_sentence = bool(context) and all(context)
                verified = not review_only and (from_caption or from_sentence)
                evidence = "同时间字幕中的缩写" if from_caption else " / ".join(filter(None, context))
                if verified or from_sentence or (review_only and len(phrase) > 1):
                    yield start, len(phrase), term[0], "社区叫法 / " + (evidence or "待核对"), verified


def _candidates(text: str, nearby: str, caption: str, source_names: list[tuple[str, str]], glossary: Glossary,
                spellings: dict[str, str], title_words: set[str], alias_caption: str):
    locations = list(_WORD.finditer(text))
    words = tuple(_normalize(match.group()) for match in locations)
    matches = defaultdict(dict)

    def add(index: int, width: int, name: str, evidence: str, confirmed: bool, ask_model: bool) -> None:
        span = locations[index:index + width]
        if any(not text[left.end():right.start()].isspace() for left, right in zip(span, span[1:])):
            return
        start, end = locations[index].start(), locations[index + width - 1].end()
        previous = matches[start, end].get(name)
        if previous is None or (confirmed, ask_model) > previous[:2]:
            matches[start, end][name] = (confirmed, ask_model, evidence)

    nearby_words, caption_words = _words(nearby), _words(caption)
    for start, width, name, evidence, verified in _community_matches(glossary, words, alias_caption):
        add(start, width, name, evidence, verified, False)
    for start, end, left, right, (name, _) in _term_spans(text, glossary, spellings):
        spoken_name = words[start:end]
        regular_name = _words(name)
        if spoken_name == regular_name or _compact(spoken_name) != _compact(regular_name):
            continue
        in_caption = _contains(caption_words, regular_name)
        in_title = len(regular_name) > 1 and len(regular_name[0]) >= 6 and regular_name[0] in title_words
        verified = in_caption or in_title
        detail = "同时间字幕" if in_caption else "原片标题" if in_title else "词名分词变体"
        add(start, end - start, name, detail, verified, True)

    for name, rule in glossary.speech_corrections.items():
        term = glossary.term(name)
        if term is None:
            continue
        canon = _words(term[0])
        groups = rule["context"]
        evidence = _context_matches(words, groups)
        caption_agrees = _contains(caption_words, _words(name))
        nearby_evidence = [phrase for phrase in _context_matches(nearby_words, groups) if phrase]
        caption_variant = any(_contains(caption_words, _words(variant))
                              for variant in rule.get("caption_variants", ()))
        caption_context = caption_variant and bool(groups) and len(nearby_evidence) == len(groups)
        confirmed = caption_agrees or caption_context or (bool(groups) and all(evidence))
        for variant in rule["variants"]:
            phrase = _words(variant)
            for index in range(len(words) - len(phrase) + 1):
                if words[index:index + len(phrase)] != phrase:
                    continue
                if _has_neighboring_full_name(words, index, index + len(phrase), canon):
                    continue
                if confirmed or nearby_evidence or len(phrase) > 1:
                    if caption_agrees or caption_context:
                        reason = "同时间字幕" if caption_agrees else "同时间字幕与邻句技能"
                    else:
                        reason = " / ".join(filter(None, evidence) if confirmed else nearby_evidence)
                    add(index, len(phrase), term[0], reason or "已知转录变体", confirmed, bool(nearby_evidence))

    # 用同时间字幕或作者资料中实际提到的词条检索相似片段。
    # 这些候选只提供给模型核对，已有明确词条的片段直接保留。
    supported = {name: "原片标题或简介" for name, _ in source_names}
    supported.update({name: "同时间字幕" for name, _ in glossary.matching_terms(caption)[:12]})
    for name, reason in supported.items():
        name_words = _words(name)
        if not name_words or len(name_words) > 5 or _contains(words, name_words):
            continue
        for width in range(max(1, len(name_words) - 1), len(name_words) + 2):
            for index in range(len(words) - width + 1):
                phrase = words[index:index + width]
                if not _near_name(phrase, name_words) or glossary.term(" ".join(phrase)):
                    continue
                add(index, width, name, reason, False, True)
    return matches



def _similar_spelling(words: tuple[str, ...]) -> str:
    spelling = _compact(words)
    if spelling.startswith("x"):
        spelling = "z" + spelling[1:]
    if spelling.endswith("z"):
        spelling = spelling[:-1] + "s"
    return spelling


def _similar_sound(spelling: str) -> str:
    sound = _sound_key(spelling)
    return "f" + sound[1:] if sound.startswith("v") else sound


@lru_cache(maxsize=12)
def _similar_name_index(names: tuple[str, ...]):
    # 单独收录所有格和首词，分别处理简称和同一段里指回全名的说法。
    by_form = defaultdict(set)
    name_words = {_words(name) for name in names}
    for name in names:
        words = _words(name)
        if not words or len(words) > _NAME_LIMIT:
            continue
        forms = [(words, "full")]
        # 没有同名普通版时，仿品口头简称也可召回完整词条，仍须由模型核对。
        if len(words) > 2 and words[0] == "replica" and words[1:] not in name_words:
            forms.append((words[1:], "variant"))
        if len(words) > 1:
            forms.append((words[:1], "owner" if words[0].endswith("'s") else "reference"))
        for part, kind in forms:
            spelling = _similar_spelling(part)
            if len(spelling) < (4 if kind == "owner" else 5) or not spelling.isalpha():
                continue
            form = (name, part, spelling, kind)
            by_form["prefix", spelling[:2]].add(form)
            sound = _similar_sound(spelling)
            if len(sound) >= 3:
                by_form["sound", sound].add(form)
            if kind in {"full", "variant"} and len(part) > 1 and len(part[-1]) >= 4:
                by_form["tail", part[-1]].add(form)
    return by_form


def _candidate_context(utterances, index):
    row = utterances[index]
    return [
        other for other in range(max(0, index - 2), min(len(utterances), index + 3))
        if (utterances[other]["end_time"] >= row["start_time"] - _CANDIDATE_WINDOW_MS
            and utterances[other]["start_time"] <= row["end_time"] + _CANDIDATE_WINDOW_MS)
    ]


def _similar_candidates(text, protected, name_index, local_names, *, caption_spans=None):
    for _, _, left, right, words in _phrase_spans(text):
        if " ".join(words) in _FUZZY_COMMON_PHRASES:
            continue
        if caption_spans is not None and (left, right) not in caption_spans:
            continue
        if any(left < end and start < right for start, end in protected):
            continue
        spelling = _similar_spelling(words)
        if len(spelling) < 5 or not spelling.isalpha() or (len(words) > 1 and words[-1] in _LEADING_WORDS):
            continue
        sound = _similar_sound(spelling)
        forms = name_index.get(("prefix", spelling[:2]), set()) | name_index.get(("sound", sound), set())
        if len(words) > 1:
            forms |= name_index.get(("tail", words[-1]), set())
        scores = {}
        for name, part, canonical, kind in forms:
            if caption_spans is not None and kind not in {"full", "variant"}:
                continue
            if abs(len(words) - len(part)) > 1 or abs(len(spelling) - len(canonical)) > 4:
                continue
            nearby = name in local_names
            if kind == "reference" and not nearby:
                continue
            if words == part and kind != "variant":
                continue
            joined_name = kind in {"full", "variant"} and len(words) == 1 and len(part) > 1
            # 单词误听成多词全名，只有字幕能定位到明确分歧时才加入待核对候选。
            if joined_name and (caption_spans is None or not _near_name(words, part)):
                continue
            if kind == "owner" and words == (part[0][:-2],):
                continue
            ratio = SequenceMatcher(None, spelling, canonical, autojunk=False).ratio()
            same_sound = len(sound) >= 3 and sound == _similar_sound(canonical)
            if ratio < 0.86 and not (same_sound and ratio >= 2 / 3) and not (
                len(words) > 1 and len(part) > 1 and ratio >= 0.74 and _near_name(words, part)
            ):
                continue
            sound_floor = 0.96 if same_sound and len(sound) >= 5 else 0
            # 保留多词名称的完整证据，防止其中一个普通词的近音候选抢占片段。
            shared_tail = len(words) > 1 and len(part) > 1 and words[-1] == part[-1]
            score = max(sound_floor, min(0.99, ratio + 0.09 * same_sound)) + 0.12 * nearby + 0.15 * shared_tail
            scores[name] = max(scores.get(name, 0), score)
        if scores:
            yield (left, right), scores


def _caption_disagreements(text, caption, glossary, spellings):
    caption = _CAPTION_SOUND.sub(" ", caption)
    draft = _alignment_tokens(text, glossary, spellings)
    reference = _alignment_tokens(caption, glossary, spellings)
    heard, written = [token.key for token in draft], [token.key for token in reference]
    alignment = SequenceMatcher(None, heard, written, autojunk=False).get_opcodes()
    matches = [(draft[a].start, draft[b - 1].end) for tag, a, b, _, _ in alignment if tag == "equal" and b - a >= 2]
    disagreements = {}
    for a, b, c, d, _, _ in _caption_slots(heard, written, alignment, 0, len(draft)):
        if (any(token.term or not token.key.isalpha() for token in draft[a:b])
                or _MEANING_WORDS.intersection(heard[a:b] + written[c:d])):
            continue
        disagreements[draft[a].start, draft[b - 1].end] = caption[reference[c].start:reference[d - 1].end]
    return disagreements, matches


def _group_review_requests(requests):
    groups = {}
    for case, supported in requests:
        key = (_words(case["from"]), tuple(sorted(_normalize(item["term"]) for item in case["candidates"])))
        groups.setdefault(key, []).append((case, supported))

    ordered = list(groups.values())
    selected = ordered[:_MAX_MODEL_CASES]
    supported_overflow = (members for members in ordered[_MAX_MODEL_CASES:]
                          if any(supported for _, supported in members))
    selected.extend(list(supported_overflow)[:max(0, _MAX_EXPANDED_MODEL_CASES - _MAX_MODEL_CASES)])
    requests, covered = [], {}
    for members in selected:
        head = members[0][0]
        contexts = list(dict.fromkeys((case["context"], case["caption"]) for case, _ in members))
        used = contexts[:2]
        request = dict(head)
        if len(used) > 1:
            context, caption = used[1]
            request["other_contexts"] = [{"context": context, "caption": caption}]
        requests.append(request)
        covered[head["id"]] = [
            case for case, _ in members if (case["context"], case["caption"]) in used
        ]
    return requests, covered


def correct_game_terms(utterances: list[dict], glossary: Glossary, *, cues=(), source_text: str = "",
                       title: str = "", resolve: Callable[[list[dict]], dict[int, int]] | None = None):
    """仅修改能够定位到原句的词名，并保留其余候选供核对。"""
    texts = [row["text"] for row in utterances]
    source_names = glossary.matching_terms((title + "\n" + source_text)[:8000])[:24]
    names = tuple(glossary.canonical_names) + tuple(glossary.custom)
    spellings = _spelling_index(names)
    title_words = set(_words(title))
    confirmed, pending, requested, fallback = [], [], [], []
    aliases = _aligned_captions(utterances, cues, 300) if glossary.community_aliases else ("" for _ in utterances)
    captions = list(_aligned_captions(utterances, cues, 800))
    matches_by_row = [
        _candidates(text, " ".join(texts[max(0, index - 1):index + 2]), caption,
                    source_names, glossary, spellings, title_words, alias_caption)
        for index, (text, caption, alias_caption) in enumerate(zip(texts, captions, aliases))
    ]
    name_index = _similar_name_index(tuple(dict.fromkeys(
        pair[0] for pair in [*glossary.canonical_names.values(), *glossary.custom.values()]
    ))) if resolve or cues else {}
    for index, (row, caption, matches) in enumerate(zip(utterances, captions, matches_by_row)):
        start, end = row["start_time"], row["end_time"]
        text = texts[index]
        context = " ".join(texts[max(0, index - 1):index + 2])
        similarities, deferred, differences = {}, {}, {}
        local_names = set()
        window = context
        if name_index:
            neighbors = _candidate_context(utterances, index)
            # 邻句里出现的全名或已登记简称可用于召回指代，证据仍由模型核对。
            local_names = {
                name for neighbor in neighbors if neighbor != index
                for name, _ in glossary.matching_terms(texts[neighbor])
            }
            for neighbor in neighbors:
                if neighbor != index:
                    local_names.update(name for entries in matches_by_row[neighbor].values() for name in entries)
            protected = [(left, right) for _, _, left, right, _ in _term_spans(text, glossary, spellings)]
            protected.extend(span for span, entries in matches.items() if any(item[0] for item in entries.values()))
            if caption:
                differences, agreed = _caption_disagreements(text, caption, glossary, spellings)
                if differences:
                    deferred = dict(_similar_candidates(text, protected, name_index, local_names, caption_spans=differences))
                    if deferred:
                        protected.extend(agreed)
                        protected.extend(deferred)
            if resolve:
                similarities = dict(_similar_candidates(text, protected, name_index, local_names))
            window = " ".join(texts[neighbor] for neighbor in neighbors)
        for left, right in dict.fromkeys([*matches, *deferred, *similarities]):
            entries = matches.get((left, right), {})
            record = {"utterance": index, "start_time": start, "end_time": end, "from": text[left:right]}
            ordered_entries = sorted(entries.items(), key=lambda item: (
                not item[1][0], item[1][2] != "同时间字幕", not item[1][1],
                item[1][2] in {"词名分词变体", "原片标题或简介"},
            ))
            candidates = [{"term": name, "evidence": entry[2]} for name, entry in ordered_entries]
            proven = [candidate for candidate in candidates if entries[candidate["term"]][0]]
            if len(proven) == 1:
                confirmed.append((left, right, record, proven[0]))
                continue
            if any(entry[1] for entry in entries.values()):
                case = {"id": len(pending), **record, "candidates": candidates}
                pending.append((left, right, record, case))
                supported = any(entry[1] and entry[2] not in {"词名分词变体", "原片标题或简介"}
                                for entry in entries.values())
                requested.append(({**case, "context": context[:1100], "caption": caption[:600]}, supported))
                continue
            if scores := deferred.get((left, right)):
                options = sorted(scores, key=lambda name: (-scores[name], name))[:_MAX_SIMILAR_CANDIDATES]
                case = {"id": len(pending), **record, "review_at": "translation", "start_char": left,
                        "end_char": right, "context": window[:1100], "caption": caption[:600],
                        "caption_difference": differences[left, right], "candidates": [
                            {"term": name, "zh": glossary.term(name)[1], "evidence": "原字幕对齐分歧与词表近音"}
                            for name in options
                        ]}
                pending.append((left, right, record, case))
                continue
            scores = similarities.get((left, right), {})
            ranked = {candidate["term"]: (1.02, candidate) for candidate in candidates}
            for name, score in scores.items():
                if name not in ranked:
                    ranked[name] = (score, {"term": name, "evidence": "词表相似名称"})
            options = sorted(ranked.values(), key=lambda item: (-item[0], item[1]["term"]))[:_MAX_SIMILAR_CANDIDATES]
            if resolve and options:
                supported = any(option[1]["term"] in local_names for option in options)
                fallback.append((options[0][0], left, right, record, options, window, caption, supported))
            elif candidates:
                case = {"id": len(pending), **record, "candidates": candidates}
                pending.append((left, right, record, case))
    if fallback:
        occupied = defaultdict(list)
        for left, right, record, case in pending:
            occupied[record["utterance"]].append((left, right))
        # 已有候选优先。模糊候选控量，重叠片段只提交证据最强的一处。
        for _, left, right, record, options, window, caption, supported in sorted(
            fallback, key=lambda item: (-item[0], item[2] - item[1]),
        ):
            spans = occupied[record["utterance"]]
            if any(left < end and start < right for start, end in spans):
                continue
            spans.append((left, right))
            case = {"id": len(pending), **record, "candidates": [candidate for _, candidate in options]}
            pending.append((left, right, record, case))
            requested.append(({**case, "context": window[:1100], "caption": caption[:600]}, supported))
    groups, covered = _group_review_requests(requested)
    choices = resolve(groups) if resolve and groups else {}
    resolved, requested_ids = {}, set()
    for group in groups:
        choice = choices.get(group["id"])
        for case in covered[group["id"]]:
            requested_ids.add(case["id"])
            if type(choice) is int and 0 <= choice < len(group["candidates"]):
                term = group["candidates"][choice]["term"]
                resolved[case["id"]] = next(i for i, candidate in enumerate(case["candidates"])
                                            if candidate["term"] == term)
    review_ids = set()
    for left, right, record, case in pending:
        choice = resolved.get(case["id"])
        if case["id"] in requested_ids and type(choice) is int and 0 <= choice < len(case["candidates"]):
            candidate = case["candidates"][choice]
            confirmed.append((left, right, record, {**candidate, "evidence": candidate["evidence"] + " / 模型核对"}))
        elif case["id"] in requested_ids or case.get("review_at") == "translation" or any(
            candidate["evidence"] != "词表相似名称" for candidate in case["candidates"]
        ):
            review_ids.add(case["id"])

    # 相交时优先处理有明确依据的完整片段，最后按字符位置倒序替换。
    edits = defaultdict(list)
    for left, right, record, candidate in sorted(
        confirmed, key=lambda item: ("模型核对" in item[3]["evidence"], item[0] - item[1], item[0]),
    ):
        row_edits = edits[record["utterance"]]
        if any(left < end and start < right for start, end, _ in row_edits):
            continue
        row_edits.append((left, right, {**record, **candidate, "to": candidate["term"]}))
    for index, row_edits in edits.items():
        for left, right, record in sorted(row_edits, reverse=True):
            utterances[index]["text"] = utterances[index]["text"][:left] + record["to"] + utterances[index]["text"][right:]

    corrections = [record for index in sorted(edits) for _, _, record in sorted(edits[index])]
    review = [case for left, right, _, case in pending if case["id"] in review_ids and not any(
        left < end and start < right for start, end, _ in edits.get(case["utterance"], ())
    )]
    for case in review:
        if case.get("review_at") == "translation":
            # 同句中更早的自动修正可能改变后续候选的字符位置。
            offset = sum(len(edit["to"]) - (end - start) for start, end, edit in edits.get(case["utterance"], ())
                         if end <= case["start_char"])
            case["start_char"] += offset
            case["end_char"] += offset
    return corrections, review


def apply_game_term_corrections(path: Path, session: Path, glossary_id: str | None, custom: str, *,
                                title: str = "", use_captions: bool = True, resolve=None) -> tuple[int, int]:
    meta = {}
    for filename in ("ytdlp_info.json", "local_info.json"):
        try:
            meta = json.loads((session / "metadata" / filename).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(meta, dict):
            break
        meta = {}
    if not meta.get("title"):
        meta["title"] = title
    glossary = select_glossary(glossary_id, meta, custom)
    if not glossary.expanded and not glossary.custom:
        return 0, 0

    cues = read_session_cues(session) if use_captions else []
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["result"]["utterances"]
    corrections, review = correct_game_terms(
        rows, glossary, cues=cues, source_text=meta.get("description") or "", title=meta.get("title") or "",
        resolve=resolve,
    )
    if corrections or review or "game_term_corrections" in data or "game_term_review" in data:
        # 分句缓存已经包含已校正名称时，新一轮匹配无法重建旧拼法记录。
        recorded = data.get("game_term_corrections", [])
        names = confirmed_terms({"game_term_corrections": recorded}, [row["text"] for row in rows], glossary)
        retained = [
            record for record in recorded
            if any(pair[0] == record["term"] for pair in names.get(record.get("utterance"), ()))
            and rows[record["utterance"]]["start_time"] == record["start_time"]
        ]
        data["result"]["text"] = " ".join(row["text"] for row in rows)
        data["game_term_corrections"] = retained + corrections
        data["game_term_review"] = review
        _save(path, json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))
    return len(corrections), len(review)


def translation_term_review_cases(data: dict, glossary: Glossary) -> list[dict]:
    utterances = data["result"]["utterances"]
    cases = []
    occupied = defaultdict(list)
    for record in data.get("game_term_review", ()):
        if record.get("review_at") != "translation":
            continue
        index, left, right = (record.get(key) for key in ("utterance", "start_char", "end_char"))
        if not all(type(value) is int for value in (index, left, right)) or not 0 <= index < len(utterances):
            continue
        row = utterances[index]
        text = row["text"]
        if (not 0 <= left < right <= len(text) or text[left:right] != record.get("from")
                or row["start_time"] != record.get("start_time") or row["end_time"] != record.get("end_time")
                or any(left < previous_end and previous_start < right for previous_start, previous_end in occupied[index])):
            continue
        candidates = []
        for entry in record.get("candidates", ()):
            pair = glossary.term(entry.get("term", ""))
            if pair and not any(candidate["term"] == pair[0] for candidate in candidates):
                candidates.append({**entry, "term": pair[0], "zh": pair[1]})
        if candidates:
            cases.append({**record, "id": len(cases), "sentence": text, "candidates": candidates[:_MAX_SIMILAR_CANDIDATES]})
            occupied[index].append((left, right))
    return cases


def apply_translation_term_review(utterances, cases, choices):
    """将通过复核的术语应用到本次翻译输入，保留原转录和判断记录。"""
    report, corrections, edits = [], [], defaultdict(list)
    for case in cases:
        case_id = case["id"]
        entry = {key: case[key] for key in ("id", "utterance", "start_time", "end_time", "from",
                                           "caption_difference", "candidates")}
        choice = choices.get(case_id)
        if choice is None:
            report.append({**entry, "status": "unresolved" if case_id in choices else "unavailable"})
            continue
        number, reason = choice
        candidate = case["candidates"][number]
        term = candidate["term"]
        report.append({**entry, "status": "accepted", "term": term, "zh": candidate["zh"], "reason": reason})
        index = case["utterance"]
        edits[index].append((case["start_char"], case["end_char"], term))
        corrections.append({"utterance": index, "from": case["from"], "to": term, "term": term})
    for index, replacements in edits.items():
        text = utterances[index]["text"]
        for left, right, term in sorted(replacements, reverse=True):
            text = text[:left] + term + text[right:]
        utterances[index]["text"] = text
    return report, corrections


def confirmed_terms(data: dict, texts: list[str], glossary: Glossary) -> dict[int, list[tuple[str, str]]]:
    result = defaultdict(list)
    for field in ("source_caption_corrections", "game_term_corrections"):
        for record in data.get(field, ()):
            index = record.get("utterance")
            pair = glossary.term(record.get("term", ""))
            if pair and type(index) is int and 0 <= index < len(texts):
                name = _normalize(pair[0])
                applied = _normalize(record.get("to") or "")
                if field == "source_caption_corrections" and record.get("caption_term") and applied == name + "s":
                    # 字幕核实的复数保留在英文原句中，翻译仍使用词表的规范词条。
                    name = applied
                if _phrase_pattern(name, False).search(_normalize(texts[index])) and pair not in result[index]:
                    result[index].append(pair)
    return dict(result)


def confirmed_spellings(data: dict, confirmed: dict[int, list[tuple[str, str]]], early_corrections=()):
    """同一句中经过证实的旧拼法，可用于纠正翻译模型沿用的误听词。"""
    result = defaultdict(lambda: defaultdict(set))
    early = defaultdict(set)
    for item in early_corrections:
        early[_words(item.wrong)].add(_words(item.correct))
    for field in ("source_caption_corrections", "game_term_corrections"):
        for record in data.get(field, ()):
            index = record.get("utterance")
            name = record.get("term")
            pair = next((pair for pair in confirmed.get(index, ()) if pair[0] == name), None)
            if not pair:
                continue
            heard = _words(record.get("observed_term") or record.get("from", ""))
            # 通过原字幕和并列语境确认过的短误听，只在原句的译文中用于校对。
            aligned = field == "source_caption_corrections" and record.get("caption_term")
            if heard and (aligned or len(heard) >= 2 or len(heard[0]) >= 6):
                result[index][pair].add(heard)
                if len(heard) >= 3 and heard[0] in _LEADING_WORDS:
                    result[index][pair].add(heard[1:])
                result[index][pair].update(spelling for spelling in early[heard] if len(spelling) >= 2)
    # 同句的旧拼法同时指向两个已确认词名时，交给译文核对。
    for aliases in result.values():
        counts = Counter(spelling for values in aliases.values() for spelling in values)
        for pair, spellings in aliases.items():
            aliases[pair] = {spelling for spelling in spellings if counts[spelling] == 1}
    return result


def _supports_term(source: str, name: str) -> bool:
    """用同句的英文佐证模型留下的英文名称。"""
    words = _words(name)
    if words[:1] == ("the",):
        words = words[1:]
    expected = _compact(words)
    for _, _, _, _, heard in _phrase_spans(source):
        if abs(len(heard) - len(words)) > 1:
            continue
        compact = _compact(heard)
        if compact in (expected, expected + "s"):
            return True
        # 单词近音必须保留开头或是同音，多词名称再检查完整词尾。
        if heard[-1] == words[-1] + "s":
            heard = (*heard[:-1], words[-1])
        if _near_name(heard, words):
            return True
    return False


def _supports_caption_prefix(source: str, caption: str, name: str) -> bool:
    # 完整英文名已在译文出现时，用字幕中的长简称和转录近音核实它。
    words = _words(name)
    if len(words) < 2 or len(words[0]) < 9 or words[0] not in _words(caption):
        return False
    return any(len(heard) <= 2 and SequenceMatcher(None, _compact(heard), words[0]).ratio() >= 0.82
               for _, _, _, _, heard in _phrase_spans(source))


def _repair_split_name(translated: str, english: str, chinese: str):
    # 中英文混写的全名已经明确包含中文类型时，只补齐词名的英文部分。
    words = _words(english)
    if len(words) < 2 or len(words[0]) < 6:
        return translated, None
    for size in range(min(4, len(chinese) - 1), 1, -1):
        expression = r"(?<![A-Za-z0-9])" + re.escape(words[0]) + r"[ \t]*" + re.escape(chinese[-size:])
        match = re.search(expression, translated, flags=re.I)
        if match:
            return translated[:match.start()] + chinese + translated[match.end():], match.group()
    return translated, None


def _recent_possessive_name(short: str, caption: str, previous: dict[tuple[str, str], int], start: int):
    """用刚证实的全名匹配后续字幕里保留所有格的简称。"""
    word = _normalize(short)
    if len(word) < 6 or not word.isascii() or not word.isalpha():
        return None
    possessive = word + "'s"
    if possessive not in _words(caption):
        return None
    matches = [
        pair for pair, last in previous.items()
        if 0 <= start - last <= _CONTEXT_WINDOW_MS and _words(pair[0])[:1] == (possessive,)
        and len(_words(pair[0])) > 1
    ]
    return matches[0] if len(matches) == 1 else None


def _restore_confirmed_variant(translated: str, pair: tuple[str, str], glossary: Glossary,
                               source_pairs: set[tuple[str, str]]):
    name, chinese = pair
    for variant in sorted(glossary.translation_variants.get(name, ()), key=len, reverse=True):
        if variant == chinese:
            continue
        pattern = r"(?<![A-Za-z0-9])" + re.escape(variant) + r"(?![A-Za-z0-9])"
        matches = list(re.finditer(pattern, translated, flags=re.I))
        if len(matches) != 1:
            continue
        # 译文只留下通用名时，确保同句没有另一条带相同词尾或未加修饰的独立术语。
        if chinese.endswith(variant) and (
            any(other != pair and other[1].endswith(variant) for other in source_pairs)
            or any(label != chinese and len(label) > len(variant) and label.endswith(variant) and label in translated
                   for _, label in glossary.canonical_names.values())
        ):
            continue
        match = matches[0]
        return translated[:match.start()] + chinese + translated[match.end():], match.group()
    return translated, None


def _partial_english_name(text: str, left: int, right: int) -> bool:
    if " " in text[left:right]:
        return False
    # 英文输出的相邻大写词可能属于同一个尚未收录的全名。
    return bool(re.search(r"[A-Z][A-Za-z'’]+[ \t]+$", text[:left])
                or re.match(r"[ \t]+[A-Z][A-Za-z'’]+", text[right:]))


@lru_cache(maxsize=12)
def _name_suffixes(names: tuple[str, ...]) -> dict[str, list[str]]:
    tails = defaultdict(list)
    for name in names:
        words = _words(name)
        if len(words) > 1 and len(words[-1]) >= 4:
            tails[words[-1]].append(name)
    return dict(tails)


def _residual_candidates(english: str, suffixes: dict[str, list[str]], glossary: Glossary) -> list[str]:
    words = _words(english)
    names = suffixes.get(words[-1], ())
    options = []
    for name in names:
        full = _words(name)
        if (len(full) > len(words) >= 2 and full[-len(words):] == words) or _near_name(words, full):
            pair = glossary.term(name)
            if pair:
                options.append(pair[0])
    return options[:3]


def _pre_corrected_pairs(source: str, pre_corrections, glossary: Glossary, spellings: dict[str, str]) -> set[tuple[str, str]]:
    """根据当前句命中的预处理 ASR 纠错结果，推导对应的词库标准条目作为译文核对证据。"""
    if not pre_corrections:
        return set()
    sample = _normalize(source)
    if not sample:
        return set()
    ordered = sorted(pre_corrections, key=lambda item: len(_normalize(item.wrong)), reverse=True)
    replaced = sample
    extra: list[str] = []
    for item in ordered:
        wrong = _normalize(item.wrong)
        correct = item.correct.strip()
        correct_key = _normalize(correct)
        if not wrong or not correct_key or wrong == correct_key:
            continue
        pattern = _phrase_pattern(wrong, False)
        if pattern.search(sample):
            replaced = pattern.sub(lambda _: correct_key, replaced)
            extra.append(correct)
    if not extra:
        return set()
    pairs = {pair for _, _, _, _, pair in _term_spans(replaced, glossary, spellings)}
    for text in extra:
        if pair := glossary.term(text):
            pairs.add(pair)
        for _, _, _, _, pair in _term_spans(text, glossary, spellings):
            pairs.add(pair)
    return pairs


def reconcile_game_term_translations(utterances: list[dict], texts: list[str], translations: list[str],
                                     glossary: Glossary, confirmed: dict[int, list[tuple[str, str]]], hotwords=(),
                                     *, observed=None, cues=(), pre_corrections=(), candidate_review=()):
    """检查整份译文，修补能从同句验证的专名并记录存疑项。"""
    if not glossary.expanded and not glossary.custom:
        return {}
    names = tuple(glossary.canonical_names) + tuple(glossary.custom)
    spellings = _spelling_index(names)
    suffixes = _name_suffixes(names)
    conflicting = defaultdict(set)
    for word in hotwords:
        pair = glossary.term(word.src)
        if pair and pair[1] != word.dst and len(word.dst) >= 3 and re.search(r"[\u3400-\u9fff]", word.dst):
            conflicting[word.dst].add(pair)
    # 热词译名指向多个条目时，保留原译文交给核对。
    alternatives = defaultdict(list)
    for wrong, pairs in conflicting.items():
        if len(pairs) == 1:
            alternatives[next(iter(pairs))].append(wrong)

    corrections, review = [], []
    last_seen = {}
    for index, (source, original, row, caption) in enumerate(
        zip(texts, translations, utterances, _aligned_captions(utterances, cues)),
    ):
        stamp = {"utterance": index, "start_time": row["start_time"]}
        heard_words = _words(source)
        source_spans = list(_term_spans(source, glossary, spellings))
        pre_pairs = _pre_corrected_pairs(source, pre_corrections, glossary, spellings)
        source_pairs = {pair for _, _, _, _, pair in source_spans} | set(confirmed.get(index, ())) | pre_pairs
        # 译文已有正确中文时，仍用同时间字幕与转录核实先前的所有格全名。
        for _, _, _, _, pair in _term_spans(caption, glossary, spellings):
            if "'s " in pair[0] and pair[1] in original and _supports_term(source, pair[0]):
                source_pairs.add(pair)
        expected = dict.fromkeys(confirmed.get(index, ()))
        for start, end, _, _, pair in source_spans:
            if end - start > 1:
                expected[pair] = None

        translated = original
        for pair, spellings_seen in (observed or {}).get(index, {}).items():
            name, chinese = pair
            for match in reversed(list(_ENGLISH_RUN.finditer(translated))):
                if _words(match.group()) in spellings_seen:
                    translated = translated[:match.start()] + chinese + translated[match.end():]
                    corrections.append({**stamp, "term": name, "from": match.group(), "to": chinese})
        original = translated
        for _, _, left, right, pair in sorted(_term_spans(original, glossary, spellings), reverse=True):
            name, chinese = pair
            if chinese in original or _partial_english_name(original, left, right):
                continue
            short_word = len(_words(name)) == 1 and len(name) <= 5
            # 短词容易与普通动词、玩家名重合，需要原文的专名写法或已确认的校正记录。
            corroborated = not short_word or name in source or pair in confirmed.get(index, ()) or pair in pre_pairs
            tail = _words(name)[-1]
            recent = (pair in last_seen and 0 <= row["start_time"] - last_seen[pair] <= _CONTEXT_WINDOW_MS
                      and len(tail) >= 6 and len(suffixes.get(tail, ())) == 1 and tail in heard_words)
            direct = corroborated and (pair in source_pairs or _supports_term(source, name)
                                       or _supports_caption_prefix(source, caption, name))
            first = _words(name)[0]
            recent_owner = first.endswith("'s") and pair == _recent_possessive_name(
                first[:-2], caption, last_seen, row["start_time"],
            )
            if direct or (corroborated and (recent or recent_owner)):
                english = original[left:right]
                translated = translated[:left] + chinese + translated[right:]
                corrections.append({**stamp, "term": name, "from": english, "to": chinese})
                if direct:
                    source_pairs.add(pair)
            else:
                review.append({**stamp, "term": name, "expected": chinese, "reason": "英文残留，原文证据不足"})

        for name, chinese in expected:
            if chinese in translated:
                continue
            translated, partial = _repair_split_name(translated, name, chinese)
            if partial:
                corrections.append({**stamp, "term": name, "from": partial, "to": chinese})
                continue
            if (name, chinese) in confirmed.get(index, ()):
                translated, variant = _restore_confirmed_variant(translated, (name, chinese), glossary, source_pairs)
                if variant:
                    corrections.append({**stamp, "term": name, "from": variant, "to": chinese})
                    continue
                phrase = re.escape(name).replace("'", "['’]")
                translated, count = re.subn(r"(?<![a-z0-9])" + phrase + r"(?![a-z0-9])",
                                            lambda _: chinese, translated, flags=re.I)
                if count:
                    corrections.append({**stamp, "term": name, "from": name, "to": chinese})
                    continue
            for wrong in alternatives.get((name, chinese), ()):
                if wrong in translated:
                    translated = translated.replace(wrong, chinese)
                    corrections.append({**stamp, "term": name, "from": wrong, "to": chinese})
            if chinese not in translated:
                review.append({**stamp, "term": name, "expected": chinese, "reason": "未见词表译名"})
        unknown = []
        for match in reversed(list(_ENGLISH_RUN.finditer(translated))):
            english = match.group()
            if (len(english) <= 3 or _normalize(english) in _COMMON_ENGLISH
                    or (english.islower() and " " not in english)
                    or any(left == 0 and right == len(english)
                           for _, _, left, right, _ in _term_spans(english, glossary, spellings))):
                continue
            pair = _recent_possessive_name(english, caption, last_seen, row["start_time"])
            if pair:
                name, chinese = pair
                translated = translated[:match.start()] + chinese + translated[match.end():]
                corrections.append({**stamp, "term": name, "from": english, "to": chinese})
            else:
                unknown.append({**stamp, "term": english, "candidates": _residual_candidates(english, suffixes, glossary),
                                "reason": "英文残留，当前写法未收录"})
        review.extend(reversed(unknown))
        translations[index] = translated
        last_seen.update(dict.fromkeys(source_pairs, row["start_time"]))
    subtitle_hints = {}
    candidate_names = {
        (record["utterance"], _normalize(record["from"])): [candidate["term"] for candidate in record["candidates"]]
        for record in candidate_review if record.get("candidates")
    }
    for record in review:
        index, english = record["utterance"], record["term"]
        if not _phrase_pattern(_normalize(english), False).search(_normalize(translations[index])):
            continue
        names = candidate_names.get((index, _normalize(english))) or record.get("candidates") or [english]
        best = glossary.term(names[0])
        if best and best[1] not in translations[index]:
            hints = subtitle_hints.setdefault(index, [])
            hint = {"from": english, "zh": best[1]}
            if hint not in hints:
                hints.append(hint)

    report = {"corrections": corrections, "review": review}
    if subtitle_hints:
        report["subtitle_hints"] = subtitle_hints
    return report
