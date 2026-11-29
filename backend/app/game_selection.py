"""根据标题、简介和转录挑选自动词表候选。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Mapping

from .glossary import GAMES, GLOSSARY_ORDER

DECISION_FILE = "game_selection.json"
SUMMARY_FILE = "game_preprocess.json"
_P1_EXPLICIT = re.compile(
    r"\b(?:poe|path of exile)\s*(?:1\b|3\.\d+)|(?:流放之路|流亡黯道)\s*1\b", re.I
)
_P1_PLAY = re.compile(
    r"\b(?:cluster jewels?|clusters|foulborn|focused amulets?|simulacrum splinters|"
    r"uber eater|original scripture|eater of worlds|charisma)\b", re.I
)
_P2_PLAY = re.compile(
    r"\b(?:lineage supports?|radiant grief|gemling legionnaire|martial artist|"
    r"sekhemas|pillar of the caged god|ascendancy trial of chaos)\b", re.I
)
_LINKS = re.compile(r"https?://\S+", re.I)


def _hits(text: str) -> set[str]:
    found = {game for game, pattern in GAMES.items() if re.search(pattern, text, re.I)}
    if "poe2" in found and "poe1" in found:
        without_poe2 = re.sub(GAMES["poe2"], " ", text, flags=re.I)
        if not re.search(GAMES["poe1"], without_poe2, re.I):
            found.remove("poe1")
    return found


def rank_games(metadata: Mapping, transcript: str = "") -> list[tuple[str, int]]:
    title = str(metadata.get("title") or "")
    description = str(metadata.get("description") or "")[:3000]
    body = _LINKS.sub("", description)
    clean = re.sub(r"(?:^|\s)#[\w-]+", " ", body)
    scores: dict[str, int] = {}

    def add(hits, weight):
        for game in hits:
            scores[game] = scores.get(game, 0) + weight

    def add_metadata(text, weight):
        hits = _hits(text)
        if "poe1" in hits and not _P1_EXPLICIT.search(text):
            # 单写 PoE 可以是系列简称，避免直接作为一代的证据。
            add(hits - {"poe1", "poe2"}, weight)
            add({"poe1", "poe2"}, weight if "poe2" in hits else min(weight, 12))
        else:
            add(hits, weight)

    add_metadata(title, 70)
    add_metadata(clean, 14)
    add_metadata(body, 3)
    add(_hits(transcript) - {"poe1", "poe2"}, 10)
    if _P1_EXPLICIT.search(transcript):
        add({"poe1"}, 10)
    if re.search(GAMES["poe2"], transcript, re.I):
        add({"poe2"}, 10)
    if not scores and re.search(GAMES["poe1"], transcript, re.I):
        add({"poe1", "poe2"}, 3)
    for game, pattern in (("poe1", _P1_PLAY), ("poe2", _P2_PLAY)):
        signals = {match.group().casefold().rstrip("s") for match in pattern.finditer(description + "\n" + transcript)}
        if game in scores or {"poe1", "poe2"} & scores.keys() or len(signals) >= 2:
            if signals:
                add({game}, 6 * min(len(signals), 5))
    return sorted(scores.items(), key=lambda item: (-item[1], GLOSSARY_ORDER.index(item[0])))


def review_needed(ranked: list[tuple[str, int]]) -> bool:
    if not ranked or ranked[0][1] < 45:
        return True
    return len(ranked) > 1 and ranked[0][1] - ranked[1][1] < 35


def game_review_prompt(ranked: list[tuple[str, int]]) -> str:
    from .glossary import GLOSSARY_LABELS

    allowed = sorted(game for game, _ in ranked) or sorted(GAMES)
    options = "；".join(f"{game} = {GLOSSARY_LABELS[game]}" for game in allowed)
    only_if_unknown = "如果确实不是这些游戏，可返回 none。" if not ranked else "这些候选至少要选一个。"
    return (
        "\n# 游戏词表复核\n"
        f"额外输出 game_id 和 game_evidence 两个顶层字段。game_id 只能选：{options}。{only_if_unknown}\n"
        "判断视频主要正在游玩的游戏，或攻略、采访主要讨论的游戏。"
        "优先使用转录里正在做的玩法、只有该版本有的机制和明确自述。"
        "作者宣传链接、简介标签、顺口比较、未来开服计划只作弱证据。PoE 1 和 PoE 2 是不同选项。\n"
        'game_evidence 是一到两条英文原句或连续短语，逐字从带时间戳的转录中复制，去掉时间戳。'
        '选择 none 时传空数组。不得补写转录中没有的话。\n'
    )


def _normalized_quote(text: str) -> str:
    return " ".join(re.findall(r"[\w]+", text.casefold().replace("’", "'")))


def build_game_decision(configured, ranked, transcript, pre=None) -> dict:
    if configured in GAMES or configured == "none":
        return {"game_id": configured, "source": "manual", "confidence": "high", "candidates": [], "evidence": []}
    allowed = [game for game, _ in ranked]
    chosen = allowed[0] if allowed else "none"
    quotes = []
    if pre and pre.game_id in (allowed or GAMES):
        body = " " + _normalized_quote(transcript) + " "
        for quote in pre.game_evidence[:2]:
            key = _normalized_quote(quote)
            identifies_game = pre.game_id in _hits(quote) or bool(_P1_EXPLICIT.search(quote) and pre.game_id == "poe1")
            if len(key) >= 12 and (len(key.split()) >= 3 or identifies_game) and f" {key} " in body:
                quotes.append(quote)
    source = "model" if quotes else "rules"
    return {
        "game_id": pre.game_id if quotes else chosen,
        "source": source,
        "confidence": "high" if quotes or not review_needed(ranked) else "low",
        "candidates": allowed,
        "evidence": quotes,
    }


def read_game_decision(session: Path) -> dict:
    try:
        payload = json.loads((session / "metadata" / DECISION_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if isinstance(payload, dict) and payload.get("game_id") in (*GAMES, "none"):
        return payload
    return {}
