"""为每个已确认的说话人选择固定原声及匹配转写。"""
from pathlib import Path

import soundfile as sf


def source_voice_references(items: list[dict], vocals_dir: Path, *,
                            per_speaker: bool, require_transcript: bool = False) -> dict[int, tuple[Path, str]]:
    groups: dict[str, list[int]] = {}
    references: dict[str, tuple[tuple[bool, float], Path, str]] = {}
    for index, row in enumerate(items, 1):
        speaker = str(row.get("speaker") or "")
        # 不确定说话人的片段不和其他人合用音色。
        key = (speaker if speaker.startswith("spk-") else f"unknown-{index}") if per_speaker else "all"
        groups.setdefault(key, []).append(index)
        transcript = str(row.get("src") or "").strip()
        if require_transcript and not transcript:
            continue
        reference = vocals_dir / f"{index:04d}.wav"
        try:
            duration = sf.info(reference).duration
        except (RuntimeError, OSError):
            continue
        if duration <= 0:
            continue
        rank = (not 2.5 <= duration <= 8, abs(duration - 5.2))
        if key not in references or rank < references[key][0]:
            references[key] = (rank, reference, transcript)
    return {index: (references[key][1], references[key][2])
            for key, indexes in groups.items() if key in references for index in indexes}
