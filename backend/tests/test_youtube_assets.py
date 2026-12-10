import io
import json
from unittest.mock import Mock

from backend.app.adapters.youtube_assets import CAPTION, CAPTION_INFO, COVER, apply_caption_corrections, download_youtube_assets
from backend.app.glossary import select_glossary
from backend.app.adapters.youtube_assets import Cue, read_cues, correct_terms


MANUAL = b"""WEBVTT

00:00:00.000 --> 00:00:03.000
Ground Slam into Sunder to be the smoothest.
"""

ROLLING = """WEBVTT
Kind: captions
Language: en

00:03:34.200 --> 00:03:36.792
you can use<00:03:35.000><c> ground slam</c>

00:03:36.792 --> 00:03:39.082
you can use ground slam
into<00:03:37.092><c> Sunder</c><00:03:37.492><c> to</c><00:03:37.692><c> be the smoothest</c>

00:03:39.082 --> 00:03:39.092
into Sunder to be the smoothest
"""


def test_download_youtube_assets_prefers_manual_and_preserves_original_jpeg(tmp_path):
    urls = {
        "https://example.invalid/manual": MANUAL,
        "https://example.invalid/cover.jpg": b"\xff\xd8jpeg\xff\xd9",
    }
    info = {
        "subtitles": {"en-US": [{"ext": "vtt", "url": "https://example.invalid/manual"}]},
        "automatic_captions": {
            "en": [{"ext": "vtt", "url": "https://example.invalid/translated?tlang=en"}],
            "en-orig": [{"ext": "vtt", "url": "https://example.invalid/automatic"}],
        },
        "thumbnails": [{"width": 1920, "height": 1080, "url": "https://example.invalid/cover.jpg"}],
    }
    downloader = Mock()
    downloader.urlopen = Mock(side_effect=lambda url: io.BytesIO(urls[url]))
    download_youtube_assets(downloader, info, tmp_path)
    assert (tmp_path / CAPTION).read_bytes() == MANUAL
    assert json.loads((tmp_path / CAPTION_INFO).read_text()) == {"kind": "manual", "language": "en-US"}
    assert (tmp_path / COVER).read_bytes() == urls["https://example.invalid/cover.jpg"]
    assert downloader.urlopen.call_count == 2


def test_rolling_native_caption_corrects_game_term_without_changing_timing(tmp_path):
    (tmp_path / "metadata").mkdir()
    (tmp_path / CAPTION).write_text(ROLLING, encoding="utf-8")
    (tmp_path / CAPTION_INFO).write_text('{"kind":"automatic","language":"en-orig"}', encoding="utf-8")
    (tmp_path / "metadata/ytdlp_info.json").write_text('{"title":"PoE 1 guide"}', encoding="utf-8")
    asr = tmp_path / "metadata/asr_fixed.json"
    utterance = {"start_time": 215000, "end_time": 219000, "text": "ground slam into sundar to be the smoothest",
                 "speaker": "1"}
    asr.write_text(json.dumps({"result": {"utterances": [utterance]}}), encoding="utf-8")

    assert apply_caption_corrections(asr, tmp_path, "poe1", "") == 1
    result = json.loads(asr.read_text(encoding="utf-8"))
    assert result["result"]["utterances"] == [{**utterance, "text": "ground slam into Sunder to be the smoothest"}]
    assert result["source_caption_corrections"] == [{"start_time": 215000, "from": "sundar", "to": "Sunder"}]

    other_game = select_glossary("none", {})
    assert not correct_terms([utterance], read_cues(ROLLING, automatic=True), automatic=True, glossary=other_game)


def test_caption_confirms_author_and_stitches_a_misheard_term_across_cues():
    caption = (
        "WEBVTT\n\n00:00:07.700 --> 00:00:08.990\n \n"
        "&gt;&gt; Hi,<00:00:07.800><c> this is Zizaran here with another</c>\n\n"
        "00:01:19.000 --> 00:01:20.700\nSo I use firestorm and Ball\n\n"
        "00:01:20.700 --> 00:01:22.190\nSo I use firestorm and Ball\n"
        "Lightning<00:01:21.000><c> of Static,</c>\n\n"
        "00:01:22.190 --> 00:01:24.790\nLightning of Static,\num and then tornado is third.\n"
    )
    utterances = [
        {"start_time": 7200, "end_time": 11000, "text": "Hi, Suzerain here with another video."},
        {"start_time": 79000, "end_time": 84000,
         "text": "So I use firestorm and wall lightning of study, and then tornado is third."},
    ]
    glossary = select_glossary("poe1", {})
    cues = read_cues(caption, automatic=True)
    edits = correct_terms(utterances, cues, automatic=True, glossary=glossary, authors=("Zizaran",))

    assert cues[0].text.startswith(">> Hi, this is Zizaran")
    assert utterances[0]["text"] == "Hi, Zizaran here with another video."
    assert utterances[1]["text"] == "So I use firestorm and Ball Lightning of Static, and then tornado is third."
    assert edits[1]["observed_term"] == "wall lightning of study"


def test_caption_preserves_a_different_valid_term_and_meaning_changes():
    source = "Now I use Storm Burst in the build; it will not work at 5 stacks."
    target = "Now I use Storm Brand in the build; it will now work at 6 stacks."
    utterance = {"start_time": 0, "end_time": 4700, "text": source}
    glossary = select_glossary("poe1", {})
    assert correct_terms([utterance], [Cue(0, 4700, target)], automatic=False, glossary=glossary) == []
    assert utterance["text"] == source


def test_caption_alignment_carries_canonical_names_into_translation():
    from backend.app.adapters.game_term_correction import confirmed_spellings, confirmed_terms, reconcile_game_term_translations

    utterances = [
        {"start_time": 1000, "end_time": 4500, "text": "the damage roughly was halved."},
        {"start_time": 4500, "end_time": 8500, "text": "crosswall goes from three charges to one."},
        {"start_time": 9000, "end_time": 12000, "text": "at base speed bolt shatter grants endurance charges now."},
        {"start_time": 13000, "end_time": 16000,
         "text": "fireball firestorm and og all got their base damage increased."},
        {"start_time": 17000, "end_time": 20000,
         "text": "we get three hundred sixty-three more. galator brutes deal twenty percent more with a much lower cooldown."},
    ]
    cues = [
        Cue(1000, 4850, "the damage roughly was halved. Frost Wall"),
        Cue(4870, 8500, "goes [music] from three charges to one."),
        Cue(9000, 10530, "at base speed Bone"),
        Cue(10540, 12000, "shatter grants endurance charges now."),
        Cue(13000, 16000, "fireball fire storm and Arc all got their base damage increased."),
        Cue(17000, 20000, "we get 363 more. Skeletal Brutes deal 20% more with a much lower cooldown."),
    ]
    glossary = select_glossary("poe2", {})
    edits = correct_terms(utterances, cues, automatic=True, glossary=glossary)

    assert [(edit["from"], edit["to"]) for edit in edits] == [
        ("crosswall", "Frost Wall"), ("bolt shatter", "Boneshatter"), ("og", "Arc"),
        ("galator brutes", "Skeletal Brutes"),
    ]
    assert utterances[4]["text"] == (
        "we get three hundred sixty-three more. Skeletal Brutes deal twenty percent more with a much lower cooldown."
    )
    assert edits[1]["caption_term"] == "Bone shatter"
    data = {"source_caption_corrections": edits}
    texts = [row["text"] for row in utterances]
    confirmed = confirmed_terms(data, texts, glossary)
    assert confirmed[3] == [("Arc", "电弧")]
    assert confirmed[4] == [("Skeletal Brute", "魔侍蛮兵")]

    translations = ["伤害减半", "crosswall 现在只有一次充能", "Bolt Shatter 现在给予耐力球",
                    "火球和 og 都增强了", "Galator Brutes 的伤害增加了"]
    reconcile_game_term_translations(utterances, texts, translations, glossary, confirmed,
                                     observed=confirmed_spellings(data, confirmed), cues=cues)
    assert translations[1:] == ["冰墙 现在只有一次充能", "七伤破 现在给予耐力球",
                                "火球和 电弧 都增强了", "魔侍蛮兵 的伤害增加了"]


def test_caption_alignment_requires_term_evidence_and_a_unique_local_slot():
    source = (
        "the way i see og clearly makes this helpful. "
        "we get three hundred sixty-three more. galator brutes deal twenty percent more with a lower cooldown. "
        "we get three hundred sixty-three more. galator brutes deal twenty percent more with a lower cooldown. "
        "you go into holoform at this point and leave."
    )
    target = (
        "the way i see Arc clearly makes this helpful. "
        "we get 363 more. Skeletal Brutes deal 20% more with a lower cooldown. "
        "we get 363 more. Skeletal Brutes deal 20% more with a lower cooldown. "
        "you go into Hall of Fame at this point and leave."
    )
    row = {"start_time": 0, "end_time": 12_000, "text": source}
    result = correct_terms([row], [Cue(0, 12_000, target)], automatic=True, glossary=select_glossary("poe2", {}))

    assert result == []
    assert row["text"] == source


def test_caption_alignment_preserves_articles_and_avoids_unconfirmed_expansions():
    source = (
        "the one that has caught my attention is the wall standard because it helps out. "
        "there is one support that helps out with this as well. "
        "blade conduit can be pressed to create shot ground for cyclone to pick up."
    )
    target = (
        "the one that has caught my attention is Vaal Standard because it helps out. "
        "there is one support gem that helps out with this as well. "
        "blade conduit can be pressed to create shock ground for cyclone to pick up."
    )
    row = {"start_time": 0, "end_time": 12000, "text": source}
    result = correct_terms([row], [Cue(0, 12000, target)], automatic=True, glossary=select_glossary("poe2", {}))

    assert [(edit["from"], edit["to"]) for edit in result] == [("wall standard", "Vaal Standard")]
    assert row["text"] == source.replace("wall standard", "Vaal Standard")
