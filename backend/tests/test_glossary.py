import json
from unittest.mock import patch

import pytest

from backend.app.adapters.openai_translate import translate_asr
from backend.app.glossary import detect_glossary, glossary_prompt
from backend.app.sources import get_source_for_task
from backend.app.task_config import TaskConfig


def test_game_selection_and_term_precedence():
    assert detect_glossary({"title": "POE2 Bloodmage build"}) == "poe2"
    assert detect_glossary({"title": "PoE 1 and PoE 2 comparison"}) == "poe1"
    assert detect_glossary({"title": "New build", "description": "Last Epoch guide"}) == "last_epoch"
    for game in ("poe1", "poe2", "last_epoch", "diablo4"):
        assert glossary_prompt(game, {}, ["Divine Orb, Radiant Lance or Nightmare Dungeons"])[1]
    selected, hint = glossary_prompt("poe1", {}, ["I tried RF and Spirit"], "Righteous Fire => 自定义译名")
    assert selected == "poe1"
    assert "RF => 自定义译名" in hint
    assert "Spirit =>" not in hint
    assert not glossary_prompt("poe1", {}, ["RF"], target_language="en")[1]
    with pytest.raises(ValueError, match="自定义术语"):
        TaskConfig(translation_terms="缺少对照")


@pytest.mark.parametrize("game,title,english,chinese", [
    ('diablo2', 'Diablo II Resurrected', 'Blessed Hammer', '祝福之锤'),
    ('diablo3', 'Diablo III Build', 'Hammer of the Ancients', '先祖之鎚'),
    ('diablo_immortal', 'Diablo: Immortal', 'Disintegrate', '瓦解射线'),
    ('grim_dawn', 'Grim Dawn Build', "Albrecht's Aether Ray", '阿尔布雷特的虚化射线'),
    ('torchlight_infinite', 'Torchlight: Infinite', 'Aegis of Fire', '烈火神盾'),
    ('hero_siege', 'Hero Siege Build', 'Fury of Tarethiel', '塔雷蒂尔之怒'),
    ('slormancer', 'The Slormancer Build', 'Banners of War', '战争之旗'),
    ('titan_quest2', 'Titan Quest II Build', 'Fissure', '裂隙'),
    ('titan_quest2', 'Titan Quest 2 Epic Armor Guide', 'Gamble NPC', '赌博商人'),
    ('titan_quest2', 'Titan Quest II Crafting Guide', 'Reforge Affix', '重铸词缀'),
    ('torchlight2', 'Torchlight II Build', 'Magma Spear', '岩浆长矛'),
    ('chronicon', 'Chronicon Build', 'Reflective Shield', '反射之盾'),
])
def test_expanded_game_glossaries_use_verified_names(game, title, english, chinese):
    assert TaskConfig(translation_glossary=game).translation_glossary == game
    assert detect_glossary({"title": title}) == game
    selected, hint = glossary_prompt("auto", {"title": title}, [english])
    assert selected == game
    assert f"{english} => {chinese}" in hint


@pytest.mark.parametrize("mode", ["sentence", "batch"])
def test_glossary_reaches_actual_translation_prompts(tmp_path, mode):
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    (metadata / "ytdlp_info.json").write_text(json.dumps({"title": "PoE 2 Blood Mage"}), encoding="utf-8")
    asr = metadata / "asr_fixed.json"
    asr.write_text(json.dumps({"result": {"utterances": [
        {"text": "Blood Mage uses Lightning Arrow", "start_time": 0, "end_time": 1000}
    ]}}), encoding="utf-8")
    source = get_source_for_task({"url": "https://www.youtube.com/watch?v=abcdefghijk",
                                  "asr_language": "en", "target_language": "zh"})
    settings = {"base_url": "https://opencode.ai/inference/go/openai/v1", "api_key": "test", "model": "test",
                "translate_mode": mode, "translation_glossary": "auto",
                "translation_terms": "Lightning Arrow => 魔改电箭", "validation_enabled": "true"}
    received = []

    def answer(client, model, system, user):
        assert "Blood Mage => 血法师" in system
        assert "Lightning Arrow => 魔改电箭" in system
        received.append(user)
        if system.startswith("You output strict JSON only."):
            return {"summary": "游戏配装"}
        if " -> " in user:
            return {"score": 100, "issues": []}
        return {"translations": ["血法师使用魔改电箭。"]} if mode == "batch" else {"dst": "血法师使用魔改电箭。"}

    with patch("backend.app.adapters.openai_translate._client") as make_client, patch(
        "backend.app.adapters.openai_translate._call_json", side_effect=answer
    ):
        output = translate_asr(asr, tmp_path, settings, source)
    sessions = {call.kwargs["session_id"] for call in make_client.call_args_list}
    assert len(sessions) == 1 and sessions.pop()
    assert len(received) == 3
    assert json.loads(output.read_text(encoding="utf-8"))["translation"][0]["dst"] == "血法师使用魔改电箭。"



@pytest.mark.parametrize("mode", ["sentence", "batch"])
def test_expanded_glossary_finds_terms_beyond_initial_prompt(tmp_path, monkeypatch, mode):
    dictionary = tmp_path / "terms"
    dictionary.mkdir()
    entries = {f"Vanguard Technique {index:02d}": f"先驱技巧{index:02d}" for index in range(45)}
    entries["Shattered Sentinel"] = "破碎哨兵"
    effects = {"#% more Cold Damage": "#% 额外冰霜伤害"}
    (dictionary / "poe2.json").write_text(
        json.dumps({"terms": entries, "effects": effects}, ensure_ascii=False), encoding="utf-8"
    )
    monkeypatch.setattr("backend.app.glossary.GLOSSARY_DIR", dictionary)

    metadata = tmp_path / "metadata"
    metadata.mkdir()
    asr = metadata / "asr_fixed.json"
    lines = list(entries)[:-1] + ["Shattered Sentinel deals 25% more Cold Damage"]
    asr.write_text(json.dumps({"result": {"utterances": [
        {"text": text, "start_time": index * 1000, "end_time": (index + 1) * 1000}
        for index, text in enumerate(lines)
    ]}}), encoding="utf-8")
    settings = {"base_url": "http://localhost", "api_key": "test", "model": "test",
                "translate_mode": mode, "translation_glossary": "poe2"}
    source = get_source_for_task({"url": "https://www.youtube.com/watch?v=abcdefghijk",
                                  "asr_language": "en", "target_language": "zh"})
    found = []

    def answer(client, model, system, user):
        if system.startswith("You output strict JSON only."):
            assert "Shattered Sentinel =>" not in system
            return {"summary": "游戏配装"}
        if "Shattered Sentinel" in user:
            assert "Shattered Sentinel => 破碎哨兵" in system
            assert "#% more Cold Damage => #% 额外冰霜伤害" in system
            assert "Vanguard Technique 00 =>" not in system
            found.append(user)
        if mode == "batch":
            return {"translations": ["已翻译"] * len(user.splitlines())}
        return {"dst": "已翻译"}

    with patch("backend.app.adapters.openai_translate._client"), patch(
        "backend.app.adapters.openai_translate._call_json", side_effect=answer
    ):
        translate_asr(asr, tmp_path, settings, source)
    assert found


def test_unranked_support_gems(tmp_path, monkeypatch):
    from backend.app import glossary

    monkeypatch.setattr(glossary, "GLOSSARY_DIR", tmp_path)
    path = tmp_path / "poe2.json"
    terms = {
        "Second Wind I": "助力之风 I", "Second Wind II": "助力之风 II",
        "Speed I": "速度Ⅰ", "Speed II": "速度Ⅱ",
        "Mixed I": "甲 I", "Mixed II": "乙 II",
        "Wrong I": "甲 I", "Wrong II": "甲 I",
        "Single I": "单独 I", "Floor 1": "层1", "Floor 2": "层2",
        "Old I": "旧 I", "Old II": "旧 II", "Old": "已有",
        "Other I": "其他 I", "Other II": "其他 II",
    }
    pack = {"terms": terms, "aliases": {"Other": "Old"}}
    path.write_text(json.dumps(pack), encoding="utf-8")
    game = glossary.Glossary("poe2", "")
    assert game.term("second wind") == ("Second Wind", "助力之风")
    assert game.term("Speed") == ("Speed", "速度")
    assert game.term("Old") == game.term("Other") == ("Old", "已有")
    for name in ("Mixed", "Wrong", "Single", "Floor"):
        assert game.term(name) is None
    assert game.matching_terms("Second Wind II") == [("Second Wind II", "助力之风 II")]
    assert "Second Wind =>" not in game.prompt(["Second Wind II"])
    assert "Second Wind => 助力之风" in game.prompt(["Second Wind II and Second Wind"])
    custom = glossary.Glossary("poe2", "Second Wind => 自定义")
    assert custom.matching_terms("Second Wind on our Shroud") == [("Second Wind", "自定义")]

    # 更新后如果新等级出现译名冲突，缓存中的简称也要失效。
    terms["Second Wind III"] = "另一译名 III"
    path.write_text(json.dumps(pack), encoding="utf-8")
    assert glossary.Glossary("poe2", "").term("Second Wind") is None


@pytest.mark.parametrize("mode", ["sentence", "batch"])
def test_segment_glossary_links_preprocess_corrections(tmp_path, monkeypatch, mode):
    """预处理 ASR 纠错命中当前段时，应把纠错后的目标词一并送入分段词库匹配并支持译文兜底修补。"""
    dictionary = tmp_path / "terms"
    dictionary.mkdir()
    entries = {
        "Ziggurat Encampment": "金字塔营地",
        "The Grelwood": "韧木森林",
        "Subo": "苏波",
    }
    (dictionary / "poe2.json").write_text(
        json.dumps({"terms": entries, "effects": {}}, ensure_ascii=False), encoding="utf-8"
    )
    monkeypatch.setattr("backend.app.glossary.GLOSSARY_DIR", dictionary)

    metadata = tmp_path / "metadata"
    metadata.mkdir()
    asr = metadata / "asr_fixed.json"
    asr.write_text(json.dumps({"result": {"utterances": [
        {"text": "I went through Cigarette Encampment to the Grailwood with Suboh.", "start_time": 0, "end_time": 3000},
        {"text": "Nothing to correct here.", "start_time": 3000, "end_time": 5000},
    ]}}), encoding="utf-8")
    settings = {
        "base_url": "http://localhost",
        "api_key": "test",
        "model": "test",
        "translate_mode": mode,
        "translation_glossary": "poe2",
        "validation_enabled": "true",
    }
    source = get_source_for_task({
        "url": "https://www.youtube.com/watch?v=abcdefghijk",
        "asr_language": "en",
        "target_language": "zh",
    })

    seen_translate_systems: list[str] = []
    seen_validation_systems: list[str] = []

    def answer(client, model, system, user):
        if system.startswith("You output strict JSON only."):
            return {
                "summary": "流放之路 2 攻略",
                "corrections": [
                    {"wrong": "Cigarette Encampment", "correct": "Ziggurat Encampment"},
                    {"wrong": "Grailwood", "correct": "Grelwood"},
                    {"wrong": "Suboh", "correct": "Subo"},
                ],
            }
        if " -> " in user:
            seen_validation_systems.append(system)
            return {"score": 100, "issues": []}
        seen_translate_systems.append(system)
        # 故意在首句译文里残留英文 Ziggurat Encampment 和 Subo，验证后置核对也能依托 pre.corrections 修补
        if mode == "batch":
            return {"translations": ["我穿过 Ziggurat Encampment 前往韧木森林并带上 Subo。", "这里无需修正。"]}
        if "Cigarette Encampment" in user:
            return {"dst": "我穿过 Ziggurat Encampment 前往韧木森林并带上 Subo。"}
        return {"dst": "这里无需修正。"}

    with patch("backend.app.adapters.openai_translate._client"), patch(
        "backend.app.adapters.openai_translate._call_json", side_effect=answer
    ):
        output = translate_asr(asr, tmp_path, settings, source)

    assert any(
        "Ziggurat Encampment => 金字塔营地" in s
        and "The Grelwood => 韧木森林" in s
        and "Subo => 苏波" in s
        for s in seen_translate_systems
    )
    assert any(
        "Ziggurat Encampment => 金字塔营地" in s
        and "The Grelwood => 韧木森林" in s
        and "Subo => 苏波" in s
        for s in seen_validation_systems
    )
    if mode == "sentence":
        # 第二句未命中任何纠错词，不应被强行注入第一句的词条
        second_sys = [s for s in seen_translate_systems if "Ziggurat Encampment =>" not in s]
        assert len(second_sys) == 1

    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["translation"][0]["dst"] == "我穿过 金字塔营地 前往韧木森林并带上 苏波。"


@pytest.mark.parametrize("game,english,chinese", [
    ("poe2", "Clearfell", "克里费尔"),
    ("poe2", "Ziggurat Encampment", "金字塔营地"),
    ("poe2", "Red Vale", "红谷"),
    ("poe2", "Grelwood", "韧木森林"),
    ("poe2", "Una", "乌娜"),
    ("poe2", "Renly", "蓝礼"),
    ("poe2", "Warding Fetish", "御敌神像"),
    ("poe1", "Lioneye's Watch", "狮眼守望"),
    ("poe1", "Twilight Strand", "绝望岩滩"),
    ("poe1", "Lilly Roth", "丽莉·罗斯"),
    ("last_epoch", "Last Refuge Outskirts", "最后庇护所郊区"),
    ("last_epoch", "Aberroth", "阿波罗斯"),
    ("diablo4", "Subo", "苏波"),
    ("diablo4", "Varyana", "瓦尔亚纳"),
    ("diablo4", "Bastion", "堡垒"),
])
def test_core_game_glossaries_cover_areas_and_npcs(monkeypatch, game, english, chinese):
    """确认核心游戏内置词库已覆盖资料站区域地名、NPC 及雇佣兵译名。"""
    monkeypatch.setenv("GLOSSARY_AUTO_REFRESH", "false")
    selected, hint = glossary_prompt(game, {}, [english])
    assert selected == game
    assert f"{english} => {chinese}" in hint



def test_poe2_gears_and_passives_match_american_spellings():
    from backend.app.glossary import Glossary

    glossary = Glossary("poe2", "")
    assert glossary.term("Karui Artifacts") == ("Karui Artefacts", "卡鲁神器")
    assert glossary.term("Emergent Vigor") == ("Emergent Vigour", "新生活力")
