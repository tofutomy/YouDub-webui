import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from backend.app.adapters.game_term_correction import (
    apply_game_term_corrections, correct_game_terms, reconcile_game_term_translations,
)
from backend.app.adapters.openai_translate import resolve_game_term_candidates, translate_asr
from backend.app.adapters.youtube_assets import CAPTION, CAPTION_INFO, Cue, apply_caption_corrections
from backend.app.glossary import GAMES, select_glossary
from backend.app.sources import get_source_for_task


def _utterances(*texts):
    return [
        {"text": text, "start_time": index * 5000, "end_time": (index + 1) * 5000, "speaker": "1"}
        for index, text in enumerate(texts)
    ]


def test_voltaxic_terms_reach_the_chinese_translation(tmp_path):
    rows = _utterances(
        "auger the scepter on gil's harmony and a vol taxic rift bow on any bow wielding mercenary.",
        "tornado shot has better scaling than something like a many shot.",
        "now there were nerfs to emmy's embrace and fire rest stacking.",
    )
    path = tmp_path / "metadata" / "asr_fixed.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"result": {"utterances": rows}}), encoding="utf-8")
    (tmp_path / CAPTION_INFO).write_text('{"kind":"automatic"}', encoding="utf-8")
    (tmp_path / CAPTION).write_text(
        "WEBVTT\n\n00:00:00.000 --> 00:00:04.900\n"
        "auger the scepter Ungil's harmony and a full toxic rift bow on any bow wielding mercenary.\n",
        encoding="utf-8",
    )
    (path.parent / "ytdlp_info.json").write_text('{"title":"Voltaxic Sniper [Path of Exile 3.30]"}', encoding="utf-8")

    assert apply_caption_corrections(path, tmp_path, "poe1", "") == 1
    assert apply_game_term_corrections(path, tmp_path, "poe1", "") == (4, 0)
    fixed = json.loads(path.read_text(encoding="utf-8"))
    assert fixed["source_caption_corrections"][0]["term"] == "Ungil's Harmony"
    assert [record["term"] for record in fixed["game_term_corrections"]] == [
        "Augyre", "Voltaxic Rift", "Manyshot", "Enmity's Embrace",
    ]
    assert apply_game_term_corrections(path, tmp_path, "poe1", "") == (0, 0)
    assert json.loads(path.read_text(encoding="utf-8"))["game_term_corrections"] == fixed["game_term_corrections"]
    for fixed_row, original in zip(fixed["result"]["utterances"], rows):
        assert {key: value for key, value in fixed_row.items() if key != "text"} == {
            key: value for key, value in original.items() if key != "text"
        }

    source = get_source_for_task({"url": "https://www.youtube.com/watch?v=abcdefghijk",
                                  "asr_language": "en", "target_language": "zh"})
    settings = {"base_url": "http://localhost", "api_key": "test", "model": "test",
                "translate_mode": "batch", "translation_glossary": "poe1"}

    def answer(client, model, system, user):
        for term in ("Augyre => 占星", "Ungil's Harmony => 恩吉尔的和谐",
                     "Manyshot => 连珠射手", "Enmity's Embrace => 敌意的怀抱"):
            assert term in system
        if system.startswith("You output strict JSON only."):
            return {"summary": "光环师配装", "corrections": [
                {"wrong": "emmy's embrace", "correct": "Emperor's Embrace"},
            ]}
        return {"translations": ["Augyre 和 Gil’s Harmony。", "Manyshot 的成长。", "Emperor's Embrace 被削弱。"]}

    with patch("backend.app.adapters.openai_translate._client"), patch(
        "backend.app.adapters.openai_translate._call_json", side_effect=answer,
    ):
        output = translate_asr(path, tmp_path, settings, source)
    assert [row["dst"] for row in json.loads(output.read_text(encoding="utf-8"))["translation"]] == [
        "占星 和 恩吉尔的和谐。", "连珠射手 的成长。", "敌意的怀抱 被削弱。",
    ]


def test_common_words_and_low_evidence_stay_in_the_transcript():
    rows = _utterances("I used an auger to drill a hole.", "How many shot attempts did the mercenary have?",
                       "His enemies embrace him after the duel.", "The spell smites every monster.",
                       "A many 10 shot skill will keep the bow mercenary busy.")
    original = [dict(row) for row in rows]
    corrections, review = correct_game_terms(rows, select_glossary("poe1", {}), source_text="PoE 1 Smite")
    assert rows == original
    assert not corrections
    assert {case["from"] for case in review} == {"many shot", "enemies embrace"}


def test_model_is_limited_to_candidates_with_support():
    glossary = select_glossary("poe1", {})
    rows = _utterances("Next you can use mage blood to improve the flask setup.")
    cases = []

    def resolve(requests):
        cases.extend(requests)
        return {requests[0]["id"]: 99}

    original = rows[0]["text"]
    corrected, review = correct_game_terms(rows, glossary, source_text="Mageblood flask guide", resolve=resolve)
    assert rows[0]["text"] == original
    assert not corrected
    assert len(review) == len(cases) == 1
    assert cases[0]["candidates"][0]["term"] == "Mageblood"

    corrected, review = correct_game_terms(
        rows, glossary, source_text="Mageblood flask guide", resolve=lambda requests: {requests[0]["id"]: 0},
    )
    assert "Mageblood" in rows[0]["text"]
    assert corrected[0]["evidence"].endswith("模型核对")
    assert not review


def test_resolver_keeps_ambiguous_ids_and_provider_failure_unresolved():
    settings = {"base_url": "http://localhost", "api_key": "test", "model": "test"}
    with patch("backend.app.adapters.openai_translate._client"), patch(
        "backend.app.adapters.openai_translate._call_json",
        return_value={"choices": [{"id": 0, "candidate": 1}, {"id": 0, "candidate": 2},
                                  {"id": 1, "candidate": 0}, {"id": True, "candidate": 3}]},
    ):
        assert resolve_game_term_candidates([{}], settings) == {1: 0}
    with patch("backend.app.adapters.openai_translate._client", side_effect=ValueError):
        assert resolve_game_term_candidates([{}], settings) == {}


@pytest.mark.parametrize("mode", ["sentence", "batch"])
@pytest.mark.parametrize("accept", [True, False])
def test_translation_review_reads_aligned_disagreement_and_records_the_decision(tmp_path, mode, accept):
    text = "Martial Artist can't gain Power Charges during holoform anymore and its Fist of Stone mods are lower."
    caption = text.replace("holoform", "Hall of Fame")
    rows = _utterances(text)
    glossary = select_glossary("poe2", {})
    corrected, review = correct_game_terms(rows, glossary, cues=[Cue(0, 5000, caption)])
    assert not corrected and rows[0]["text"] == text
    assert len(review) == 1
    assert review[0]["caption_difference"] == "Hall of Fame"
    assert [item["term"] for item in review[0]["candidates"]] == ["Hollow Form"]
    assert not correct_game_terms(_utterances(text), glossary)[1]

    path = tmp_path / "metadata" / "asr_fixed.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"result": {"utterances": rows}, "game_term_review": review}), encoding="utf-8")
    (path.parent / "preprocess.json").write_text('{"summary":"武圣的平衡改动"}', encoding="utf-8")
    saved_asr = path.read_bytes()
    source = get_source_for_task({"url": "https://www.youtube.com/watch?v=abcdefghijk",
                                  "asr_language": "en", "target_language": "zh"})
    settings = {"base_url": "http://localhost", "api_key": "test", "model": "test", "translate_mode": mode,
                "translation_glossary": "poe2"}
    calls = []

    def answer(client, model, system, user):
        if system.startswith("Check possible misheard"):
            calls.append("review")
            payload = json.loads(user)
            assert payload["contexts"][0]["sentence"] == text
            assert payload["cases"][0]["caption_difference"] == "Hall of Fame"
            assert payload["cases"][0]["candidates"][0]["zh"] == "虚空魅影"
            return {"choices": ([{"id": 0, "candidate": 0, "reason": "Martial Artist and Fist of Stone"}]
                                if accept else [])}
        calls.append("translate")
        name = "Hollow Form" if accept else "holoform"
        assert name in user
        dst = f"武圣在 {name} 期间无法获得暴击球。"
        return {"translations": [dst]} if mode == "batch" else {"dst": dst}

    with patch("backend.app.adapters.openai_translate._client"), patch(
        "backend.app.adapters.openai_translate._call_json", side_effect=answer,
    ):
        output = translate_asr(path, tmp_path, settings, source)
        translate_asr(path, tmp_path, settings, source)
    result = json.loads(output.read_text(encoding="utf-8"))
    record = result["game_terms"]["translation_review"][0]
    assert record["status"] == ("accepted" if accept else "unresolved")
    assert record["caption_difference"] == "Hall of Fame"
    assert ("虚空魅影" if accept else "holoform") in result["translation"][0]["dst"]
    assert calls == ["review", "translate"]
    assert path.read_bytes() == saved_asr


def test_translation_review_reuses_decisions_and_retries_model_failure(tmp_path):
    from backend.app.adapters.openai_translate import _translation_term_choices

    checkpoint = tmp_path / "translation.zh.term-review.checkpoint.json"
    cases = [{"id": 0, "candidates": [{"term": "Hollow Form"}]},
             {"id": 1, "candidates": [{"term": "Frost Wall"}]}]
    with patch("backend.app.adapters.openai_translate._review_game_term_candidates",
               side_effect=[None, {0: (0, "Martial Artist"), 1: (5, "invalid choice")}]) as reviewer:
        assert _translation_term_choices(cases, {}, checkpoint, None) == {}
        assert not checkpoint.exists()
        expected = {0: (0, "Martial Artist"), 1: None}
        assert _translation_term_choices(cases, {}, checkpoint, None) == expected
        assert _translation_term_choices(cases, {}, checkpoint, None) == expected
    assert reviewer.call_count == 2


def test_new_game_name_works_without_a_handwritten_speech_variant(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.app.glossary.GLOSSARY_DIR", tmp_path)
    (tmp_path / "diablo4.json").write_text(
        '{"terms":{"Bone Spear":"骨矛","Iron Grip":"钢铁之握","Skill Gem":"技能宝石","Sniper":"狙击手"}}',
        encoding="utf-8",
    )
    glossary = select_glossary("diablo4", {})
    rows = _utterances("Equip bonespear for this fight.", "Plain speech about an iron grip.",
                       "Important: raise all skill gems.", "The sniper's weapon fired.")
    cues = [Cue(start=0, end=4200, text="Equip Bone Spear for this fight."),
            Cue(start=10000, end=14000, text="Important: raise all Skill Gems."),
            Cue(start=15000, end=19000, text="The Sniper's weapon fired.")]
    corrections, review = correct_game_terms(rows, glossary, cues=cues)
    assert not review
    assert len(corrections) == 1
    assert rows[0]["text"] == "Equip Bone Spear for this fight."
    assert rows[1]["text"] == "Plain speech about an iron grip."
    assert rows[2]["text"] == "Important: raise all skill gems."
    assert rows[3]["text"] == "The sniper's weapon fired."


def test_whole_translation_is_checked_without_an_asr_edit(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.app.glossary.GLOSSARY_DIR", tmp_path)
    (tmp_path / "diablo4.json").write_text(json.dumps({"terms": {
        "Bone Spear": "骨矛", "The Black River": "黑河", "Frost Bolt": "寒冰弹", "Red Ring": "红戒",
        "Instinct": "本能", "Unnatural Instinct": "超自然本能", "Start": "开始",
    }}, ensure_ascii=False), encoding="utf-8")
    glossary = select_glossary("diablo4", {})
    texts = ["I use bonespear with black river and frost bolt.", "I use Red Ring.", "The boss side steps.",
             "I equip a natural instinct.", "We have start here for example."]
    translations = ["我用 Bone Spear、Black River 和远程技能。", "我用赤色圆环。",
                    "Boss 躲开了 Frost Bolt 和 Odd Relic。", "我装备了 Natural Instinct。", "比如这里有 Start。"]
    report = reconcile_game_term_translations(
        _utterances(*texts), texts, translations, glossary, {}, [SimpleNamespace(src="Red Ring", dst="赤色圆环")],
    )
    assert translations == ["我用 骨矛、黑河 和远程技能。", "我用红戒。",
                            "Boss 躲开了 Frost Bolt 和 Odd Relic。", "我装备了 Natural Instinct。", "比如这里有 Start。"]
    assert {row["term"] for row in report["corrections"]} == {"Bone Spear", "The Black River", "Red Ring"}
    assert [row["term"] for row in report["review"]] == ["Frost Bolt", "Frost Bolt", "Odd Relic", "Natural Instinct", "Start"]
    assert report["review"][-2]["candidates"] == ["Unnatural Instinct"]


def test_translation_uses_recent_reference_and_aligned_caption(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.app.glossary.GLOSSARY_DIR", tmp_path)
    (tmp_path / "poe1.json").write_text(json.dumps({"terms": {
        "Amber Strands": "琥珀束丝", "Manifold Ring": "集成戒指", "Cinderswallow Urn": "灰烬之瓮",
        "Hinekora's Lock": "辛格拉的发辫",
    }}, ensure_ascii=False), encoding="utf-8")
    glossary = select_glossary("poe1", {})
    texts = [
        "You need the amber strands and Hinekora's Lock.", "When your strands are on that Manifold Ring.",
        "Check what he and a cora looks like.", "I also use center swallow with my flask setup.",
        "The strands on this second setup are different.",
    ]
    rows = _utterances(*texts)
    rows[-1].update(start_time=70000, end_time=72000)
    dst = [
        "你要有琥珀束丝和辛格拉的发辫。", "你在 Manifold 戒指上有 Amber Strands 时。",
        "看和 Hinekora 一起用的效果。", "我的药剂配置还会用 Cinderswallow Urn。",
        "这里的 Amber Strands 是不同的。",
    ]
    report = reconcile_game_term_translations(rows, texts, dst, glossary, {}, cues=[
        Cue(start=10200, end=14000, text="Check what Hinekora's looks like."),
        Cue(start=15500, end=18500, text="I also use Cinderswallow with my flask setup."),
    ])
    assert dst == [
        "你要有琥珀束丝和辛格拉的发辫。", "你在 集成戒指上有 琥珀束丝 时。",
        "看和 辛格拉的发辫 一起用的效果。", "我的药剂配置还会用 灰烬之瓮。",
        "这里的 Amber Strands 是不同的。",
    ]
    assert {row["term"] for row in report["corrections"]} == {
        "Amber Strands", "Cinderswallow Urn", "Manifold Ring", "Hinekora's Lock",
    }
    assert report["review"][-1]["start_time"] == 70000


def test_community_aliases_use_caption_context_and_keep_ambiguous_words_for_review():
    glossary = select_glossary("poe1", {})
    rows = _utterances(
        "I use t s tornado shot.",
        "Then we add g m p.",
        "I cast e k to clear the map.",
        "The PC gets hot during lightning attacks.",
        "I used my natural instinct to skip the jewel socket.",
        "Do we cast on crit?",
        "The Meek affects my passives.",
    )
    cues = [Cue(start=5500, end=9500, text="Then we add GMP.")]
    corrections, review = correct_game_terms(rows, glossary, cues=cues)

    assert rows[0]["text"] == "I use t s tornado shot."
    assert rows[1]["text"] == "Then we add Greater Multiple Projectiles Support."
    assert rows[2]["text"] == "I cast e k to clear the map."
    assert [edit["term"] for edit in corrections] == ["Greater Multiple Projectiles Support"]
    assert {case["from"] for case in review} == {"hot", "natural instinct", "The Meek"}


def test_community_aliases_use_the_task_glossary_and_independent_context():
    rows = _utterances("This shrine setup uses e k as its projectile skill.",
                       "I combo t s with a bow in this mapping setup.")
    untouched = [dict(row) for row in rows]
    assert correct_game_terms(rows, select_glossary("none", {})) == ([], [])
    assert rows == untouched
    edits, review = correct_game_terms(rows, select_glossary("poe1", {}))
    assert [edit["term"] for edit in edits] == ["Ethereal Knives", "Tornado Shot"]
    assert not review


def test_all_other_games_expand_community_aliases_with_context():
    cases = {
        "chronicon": ("Extract a g r from the rune recipe.", "Greater Rune"),
        "diablo2": ("I use a c t a on weapon swap.", "Call to Arms"),
        "diablo3": ("I spend a keystone to open a g r.", "Greater Rift"),
        "diablo4": ("This sigil starts a n m d.", "Nightmare Dungeon"),
        "diablo_immortal": ("Legendary gems improve my reso.", "Resonance"),
        "grim_dawn": ("The Oathkeeper uses e o r.", "Eye of Reckoning"),
        "hero_siege": ("I need a key to enter the w h.", "Wormhole"),
        "last_epoch": ("This unique has two l p.", "Legendary Potential"),
        "poe2": ("I use l s to consume a frenzy charge.", "Lightning Spear"),
        "slormancer": ("This primordial reaper is my main weapon.", "Primordial Slorm Reaper"),
        "titan_quest2": ("The warfare mastery makes w w stronger.", "Whirlwind"),
        "torchlight2": ("My embermage uses p b.", "Prismatic Bolt"),
        "torchlight_infinite": ("Crafting costs f e.", "Flame Elementium"),
    }
    assert set(cases) == set(GAMES) - {"poe1"}
    for game, (text, target) in cases.items():
        glossary = select_glossary(game, {})
        assert all(glossary.term(rule["term"]) for rule in glossary.community_aliases.values()), game
        rows = _utterances(text)
        corrections, review = correct_game_terms(rows, glossary)
        assert [item["term"] for item in corrections] == [target], game
        assert target in rows[0]["text"], game
        assert not review, game


def test_new_community_aliases_require_context_and_protect_ambiguous_meanings():
    no_context = _utterances("I'll see you after I try g r.")
    assert correct_game_terms(no_context, select_glossary("diablo3", {})) == ([], [])
    assert no_context[0]["text"] == "I'll see you after I try g r."

    combat_rating = _utterances("The Helliquary gear score requirement is c r.")
    corrections, review = correct_game_terms(combat_rating, select_glossary("diablo_immortal", {}))
    assert not corrections
    assert any(item["from"] == "c r" for item in review)
    assert combat_rating[0]["text"].endswith("is c r.")


def test_community_alias_is_idempotent_when_a_full_name_contains_the_alias():
    glossary = select_glossary("poe1", {})
    rows = _utterances("Tornado Shot uses Gilded Secondary for extra projectiles.",
                       "I equipped Ventor's Gamble for ring rarity.")
    corrected, _ = correct_game_terms(rows, glossary)
    assert [edit["term"] for edit in corrected] == ["Gilded Secondary Shots"]
    original = [dict(row) for row in rows]
    assert correct_game_terms(rows, glossary) == ([], [])
    assert rows == original


def test_retranslation_preserves_confirmed_modifiers_and_chinese_names():
    glossary = select_glossary("poe1", {})
    rows = _utterances(
        "I used falborn exalt to finish crafting.",
        "I use falborn exalt and an Exalted Orb for different items.",
        "I equip light a meaning with the two jewels.",
        "foul born but i would probably reforge influence.",
        "I use hina kora's locks for the craft.",
        "Then check what he and a cora looks like with the orb.",
    )
    original = [
        "我用了崇高石补最后一个词缀。",
        "我用崇高石分别处理两件装备。",
        "我用了意义之光和两颗珠宝。",
        "Fellborn，不过我会重铸影响。",
        "我用辛格拉的发辫制作。",
        "然后看 Hinekora's Lock 和石头一起用的效果。",
    ]
    from backend.app.adapters.game_term_correction import confirmed_spellings, confirmed_terms

    edits, _ = correct_game_terms(rows, glossary)
    data = {"game_term_corrections": edits}
    texts = [row["text"] for row in rows]
    names = confirmed_terms(data, texts, glossary)
    result = reconcile_game_term_translations(
        rows, texts, original, glossary, names, observed=confirmed_spellings(data, names), cues=[
            Cue(start=20010, end=24990, text="I use Hinekora's Locks for the craft."),
            Cue(start=25010, end=29500, text="Then check what Hinekora's looks like with the orb."),
        ],
    )
    assert original == [
        "我用了秽生崇高石补最后一个词缀。",
        "我用崇高石分别处理两件装备。",
        "我用了意义的光辉和两颗珠宝。",
        "秽生，不过我会重铸影响。",
        "我用辛格拉的发辫制作。",
        "然后看 辛格拉的发辫 和石头一起用的效果。",
    ]
    assert any(item["utterance"] == 1 and item["term"] == "Foulborn Exalted Orb" for item in result["review"])
    assert correct_game_terms(rows, glossary) == ([], [])


def test_similar_names_are_retrieved_without_source_list_and_require_model_choice(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.app.glossary.GLOSSARY_DIR", tmp_path)
    (tmp_path / "poe1.json").write_text(json.dumps({
        "terms": {
            "Zara's Promise": "札拉的承诺", "Veldor's Gift": "维尔多的礼物",
            "Mercenary's Lot": "佣兵之命", "Red Jewel": "红珠宝",
        },
        "fallback_terms": {"Foulborn": "秽生"},
    }, ensure_ascii=False), encoding="utf-8")
    glossary = select_glossary("poe1", {})
    rows = _utterances(
        "The first slot is an endgame ring.",
        "Xaraz gives immunity.",
        "Valborn Velders is the second ring.",
        "A mercenary took the Red Jewel. The jewel is not used here.",
    )
    rows[0].update(start_time=0, end_time=1000)
    for index, row in enumerate(rows[1:], start=1):
        row.update(start_time=16000 + index * 1000, end_time=16500 + index * 1000)

    def resolve(cases):
        by_phrase = {case["from"]: case for case in cases}
        assert set(by_phrase) >= {"Xaraz", "Valborn", "Velders"}
        assert "endgame ring" not in by_phrase["Xaraz"]["context"]
        assert "second ring" in by_phrase["Xaraz"]["context"]
        assert "mercenary" not in by_phrase
        assert "Red Jewel" not in by_phrase
        targets = {"Xaraz": "Zara's Promise", "Valborn": "Foulborn", "Velders": "Veldor's Gift"}
        return {
            case["id"]: next(i for i, option in enumerate(case["candidates"]) if option["term"] == targets[phrase])
            for phrase, case in by_phrase.items() if phrase in targets
        }

    assert correct_game_terms(rows, glossary) == ([], [])
    assert correct_game_terms(rows, glossary, resolve=lambda _: {})[0] == []
    changes, _ = correct_game_terms(rows, glossary, resolve=resolve)
    assert [item["term"] for item in changes] == ["Zara's Promise", "Foulborn", "Veldor's Gift"]
    assert rows[2]["text"] == "Foulborn Veldor's Gift is the second ring."
    assert rows[3]["text"] == "A mercenary took the Red Jewel. The jewel is not used here."


def test_similar_reference_requires_a_nearby_glossary_anchor(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.app.glossary.GLOSSARY_DIR", tmp_path)
    (tmp_path / "poe1.json").write_text(json.dumps({
        "terms": {"Unnatural Rhythm": "不破韵律"},
        "community_aliases": {
            "natural rhythm": {"term": "Unnatural Rhythm", "context": [["jewel"]], "review_only": True},
        },
    }, ensure_ascii=False), encoding="utf-8")
    glossary = select_glossary("poe1", {})
    rows = _utterances(
        "Here is the natural rhythm jewel.",
        "This natural gives me movement speed.",
        "This is a natural reaction.",
    )
    rows[-1].update(start_time=40000, end_time=41000)

    def resolve(cases):
        assert {(case["utterance"], case["from"]) for case in cases} == {(1, "natural"), (0, "natural rhythm")}
        return {case["id"]: 0 for case in cases}

    changes, review = correct_game_terms(rows, glossary, resolve=resolve)

    assert len(changes) == 2
    assert review == []
    assert rows[1]["text"] == "This Unnatural Rhythm gives me movement speed."
    assert rows[2]["text"] == "This is a natural reaction."


def test_replica_short_name_is_recalled_without_overriding_a_normal_variant(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.app.glossary.GLOSSARY_DIR", tmp_path)
    (tmp_path / "poe1.json").write_text(json.dumps({"terms": {
        "Replica Dragonfang's Flight": "龙牙之翔【仿品】", "Flaying": "剥皮",
        "Replica Maata's Teaching": "玛塔之指教【仿品】", "Maata's Teaching": "玛塔之指教",
    }}, ensure_ascii=False), encoding="utf-8")
    rows = _utterances("I use the dragon flying flight for the amulet.", "Maata's Teaching is another option.")

    def resolve(cases):
        assert [(case["from"], case["candidates"][0]["term"]) for case in cases] == [
            ("dragon flying flight", "Replica Dragonfang's Flight"),
        ]
        return {cases[0]["id"]: 0}

    corrections, review = correct_game_terms(rows, select_glossary("poe1", {}), resolve=resolve)

    assert len(corrections) == 1 and not review
    assert rows[0]["text"] == "I use the Replica Dragonfang's Flight for the amulet."
    assert rows[1]["text"] == "Maata's Teaching is another option."



def test_review_groups_share_matching_contexts_and_only_expand_for_supported_cases():
    from backend.app.adapters.game_term_correction import _group_review_requests

    def case(number, spoken, context=None, supported=False):
        return ({
            "id": number, "from": spoken, "context": context or spoken, "caption": "",
            "candidates": [{"term": "Example Term", "evidence": "词表相似名称"}],
        }, supported)

    requests = [case(0, "Zerfies", "Sandblast"), case(1, "zerfies", "Sandblast"),
                case(2, "Zerfies", "Glory"), case(3, "Zerfies", "Different equipment")]
    requests.extend(case(i, f"Other {i}") for i in range(4, 34))
    requests.extend(case(i, f"Supported {i}", supported=True) for i in range(34, 45))

    groups, covered = _group_review_requests(requests)
    assert len(groups) == 32
    assert groups[0]["other_contexts"] == [{"context": "Glory", "caption": ""}]
    assert [member["id"] for member in covered[0]] == [0, 1, 2]
    assert [group["id"] for group in groups[24:]] == list(range(34, 42))
    assert len(_group_review_requests(requests[:34])[0]) == 24


def test_generic_fuzzy_noise_is_filtered_and_speech_rule_reuses_support_context():
    glossary = select_glossary("poe2", {}, "Goring => 噪声测试")
    rows = _utterances("I am going.", "Sandblast with Magnified Area.", "Try Zerfies, Zerfies.")
    sent = []

    def resolve(cases):
        sent.extend(cases)
        return {case["id"]: 0 for case in cases if case["from"] == "Zerfies"}

    corrections, _ = correct_game_terms(rows, glossary, resolve=resolve)

    assert not any(case["from"].casefold() == "going" for case in sent)
    assert len([case for case in sent if case["from"] == "Zerfies"]) == 1
    assert [edit["to"] for edit in corrections] == ["Zerphi's Infamy", "Zerphi's Infamy"]


def test_unresolved_candidate_annotates_only_the_rendered_subtitle(tmp_path):
    from backend.app.adapters.ffmpeg import write_srt
    from backend.app.adapters.openai_translate import _write_translation

    glossary = select_glossary("poe2", {})
    rows = _utterances("Then you get BR's Anguish here.")
    texts = [rows[0]["text"]]
    translations = ["然后获得 BR's Anguish。"]
    choices = [{"utterance": 0, "from": "BR's Anguish", "candidates": [{"term": "Beira's Anguish"}]}]
    report = reconcile_game_term_translations(rows, texts, translations, glossary, {}, candidate_review=choices)
    (tmp_path / "metadata").mkdir()
    path = tmp_path / "metadata" / "translation.zh.json"
    _write_translation(path, texts, translations, rows, SimpleNamespace(asr_language="en", target_language="zh"),
                       term_report=report)

    assert json.loads(path.read_text(encoding="utf-8"))["translation"][0]["dst"] == "然后获得 BR's Anguish。"
    assert "BR's Anguish（贝拉的苦楚？）" in write_srt(path, tmp_path).read_text(encoding="utf-8")



def test_zerphi_caption_short_name_and_nearby_skill_confirm_both_repetitions():
    glossary = select_glossary("poe2", {})
    rows = _utterances("Sandblast with Magnified Area.", "Try Zerfies, Zerfies.")
    corrections, review = correct_game_terms(
        rows, glossary, cues=[Cue(5500, 9300, "Try Zerphy's, Zerphy's.")],
    )
    assert len(corrections) == 2
    assert not review
    assert rows[1]["text"] == "Try Zerphi's Infamy, Zerphi's Infamy."

    rows = _utterances("Now let's check the belt.", "Try Zerfies.")
    corrections, _ = correct_game_terms(rows, glossary, cues=[Cue(5500, 9300, "Try Zerphy's.")])
    assert not corrections
