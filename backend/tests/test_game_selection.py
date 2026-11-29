from types import SimpleNamespace

from backend.app.game_selection import build_game_decision, rank_games, review_needed


def test_game_candidates_keep_both_generations_and_use_gameplay_for_fallback():
    meta = {"title": "Zero to Mirror", "description": "Fubgun gloves\n#poe #poe2"}
    text = "We're crafting cluster jewels. Enchant Charisma in PoE1. Are you playing on PoE 2 launch?"
    ranked = rank_games(meta, text)

    assert [key for key, _ in ranked] == ["poe1", "poe2"]
    assert review_needed(ranked)
    assert build_game_decision("auto", ranked, text)["game_id"] == "poe1"
    assert build_game_decision("none", ranked, text)["source"] == "manual"


def test_review_accepts_real_source_quote_and_falls_back_when_invalid():
    ranked = [("poe1", 20), ("poe2", 16)]
    text = "We're playing Path of Exile 2 at ExileCon."
    review = SimpleNamespace(game_id="poe2", game_evidence=["playing Path of Exile 2 at ExileCon"])

    assert build_game_decision("auto", ranked, text, review)["source"] == "model"
    assert build_game_decision("auto", ranked, text, review)["game_id"] == "poe2"
    review.game_evidence = ["this quote never occurs"]
    assert build_game_decision("auto", ranked, text, review)["game_id"] == "poe1"
    review.game_id = "none"
    assert build_game_decision("auto", ranked, text, review)["game_id"] == "poe1"
    assert build_game_decision("auto", [], "This is a violin lesson.")["game_id"] == "none"
