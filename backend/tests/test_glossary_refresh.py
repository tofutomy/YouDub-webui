"""游戏术语表每日按需自动更新的单元测试。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import threading

import pytest

from backend.app import glossary as glossary_mod
from backend.app import glossary_refresh
from backend.app.glossary import glossary_prompt, select_glossary
from backend.app.glossary_refresh import ensure_glossary_fresh, reset_refresh_state


def _write_pack(path: Path, *, updated_utc: str, terms: dict[str, str], effects: dict[str, str] | None = None) -> None:
    """写入测试用术语表 JSON 文件，模拟资料站词库格式。"""
    payload = {
        "schema_version": 1,
        "updated_utc": updated_utc,
        "locale": "zh-CN",
        "sources": [],
        "terms": terms,
        "effects": effects or {},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


@pytest.fixture(autouse=True)
def clean_refresh_state():
    """每个测试前后重置内存中的词库更新缓存，避免用例间互相干扰。"""
    reset_refresh_state()
    yield
    reset_refresh_state()


def test_auto_refresh_triggers_once_per_day_and_loads_new_terms(tmp_path, monkeypatch):
    """今日未更新时首次使用即触发更新，新词条当次生效；同日再次使用与重启后均不再重复更新。"""
    yesterday_utc = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(timespec="seconds")
    _write_pack(tmp_path / "poe1.json", updated_utc=yesterday_utc, terms={"Old Orb": "旧通货"})

    monkeypatch.setattr(glossary_mod, "GLOSSARY_DIR", tmp_path)
    monkeypatch.setenv("GLOSSARY_AUTO_REFRESH", "true")

    calls: list[str] = []

    def fake_refresh(game_id: str, target_dir: Path) -> dict:
        calls.append(game_id)
        now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        payload = {"terms": {"Old Orb": "旧通货", "Fresh Orb": "新通货"}, "effects": {}}
        _write_pack(target_dir / f"{game_id}.json", updated_utc=now_utc, terms=payload["terms"])
        return payload

    monkeypatch.setattr(glossary_refresh, "_refresh_game_pack", fake_refresh)

    # 第一次触发使用：应执行更新并立即在当次 prompt 中生效
    selected, hint = glossary_prompt("poe1", {}, ["Fresh Orb drops here"])
    assert selected == "poe1"
    assert "Fresh Orb => 新通货" in hint
    assert calls == ["poe1"]

    # 同日再次触发：命中进程内缓存，不重复刷新
    g2 = select_glossary("poe1", {})
    assert g2.term("Fresh Orb") == ("Fresh Orb", "新通货")
    assert calls == ["poe1"]

    # 清空内存缓存模拟服务重启或跨进程调用：读取磁盘 updated_utc 后仍跳过
    reset_refresh_state()
    g3 = select_glossary("poe1", {})
    assert g3.term("Fresh Orb") == ("Fresh Orb", "新通货")
    assert calls == ["poe1"]


def test_auto_refresh_independent_per_game_and_refreshes_next_day(tmp_path, monkeypatch):
    """不同游戏独立判定今日是否已更新；跨日后同一游戏重新触发更新。"""
    day1 = datetime(2026, 12, 11, 10, 0, tzinfo=timezone(timedelta(hours=8)))
    day0_utc = (day1 - timedelta(days=1)).astimezone(timezone.utc).isoformat(timespec="seconds")
    day1_utc = day1.astimezone(timezone.utc).isoformat(timespec="seconds")
    day2 = day1 + timedelta(days=1)
    day2_utc = day2.astimezone(timezone.utc).isoformat(timespec="seconds")

    _write_pack(tmp_path / "poe1.json", updated_utc=day0_utc, terms={"Divine Orb": "神圣石"})
    _write_pack(tmp_path / "poe2.json", updated_utc=day0_utc, terms={"Spirit": "精魂"})
    monkeypatch.setenv("GLOSSARY_AUTO_REFRESH", "true")

    calls: list[tuple[str, str]] = []
    current_utc = [day1_utc]

    def fake_refresh(game_id: str, target_dir: Path) -> dict:
        calls.append((game_id, current_utc[0]))
        terms = {"Divine Orb": "神圣石"} if game_id == "poe1" else {"Spirit": "精魂"}
        _write_pack(target_dir / f"{game_id}.json", updated_utc=current_utc[0], terms=terms)
        return {"terms": terms, "effects": {}}

    monkeypatch.setattr(glossary_refresh, "_refresh_game_pack", fake_refresh)

    # 第 1 天先用 poe1，再用 poe2：各自刷新一次
    assert ensure_glossary_fresh("poe1", glossary_dir=tmp_path, now=day1).status == "updated"
    assert ensure_glossary_fresh("poe1", glossary_dir=tmp_path, now=day1).status == "skipped_fresh"
    assert ensure_glossary_fresh("poe2", glossary_dir=tmp_path, now=day1).status == "updated"
    assert ensure_glossary_fresh("poe2", glossary_dir=tmp_path, now=day1).status == "skipped_fresh"
    assert [game for game, _ in calls] == ["poe1", "poe2"]

    # 第 2 天再用 poe1：跨日应重新更新，poe2 未被触发不更新
    current_utc[0] = day2_utc
    assert ensure_glossary_fresh("poe1", glossary_dir=tmp_path, now=day2).status == "updated"
    assert ensure_glossary_fresh("poe1", glossary_dir=tmp_path, now=day2).status == "skipped_fresh"
    assert [game for game, _ in calls] == ["poe1", "poe2", "poe1"]


def test_auto_refresh_failure_keeps_old_glossary_and_respects_cooldown(tmp_path, monkeypatch):
    """网络或依赖失败时保留旧词库且不抛异常；冷却期内不重复尝试，缺少 bs4 当日不再重试。"""
    day1 = datetime(2026, 12, 11, 14, 0, tzinfo=timezone(timedelta(hours=8)))
    day0_utc = (day1 - timedelta(days=1)).astimezone(timezone.utc).isoformat(timespec="seconds")
    _write_pack(tmp_path / "poe1.json", updated_utc=day0_utc, terms={"Old Orb": "旧通货"})
    _write_pack(tmp_path / "diablo2.json", updated_utc=day0_utc, terms={"Blessed Hammer": "祝福之锤"})

    monkeypatch.setattr(glossary_mod, "GLOSSARY_DIR", tmp_path)
    monkeypatch.setenv("GLOSSARY_AUTO_REFRESH", "true")

    attempts = {"poe1": 0, "diablo2": 0}
    should_fail = {"poe1": True}

    def fake_refresh(game_id: str, target_dir: Path) -> dict:
        attempts[game_id] += 1
        if game_id == "diablo2":
            raise ModuleNotFoundError("刷新该游戏词库需要安装 beautifulsoup4")
        if should_fail["poe1"]:
            raise OSError("temporary timeout")
        _write_pack(
            target_dir / "poe1.json",
            updated_utc=day1.astimezone(timezone.utc).isoformat(timespec="seconds"),
            terms={"Old Orb": "旧通货", "Recovered Orb": "恢复通货"},
        )
        return {"terms": {"Old Orb": "旧通货", "Recovered Orb": "恢复通货"}, "effects": {}}

    monkeypatch.setattr(glossary_refresh, "_refresh_game_pack", fake_refresh)

    # poe1 首次失败：保留旧词库且正常返回
    g = select_glossary("poe1", {})
    assert g.term("Old Orb") == ("Old Orb", "旧通货")
    assert attempts["poe1"] == 1

    # 冷却期内再次调用：跳过不再卡超时
    assert ensure_glossary_fresh("poe1", glossary_dir=tmp_path, cooldown_seconds=600).status == "skipped_cooldown"
    assert attempts["poe1"] == 1

    # 冷却结束后网络恢复：可重新尝试并成功更新
    should_fail["poe1"] = False
    res = ensure_glossary_fresh("poe1", glossary_dir=tmp_path, now=day1, cooldown_seconds=0)
    assert res.status == "updated"
    assert attempts["poe1"] == 2
    assert select_glossary("poe1", {}).term("Recovered Orb") == ("Recovered Orb", "恢复通货")

    # 缺少 bs4 属于确定性依赖缺失：当日即使冷却为 0 也不重复尝试，次日再重试
    assert ensure_glossary_fresh("diablo2", glossary_dir=tmp_path, now=day1, cooldown_seconds=0).status == "failed"
    assert ensure_glossary_fresh("diablo2", glossary_dir=tmp_path, now=day1, cooldown_seconds=0).status == "skipped_cooldown"
    assert attempts["diablo2"] == 1
    assert ensure_glossary_fresh("diablo2", glossary_dir=tmp_path, now=day1 + timedelta(days=1), cooldown_seconds=0).status == "failed"
    assert attempts["diablo2"] == 2


def test_auto_refresh_concurrent_calls_only_refresh_once(tmp_path, monkeypatch):
    """多线程并发首次触发同一游戏词库时，只执行一次实际刷新，所有线程都能拿到新版词库。"""
    yesterday_utc = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(timespec="seconds")
    _write_pack(tmp_path / "poe2.json", updated_utc=yesterday_utc, terms={"Old Gem": "旧宝石"})

    monkeypatch.setattr(glossary_mod, "GLOSSARY_DIR", tmp_path)
    monkeypatch.setenv("GLOSSARY_AUTO_REFRESH", "true")

    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def slow_refresh(game_id: str, target_dir: Path) -> dict:
        calls.append(game_id)
        started.set()
        release.wait(timeout=5)
        now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        terms = {"Old Gem": "旧宝石", "New Gem": "新宝石"}
        _write_pack(target_dir / f"{game_id}.json", updated_utc=now_utc, terms=terms)
        return {"terms": terms, "effects": {}}

    monkeypatch.setattr(glossary_refresh, "_refresh_game_pack", slow_refresh)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(select_glossary, "poe2", {}) for _ in range(4)]
        assert started.wait(timeout=5)
        release.set()
        results = [future.result() for future in futures]

    assert calls == ["poe2"]
    for item in results:
        assert item.term("New Gem") == ("New Gem", "新宝石")


def test_auto_refresh_skips_when_disabled_or_not_using_game_glossary(tmp_path, monkeypatch):
    """关闭开关、选择 none 或非中文目标语言时，不触发自动刷新。"""
    yesterday_utc = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(timespec="seconds")
    _write_pack(tmp_path / "poe1.json", updated_utc=yesterday_utc, terms={"Old Orb": "旧通货"})
    monkeypatch.setattr(glossary_mod, "GLOSSARY_DIR", tmp_path)

    calls: list[str] = []
    monkeypatch.setattr(glossary_refresh, "_refresh_game_pack", lambda gid, d: calls.append(gid) or {})

    # 开关关闭
    monkeypatch.setenv("GLOSSARY_AUTO_REFRESH", "false")
    select_glossary("poe1", {})
    assert calls == []

    # 开关开启，但使用 none 或翻译到英文
    monkeypatch.setenv("GLOSSARY_AUTO_REFRESH", "true")
    select_glossary("none", {})
    select_glossary("poe1", {}, target_language="en")
    assert calls == []


def test_refresh_extra_script_lazy_loads_bs4(monkeypatch):
    """未安装 beautifulsoup4 时扩展词库脚本仍可正常导入，仅 HTML 抓取路径给出清晰提示。"""
    import builtins
    from scripts import refresh_extra_game_glossaries as extra

    real_import = builtins.__import__

    def block_bs4(name, *args, **kwargs):
        if name == "bs4":
            raise ModuleNotFoundError("No module named 'bs4'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_bs4)

    class DummySource:
        def get(self, url, cache):
            return "<html></html>"

    with pytest.raises(ModuleNotFoundError, match="beautifulsoup4"):
        extra.page(DummySource(), "https://example.com", "cache")


def test_core_refresh_helpers_parse_areas_npcs_notables_and_d4_mercenaries():
    """验证词库刷新脚本对区域地名、NPC、大天赋点及暗黑 4 雇佣兵的解析与安全过滤逻辑。"""
    from scripts import refresh_game_glossaries as core

    # 1. PoE2DB/PoEDB 区域、NPC 和无 data-hover 的 Notable 解析
    html_en = (
        '<a class="WorldAreas" href="/us/The_Red_Vale">The Red Vale</a>'
        '<a class="WorldAreas" href="/us/Clearfell">Clearfell</a>'
        '<a class="WorldAreas" href="/us/Channel">Channel</a>'
        '<a class="NPCs" href="/us/Una">Una</a>'
        '<a class="NPCs" href="/us/DNT"> [DNT-UNUSED] Test </a>'
        '<a class="NPCs" href="/us/Rejoice">Rejoice!</a>'
        '<a class="PassiveSkills" data-hover="" href="/us/Warding_Fetish">Warding Fetish</a>'
    )
    html_zh = (
        '<a class="WorldAreas" href="/cn/The_Red_Vale">红谷</a>'
        '<a class="WorldAreas" href="/cn/Clearfell">克里费尔</a>'
        '<a class="WorldAreas" href="/cn/Channel">通水渠道</a>'
        '<a class="NPCs" href="/cn/Una">乌娜(武器交易)</a>'
        '<a class="NPCs" href="/cn/DNT">测试</a>'
        '<a class="NPCs" href="/cn/Rejoice">欣喜吧！</a>'
        '<a class="PassiveSkills" data-hover="" href="/cn/Warding_Fetish">御敌神像</a>'
    )
    en_areas, zh_areas = core._filter_safe_names(core.poe_entries(html_en, "areas"), core.poe_entries(html_zh, "areas"))
    en_areas, zh_areas = core._expand_without_leading_the(en_areas, zh_areas)
    assert en_areas["Clearfell"] == "Clearfell" and zh_areas["Clearfell"] == "克里费尔"
    assert en_areas["The_Red_Vale"] == "The Red Vale" and zh_areas["The_Red_Vale"] == "红谷"
    assert en_areas["The_Red_Vale__no_the"] == "Red Vale" and zh_areas["The_Red_Vale__no_the"] == "红谷"
    assert "Channel" not in en_areas

    en_npcs = core.poe_entries(html_en, "npcs")
    zh_npcs = {k: core._clean_npc_zh(v) for k, v in core.poe_entries(html_zh, "npcs").items()}
    en_npcs, zh_npcs = core._filter_safe_names(en_npcs, zh_npcs)
    assert en_npcs == {"Una": "Una"}
    assert zh_npcs == {"Una": "乌娜"}

    assert core.poe_entries(html_en, "notables") == {"Warding_Fetish": "Warding Fetish"}
    assert core.poe_entries(html_zh, "notables") == {"Warding_Fetish": "御敌神像"}

    # 2. OP.GG 暗黑 4 雇佣兵列表与技能 ID 解析
    d4_list_html = (
        '{"@type":"ListItem","position":1,"name":"Raheir","url":"https://op.gg/diablo4/mercenaries?mercenary=Raheir"}'
        '{"@type":"ListItem","position":3,"name":"Subo","url":"https://op.gg/diablo4/mercenaries?mercenary=Subo"}'
    )
    assert core._d4_mercenary_urls(d4_list_html) == {
        1: "https://op.gg/diablo4/mercenaries?mercenary=Raheir",
        3: "https://op.gg/diablo4/mercenaries?mercenary=Subo",
    }
    payload = json.dumps([1, '{"id":"bountyHunter","name":"Subo","s":{"id":"NPC_Mercenary_BountyHunter_Seeker","name":"Seeker"}}'])
    d4_detail_html = f"<script>self.__next_f.push({payload})</script>"
    assert core._d4_mercenary_entries(d4_detail_html) == {
        "bountyHunter": "Subo",
        "NPC_Mercenary_BountyHunter_Seeker": "Seeker",
    }



def test_poe2_missing_unique_uses_simplified_chinese_detail_heading():
    module = glossary_refresh._load_script_module("refresh_game_glossaries", "refresh_game_glossaries.py")

    class Source:
        def get(self, url, _cache_key):
            assert url == "https://poe2db.tw/cn/Megalomaniac"
            return "<title>Megalomaniac</title><h3 style='display: none'>妄想症</h3>"

    pack = module.Dictionary()
    module._add_poe2_missing_uniques(pack, Source(), {"Megalomaniac": "Megalomaniac"}, {})
    assert pack.build()["terms"]["Megalomaniac"] == "妄想症"
