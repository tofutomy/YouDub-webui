"""从双语资料站和公开结构化数据生成 YouDub 本地术语库。"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote, unquote, urlsplit
from urllib.request import Request, urlopen


class Sources:
    def __init__(self, cache: Path | None):
        self.cache = cache

    def get(self, url: str, cache_key: str) -> str:
        if self.cache and (self.cache / cache_key).is_file():
            return (self.cache / cache_key).read_text(encoding="utf-8-sig")
        request = Request(url, headers={"User-Agent": "YouDub glossary updater/1.0"})
        raw = b""
        # 资料站偶发单页读超时，重试一次以减少整套词库刷新中断。
        for attempt in range(2):
            try:
                with urlopen(request, timeout=25) as response:
                    raw = response.read(32_000_001)
                break
            except OSError:
                if attempt == 1:
                    raise
        if len(raw) > 32_000_000:
            raise ValueError(f"资料超过大小限制：{url}")
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)
            (self.cache / cache_key).write_bytes(raw)
        return raw.decode("utf-8-sig")


class Dictionary:
    def __init__(self):
        self.terms = defaultdict(set)
        self.effects = defaultdict(set)
        self.sources = []

    def add(self, category, urls, english, chinese, *, minimum, effects=False):
        # 每个源先按同一游戏记录的 ID 配对，再检查当前语言的字段。
        output = self.effects if effects else self.terms
        count = 0
        for key in english.keys() & chinese.keys():
            en = " ".join(english[key].split())
            zh = " ".join(chinese[key].split())
            if not (len(en) <= 420 and len(zh) <= 420 and re.search(r"[A-Za-z]", en)
                    and re.search(r"[\u3400-\u9fff]", zh)):
                continue
            if effects and en.count("#") != zh.count("#"):
                continue
            output[en].add(zh)
            count += 1
        if count < minimum:
            raise ValueError(f"{category} 只有 {count} 个可配对条目，检查源结构：{urls[0]}")
        self.sources.append({"category": category, "urls": [*urls], "matched_records": count})

    def build(self):
        # 同名异译没有足够上下文，留给上层结合完整句子处理。
        return {
            "schema_version": 1,
            "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "locale": "zh-CN",
            "sources": self.sources,
            "terms": {key: next(iter(values)) for key, values in self.terms.items() if len(values) == 1},
            "effects": {key: next(iter(values)) for key, values in self.effects.items() if len(values) == 1},
        }


# PoE2DB/PoEDB 将部分悬停提示改为压缩参数 ?s=LZ4...，改用稳定的链接样式类兜底匹配。
_GEM_LINK_CLASSES = frozenset({"gemitem", "GemItem", "gem_red", "gem_green", "gem_blue", "gem_white"})
_PASSIVE_LINK_CLASSES = frozenset({"PassiveSkills", "AlternatePassiveSkills"})
# 资料站 NPC/区域/角色表中混入的通用英文词或非专名物品词，单词命中易造成普通语境误替换。
_RISKY_SINGLE_WORDS = frozenset({
    "aberration", "bee", "capture", "cave", "channel", "creations", "decay",
    "deserted", "determination", "disloyalty", "doorman", "epitaph", "hive",
    "immortality", "innocence", "inscription", "keeper", "lark", "legacy",
    "login", "oak", "plaque", "proclamation", "silk", "sin",
})
_TRAILING_NOTE_RE = re.compile(r"\s*[（(][^（）()]{1,12}[）)]\s*$")


def _clean_npc_zh(text: str) -> str:
    """去掉资料站中文 NPC 名称末尾附带的交易类型括号，如 古斯特(武器交易) -> 古斯特。"""
    cleaned = _TRAILING_NOTE_RE.sub("", text).strip()
    return cleaned if cleaned and re.search(r"[\u3400-\u9fff]", cleaned) else text


def _filter_safe_names(english: dict, chinese: dict, *, multiword_only: bool = False) -> tuple[dict, dict]:
    """过滤占位符、感叹句以及易与普通英语冲突的单词条目。"""
    en_out, zh_out = {}, {}
    for key in english.keys() & chinese.keys():
        en = " ".join(english[key].split())
        zh = " ".join(chinese[key].split())
        if not en or not zh:
            continue
        if en == "NULL" or "[DNT" in en or "!" in en:
            continue
        if multiword_only and not re.search(r"[\s-]", en):
            continue
        if " " not in en and en.casefold() in _RISKY_SINGLE_WORDS:
            continue
        en_out[key] = en
        zh_out[key] = zh
    return en_out, zh_out


def _expand_without_leading_the(english: dict, chinese: dict) -> tuple[dict, dict]:
    """为 'The <多词地名>' 补充去冠词写法（如 The Red Vale -> Red Vale），方便口播匹配。"""
    en_out = dict(english)
    zh_out = dict(chinese)
    existing = {name.casefold() for name in en_out.values()}
    for key, name in list(english.items()):
        if not name.startswith("The "):
            continue
        rest = name[4:].strip()
        # 仅保留至少两个词的去冠词地名，避免 The Riverbank / The Coast 变成普通单词。
        if len(rest.split()) >= 2 and rest.casefold() not in existing and key in chinese:
            derived_key = f"{key}__no_the"
            en_out[derived_key] = rest
            zh_out[derived_key] = chinese[key]
            existing.add(rest.casefold())
    return en_out, zh_out


def _merge_supplemental(pack: Dictionary, extra: Dictionary) -> None:
    """将补充词表合并到主词库中；若与核心技能/装备等已有条目重名，保留已有译名。"""
    existing = {name.casefold() for name in pack.terms}
    for name, translations in extra.terms.items():
        if name.casefold() not in existing:
            pack.terms[name].update(translations)
            existing.add(name.casefold())
    pack.sources.extend(extra.sources)


class PoEEntries(HTMLParser):
    def __init__(self, category):
        super().__init__()
        self.category = category
        self.current = None
        self.records = defaultdict(set)
        self.in_type_line = False
        self.in_strong = False
        self.in_figure_caption = False
        self.in_table_heading = False
        self.in_monster_table = False

    def handle_starttag(self, tag, items):
        attrs = dict(items)
        if tag == "strong":
            self.in_strong = True
        if tag == "figcaption":
            self.in_figure_caption = True
        if tag == "th":
            self.in_table_heading = True
        if tag == "span" and self.current and "uniqueTypeLine" in (attrs.get("class") or "").split():
            self.in_type_line = True
        if tag != "a":
            return
        self.in_type_line = False
        classes = set((attrs.get("class") or "").split())
        hover = unquote(attrs.get("data-hover") or "")
        path = urlsplit(attrs.get("href") or "")
        parts = path.path.strip("/").split("/")
        if len(parts) == 2 and parts[0] in {"cn", "us"}:
            parts = parts[1:]
        slug = unquote(parts[0]) if len(parts) == 1 and parts[0] and not path.netloc else ""
        valid = (
            (self.category in ("gems", "support") and ("GemEffects" in hover or (bool(hover) and bool(classes & _GEM_LINK_CLASSES))))
            or (self.category == "unique" and "UniqueItem" in classes)
            or (self.category == "currency" and bool(classes & {"currencyitem", "item_currency"}))
            or (self.category in ("keystones", "notables") and ("PassiveSkills" in hover or bool(classes & _PASSIVE_LINK_CLASSES)))
            or (self.category == "atlas_passives" and "PassiveSkills" in classes and bool(hover))
            or (self.category == "bases" and "whiteitem" in classes and ("BaseItemTypes" in hover or bool(hover)))
            or (self.category == "augments" and {"whiteitem", "SoulCore"} <= classes and bool(hover))
            or (self.category == "mercenaries" and self.in_strong)
            or (self.category == "monsters" and self.in_monster_table and bool(hover))
            or (self.category == "areas" and "WorldAreas" in classes)
            or (self.category == "npcs" and "NPCs" in classes)
            # 基础职业的链接样式类与其页面名相同，只收录职业下方的升华。
            or (self.category == "ascendancies" and self.in_figure_caption and bool(hover)
                and bool(classes) and slug not in classes)
        )
        self.current = (slug, []) if valid and slug else None

    def handle_data(self, data):
        # 怪物页还列有词缀和等级表，只有带 Spectre 列的表提供怪物名称。
        if self.category == "monsters" and self.in_table_heading and data.strip() == "Spectre":
            self.in_monster_table = True
        if self.current and not self.in_type_line:
            self.current[1].append(data)

    def handle_endtag(self, tag):
        if tag == "strong":
            self.in_strong = False
        if tag == "figcaption":
            self.in_figure_caption = False
        if tag == "th":
            self.in_table_heading = False
        if tag == "table":
            self.in_monster_table = False
        if tag == "span" and self.in_type_line:
            self.in_type_line = False
        if tag == "a" and self.current:
            slug, words = self.current
            text = " ".join("".join(words).split())
            if text:
                self.records[slug].add(text)
            self.current = None

    def result(self):
        return {key: next(iter(values)) for key, values in self.records.items() if len(values) == 1}


def poe_entries(page, category):
    parser = PoEEntries(category)
    parser.feed(page)
    parser.close()
    return parser.result()


def trade_stats(payload):
    return {
        entry["id"]: entry["text"]
        for group in json.loads(payload)["result"] if group["id"] != "pseudo"
        for entry in group["entries"] if not entry.get("option")
    }


def _add_poe_world_and_npcs(
    pack: Dictionary,
    source: Sources,
    *,
    site: str,
    prefix: str,
    act_count: int,
    maps_page: str,
    min_areas: int,
    min_maps: int,
    min_npcs: int,
) -> None:
    """抓取 PoE1/PoE2 的章节区域、终局地图和 NPC 名称并按低优先级合并到词库。"""
    extra = Dictionary()
    act_pages = [f"Act_{act}" for act in range(1, act_count + 1)]
    fetch_jobs: list[tuple[str, str]] = []
    for page in (*act_pages, maps_page, "NPCs"):
        fetch_jobs.append((f"{site}/us/{page}", f"{prefix}_en_{page}"))
        fetch_jobs.append((f"{site}/cn/{page}", f"{prefix}_zh_{page}"))

    # 并发拉取多章节与列表页，缩短每日按需自动刷新的等待时间。
    with ThreadPoolExecutor(max_workers=4) as pool:
        fetched = dict(zip(
            (key for _, key in fetch_jobs),
            pool.map(lambda job: source.get(job[0], job[1]), fetch_jobs),
        ))

    act_en_areas, act_zh_areas = {}, {}
    act_en_npcs, act_zh_npcs = {}, {}
    act_urls: list[str] = []

    for page in act_pages:
        act_urls.extend((f"{site}/us/{page}", f"{site}/cn/{page}"))
        en_html = fetched[f"{prefix}_en_{page}"]
        zh_html = fetched[f"{prefix}_zh_{page}"]
        for slug, name in poe_entries(en_html, "areas").items():
            act_en_areas.setdefault(slug, name)
        for slug, name in poe_entries(zh_html, "areas").items():
            act_zh_areas.setdefault(slug, name)
        for slug, name in poe_entries(en_html, "npcs").items():
            act_en_npcs.setdefault(slug, name)
        for slug, name in poe_entries(zh_html, "npcs").items():
            act_zh_npcs.setdefault(slug, _clean_npc_zh(name))

    act_en_areas, act_zh_areas = _filter_safe_names(act_en_areas, act_zh_areas)
    act_en_areas, act_zh_areas = _expand_without_leading_the(act_en_areas, act_zh_areas)
    extra.add("campaign_areas", act_urls, act_en_areas, act_zh_areas, minimum=min_areas)

    # 终局地图仅收录多词/连字符名称，避免 Channel、Decay、Deserted 等普通英语单词误命中。
    map_urls = (f"{site}/us/{maps_page}", f"{site}/cn/{maps_page}")
    map_en = poe_entries(fetched[f"{prefix}_en_{maps_page}"], "areas")
    map_zh = poe_entries(fetched[f"{prefix}_zh_{maps_page}"], "areas")
    map_en, map_zh = _filter_safe_names(map_en, map_zh, multiword_only=True)
    map_en, map_zh = _expand_without_leading_the(map_en, map_zh)
    extra.add("endgame_maps", map_urls, map_en, map_zh, minimum=min_maps)

    # NPC 总页与章节页合并，覆盖城镇商人、剧情人物和带头衔 Boss。
    npc_urls = (f"{site}/us/NPCs", f"{site}/cn/NPCs")
    npc_en = poe_entries(fetched[f"{prefix}_en_NPCs"], "npcs")
    npc_zh = {slug: _clean_npc_zh(name) for slug, name in poe_entries(fetched[f"{prefix}_zh_NPCs"], "npcs").items()}
    for slug, name in act_en_npcs.items():
        npc_en.setdefault(slug, name)
    for slug, name in act_zh_npcs.items():
        npc_zh.setdefault(slug, name)
    npc_en, npc_zh = _filter_safe_names(npc_en, npc_zh)
    npc_en, npc_zh = _expand_without_leading_the(npc_en, npc_zh)
    extra.add("npcs", npc_urls, npc_en, npc_zh, minimum=min_npcs)

    _merge_supplemental(pack, extra)


def add_poe1_names(pack: Dictionary, source: Sources):
    pages = [
        ("notables", "Notable", 350), ("mercenaries", "Mercenaries", 10),
        ("atlas_passives", "Atlas_passive_skill", 150),
        ("bases", "Body_Armours", 65), ("bases", "Rings", 20), ("bases", "Amulets", 12),
        ("bases", "Helmets", 30), ("bases", "Gloves", 25), ("bases", "Boots", 25),
        ("bases", "Belts", 8), ("bases", "Shields", 35),
    ]
    for category, page, minimum in pages:
        urls = tuple(f"https://poedb.tw/{locale}/{page}" for locale in ("us", "cn"))
        languages = [
            poe_entries(source.get(url, f"poe1_{locale}_{page}"), category)
            for locale, url in zip(("en", "zh"), urls)
        ]
        pack.add(f"{category}_{page.lower()}" if category == "bases" else category, urls, *languages, minimum=minimum)
    _add_poe_world_and_npcs(
        pack,
        source,
        site="https://poedb.tw",
        prefix="poe1",
        act_count=10,
        maps_page="Maps",
        min_areas=100,
        min_maps=15,
        min_npcs=150,
    )


_POE2_EQUIPMENT_PAGES = (
    "Claws", "Daggers", "Wands", "One_Hand_Swords", "One_Hand_Axes", "One_Hand_Maces",
    "Sceptres", "Spears", "Flails", "Bows", "Staves", "Two_Hand_Swords", "Two_Hand_Axes",
    "Two_Hand_Maces", "Quarterstaves", "Crossbows", "Traps", "Talismans", "Quivers",
    "Tower_Shields", "Targes", "Bucklers", "Crest_Shields", "Foci", "Gloves", "Boots",
    "Body_Armours", "Helmets", "Amulets", "Rings", "Belts", "Life_Flasks", "Mana_Flasks",
    "Charms", "Jewels",
)


def _add_poe2_classified_names(pack: Dictionary, source: Sources, ascendancies: dict):
    site = "https://poe2db.tw"
    categories = (
        ("all_skills", "gems", ("Gem",), 500),
        ("ascendancy_passives", "notables", tuple(sorted(ascendancies)), 160),
        ("equipment_bases", "bases", _POE2_EQUIPMENT_PAGES, 400),
        ("equipment_augments", "augments", ("Rune", "Soul_Core", "Ancient_Augment"), 75),
    )
    jobs = [(locale, page) for _, _, pages, _ in categories for page in pages for locale in ("us", "cn")]

    def fetch(job):
        locale, page = job
        return source.get(f"{site}/{locale}/{quote(page)}", f"poe2_{locale}_{page}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        pages_by_key = dict(zip(jobs, pool.map(fetch, jobs)))

    for bucket, kind, pages, minimum in categories:
        added = Dictionary()
        en_by_id, zh_by_id = {}, {}
        for page in pages:
            english, chinese = (poe_entries(pages_by_key[locale, page], kind) for locale in ("us", "cn"))
            english, chinese = _filter_safe_names(english, chinese, multiword_only=kind in ("bases", "notables"))
            # 同源页面重复列出的 ID 只在分类汇总时计一次。
            for key in english.keys() & chinese.keys():
                en_by_id.setdefault(key, english[key])
                zh_by_id.setdefault(key, chinese[key])
        urls = tuple(f"{site}/{locale}/{quote(page)}" for page in pages for locale in ("us", "cn"))
        added.add(bucket, urls, en_by_id, zh_by_id, minimum=minimum)
        _merge_supplemental(pack, added)


class PoEUniqueDetail(HTMLParser):
    """详情页隐藏的 h3 只含传奇名，不包含装备底材。"""

    def __init__(self):
        super().__init__()
        self.name = ""
        self._in_name = False

    def handle_starttag(self, tag, attrs):
        if tag == "h3" and re.search(r"display:\s*none", dict(attrs).get("style", "")):
            self._in_name = True

    def handle_data(self, text):
        if self._in_name:
            self.name += text

    def handle_endtag(self, tag):
        if tag == "h3":
            self._in_name = False


def _add_poe2_missing_uniques(pack: Dictionary, source: Sources, english: dict, chinese: dict):
    missing = sorted(key for key in english
                     if key not in chinese or not re.search(r"[\u3400-\u9fff]", chinese[key]))
    details = Dictionary()
    for key in missing:
        url = f"https://poe2db.tw/cn/{quote(key)}"
        parser = PoEUniqueDetail()
        try:
            parser.feed(source.get(url, f"poe2_cn_unique_detail_{quote(key)}"))
        except OSError:
            continue
        if not re.search(r"[\u3400-\u9fff]", parser.name):
            continue
        # 英文总表使用相同页面 ID，详情名称用于补足中文总表缺行。
        details.add("unique_detail", (f"https://poe2db.tw/us/{quote(key)}", url),
                    {key: english[key]}, {key: parser.name}, minimum=1)
    _merge_supplemental(pack, details)


def add_poe2_names(pack: Dictionary, source: Sources):
    names = Dictionary()
    for category, page, minimum in (
        ("notables", "Notable", 400),
        ("monsters", "Monster", 300),
        ("ascendancies", "Ascendancy_class", 15),
    ):
        urls = tuple(f"https://poe2db.tw/{locale}/{page}" for locale in ("us", "cn"))
        english, chinese = (
            poe_entries(source.get(url, f"poe2_{locale}_{page}"), category)
            for locale, url in zip(("us", "cn"), urls)
        )
        if category == "monsters":
            # 单词怪物名可能也是普通叙述用词，确认后再放入人工补充词条。
            english = {key: name for key, name in english.items() if re.search(r"[\s-]", name)}
        elif category == "notables":
            english, chinese = _filter_safe_names(english, chinese)
        names.add(category, urls, english, chinese, minimum=minimum)
        if category == "ascendancies":
            ascendancies = english

    _merge_supplemental(pack, names)
    _add_poe2_classified_names(pack, source, ascendancies)
    _add_poe_world_and_npcs(
        pack,
        source,
        site="https://poe2db.tw",
        prefix="poe2",
        act_count=6,
        maps_page="Waystones",
        min_areas=60,
        min_maps=80,
        min_npcs=150,
    )


def poe(source: Sources, number: int):
    site = "https://poedb.tw" if number == 1 else "https://poe2db.tw"
    trade = "trade" if number == 1 else "trade2"
    pack = Dictionary()
    for category, page, minimum in (
        ("gems", "Skill_Gems", 100),
        ("support", "Support_Gems", 70),
        ("unique", "Unique_item", 100),
        ("currency", "Currency", 15),
        ("keystones", "Keystone", 10),
    ):
        en, zh = f"{site}/us/{page}", f"{site}/cn/{page}"
        en_entries = poe_entries(source.get(en, f"poe{number}_en_{category}"), category)
        zh_entries = poe_entries(source.get(zh, f"poe{number}_zh_{category}"), category)
        pack.add(category, (en, zh), en_entries, zh_entries, minimum=minimum)
        if number == 2 and category == "unique":
            _add_poe2_missing_uniques(pack, source, en_entries, zh_entries)
    if number == 1:
        add_poe1_names(pack, source)
    else:
        add_poe2_names(pack, source)
    en = f"https://www.pathofexile.com/api/{trade}/data/stats"
    zh = f"https://poe.game.qq.com/api/{trade}/data/stats"
    en_stats = trade_stats(source.get(en, f"poe{number}_en_stats"))
    zh_stats = trade_stats(source.get(zh, f"poe{number}_zh_stats"))
    pack.add("trade_stats", (en, zh), en_stats, zh_stats, minimum=1000, effects=True)
    return pack


def d4_page(html: str, category: str):
    # 资料站的公开页面附带渲染列表用的游戏记录，包含跨语言不变的 ID。
    for match in re.finditer(r'<script[^>]*>self\.__next_f\.push\((\[1,.*?\])\)</script>', html, re.S):
        payload = json.loads(match[1])[1]
        marker = re.search(r'"pageKey"\s*:\s*"' + re.escape(category) + r'"[^{}]*"records"\s*:\s*(?=\[)', payload)
        if marker:
            return json.JSONDecoder().raw_decode(payload[marker.end():])[0]
    raise ValueError(f"OP.GG 的 {category} 页面没有可识别的游戏记录")


def d4(source: Sources):
    from concurrent.futures import ThreadPoolExecutor

    pack = Dictionary()
    for category, minimum in (
        ("skills", 100), ("unique-items", 100), ("aspects", 100), ("affixes", 100),
        ("glyphs", 50), ("runes", 15), ("runewords", 15), ("paragon-boards", 15),
        ("tempering", 50), ("gems", 20), ("charms", 100), ("soul-thorns", 15),
    ):
        en = f"https://op.gg/diablo4/{category}"
        zh = f"https://op.gg/zh-cn/diablo4/{category}"
        first = source.get(en, f"d4_en_{category}")
        pages = re.search(r'aria-label="Page 1 of (\d+)"', first)
        pages = int(pages[1]) if pages else 1
        season = re.search(r'season=(\d+)', first)
        if not 1 <= pages <= 40:
            raise ValueError(f"OP.GG 的 {category} 分页格式已变更")

        def load_page(task):
            lang, url, number = task
            if lang == "en" and number == 1:
                html = first
            else:
                paged = f"{url}?page={number}" if number > 1 else url
                if number > 1 and season:
                    paged += f"&season={season[1]}"
                suffix = f"_{number}" if number > 1 else ""
                html = source.get(paged, f"d4_{lang}_{category}{suffix}")
            return lang, d4_page(html, category)

        first_rows = {"en": {}, "zh": {}}
        tasks = [(lang, url, i) for i in range(1, pages + 1) for lang, url in (("en", en), ("zh", zh))]
        with ThreadPoolExecutor(max_workers=3) as pool:
            for lang, rows in pool.map(load_page, tasks):
                for row in rows:
                    if row["id"] in first_rows[lang]:
                        raise ValueError(f"OP.GG 的 {category} 分页包含重复 ID")
                    first_rows[lang][row["id"]] = row
        english, chinese = first_rows["en"], first_rows["zh"]
        if len(english.keys() & chinese.keys()) < max(len(english), len(chinese)) * 0.90:
            raise ValueError(f"OP.GG 的 {category} 两种语言记录没有对齐")
        if category != "affixes":
            pack.add(category, (en, zh), {k: v["name"] for k, v in english.items()},
                     {k: v["name"] for k, v in chinese.items()}, minimum=minimum)
        if category == "tempering":
            continue
        en_effect = {k: effect_text(v) for k, v in english.items()}
        zh_effect = {k: effect_text(v) for k, v in chinese.items()}
        pack.add(f"{category}_effects", (en, zh), en_effect, zh_effect,
                 minimum=minimum if category == "affixes" else 1, effects=True)
    _add_d4_mercenaries(pack, source)
    return pack


def _d4_mercenary_urls(html: str) -> dict[int, str]:
    """从 OP.GG 雇佣兵页的 JSON-LD 列表中提取按位置对齐的各雇佣兵详情链接。"""
    urls: dict[int, str] = {}
    for match in re.finditer(
        r'"@type"\s*:\s*"ListItem"\s*,\s*"position"\s*:\s*(\d+)\s*,\s*"name"\s*:\s*"[^"]+"\s*,\s*"url"\s*:\s*"([^"]*mercenary=[^"]+)"',
        html,
    ):
        urls[int(match.group(1))] = match.group(2)
    return urls


def _d4_mercenary_entries(html: str) -> dict[str, str]:
    """提取 OP.GG 单个雇佣兵页面中按游戏内部 ID 对齐的雇佣兵与技能名称。"""
    entries: dict[str, str] = {}
    for match in re.finditer(r'<script[^>]*>self\.__next_f\.push\((\[1,.*?\])\)</script>', html, re.S):
        payload = json.loads(match[1])[1]
        if '"NPC_Mercenary_' not in payload:
            continue
        for item_id, name in re.findall(r'"id":"([^"]+)","name":"([^"]+)"', payload):
            entries[item_id] = name
    return entries


def _add_d4_mercenaries(pack: Dictionary, source: Sources) -> None:
    """抓取暗黑破坏神 4 雇佣兵 NPC 及对应技能/天赋名称并按低优先级合并。"""
    en_root = "https://op.gg/diablo4/mercenaries"
    zh_root = "https://op.gg/zh-cn/diablo4/mercenaries"
    en_index = source.get(en_root, "d4_en_mercenaries")
    zh_index = source.get(zh_root, "d4_zh_mercenaries")
    en_urls = _d4_mercenary_urls(en_index)
    zh_urls = _d4_mercenary_urls(zh_index)
    positions = sorted(en_urls.keys() & zh_urls.keys())
    if len(positions) < 4:
        raise ValueError(f"OP.GG 雇佣兵列表只识别到 {len(positions)} 位雇佣兵")

    from concurrent.futures import ThreadPoolExecutor

    english, chinese = {}, {}
    english.update(_d4_mercenary_entries(en_index))
    chinese.update(_d4_mercenary_entries(zh_index))
    rest_jobs = [
        (lang, en_urls[pos] if lang == "en" else zh_urls[pos], f"d4_{lang}_mercenary_{pos}")
        for pos in positions[1:]
        for lang in ("en", "zh")
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for lang, html in pool.map(lambda job: (job[0], source.get(job[1], job[2])), rest_jobs):
            target = english if lang == "en" else chinese
            target.update(_d4_mercenary_entries(html))

    english, chinese = _filter_safe_names(english, chinese)
    extra = Dictionary()
    extra.add("mercenaries", (en_root, zh_root), english, chinese, minimum=20)
    _merge_supplemental(pack, extra)


def effect_text(record):
    summary = record.get("summary") or ""
    return "" if summary.startswith("$") else re.sub(r"<[^>]+>", "", summary)


def last_epoch(source: Sources):
    site = "https://www.lastepochtools.com"
    page = source.get(f"{site}/skills/zh/", "le_skills_zh")
    version = re.search(r"/data/(version\d+)/skills/", page)
    marker = re.search(r"\['langGameCacheMarker'\]='(\d+)'", page)
    if not version or not marker:
        raise ValueError("最后纪元资料站的本地化版本格式已变更")
    root = f"{site}/data/{version[1]}/i18n/full"
    en, zh = f"{root}/en.json?{marker[1]}", f"{root}/zh.json?{marker[1]}"
    english = json.loads(source.get(en, "le_full_en"))
    chinese = json.loads(source.get(zh, "le_full_zh"))
    pack = Dictionary()
    for category, expression, minimum, effects in (
        ("skills", r"Abilities\..+_Name$", 100, False),
        ("skill_nodes", r"Skills\..+_Name$", 100, False),
        ("items", r"Item_Names\.(?:Unique_Name_|Item_(?:SubType|BaseType)_|ItemSet_\d+_Name$)", 100, False),
        ("affix_names", r"Item_Affixes\.Item_Affix_\d+_DisplayName$", 100, False),
        ("properties", r"Properties\.Property_Master_.+_Name$", 25, False),
        ("ailments", r"Ailments\..+_Name$", 25, False),
        ("endgame_names", r"(?:Monolith_Timelines\..+_Name_|MapObjects\.Dungeon_ID_)", 20, False),
        ("ability_effects", r"Abilities\..+_Description$", 100, True),
        ("ailment_effects", r"Ailments\..+_Description$", 25, True),
        ("skill_modifiers", r"Skills\..+_Stat$", 100, True),
        ("unique_effects", r"Item_Names\.Unique_Tooltip_", 25, True),
    ):
        pattern = re.compile(expression)
        selected_en = {key: clean_le(value) for key, value in english.items() if pattern.search(key) and isinstance(value, str)}
        selected_zh = {key: clean_le(chinese[key]) for key in selected_en if isinstance(chinese.get(key), str)}
        pack.add(category, (en, zh), selected_en, selected_zh, minimum=minimum, effects=effects)

    # 补充战役/终局场景地名与 NPC/首领名称，按低优先级合并以免覆盖已有技能词条。
    extra = Dictionary()
    for category, expression, minimum in (
        ("areas", r"^Scenes\.Scene_Name_(?!PersistentUI$)", 150),
        ("actors", r"^Actors\.Actor_Name_", 80),
    ):
        pattern = re.compile(expression)
        selected_en = {key: clean_le(value) for key, value in english.items() if pattern.search(key) and isinstance(value, str)}
        selected_zh = {key: clean_le(chinese[key]) for key in selected_en if isinstance(chinese.get(key), str)}
        selected_en, selected_zh = _filter_safe_names(selected_en, selected_zh)
        if category == "areas":
            selected_en, selected_zh = _expand_without_leading_the(selected_en, selected_zh)
        extra.add(category, (en, zh), selected_en, selected_zh, minimum=minimum)
    _merge_supplemental(pack, extra)
    return pack


def clean_le(value):
    value = value.replace("''", "'")
    return re.sub(r"(?:<[^>]+>|'?\{|\}'?)", "", value)


def save_pack(path: Path, payload: dict):
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        # 保留人工核对的译名、别名和来源，只刷新资料站数据。
        for field in ("name", "aliases", "fallback_terms", "overrides", "curated_sources", "curated_locale",
                      "speech_corrections", "community_aliases", "translation_variants"):
            if field in previous:
                payload[field] = previous[field]
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".glossary-", delete=False) as output:
        temporary = Path(output.name)
    try:
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def get_core_importers():
    """返回核心游戏词库抓取函数映射，避免模块导入时提前绑定状态。"""
    from functools import partial

    return {
        "poe1": partial(poe, number=1),
        "poe2": partial(poe, number=2),
        "last_epoch": last_epoch,
        "diablo4": d4,
    }


def refresh_core_game(game: str, output_dir: Path, *, source: Sources | None = None) -> dict:
    """刷新单个核心游戏词库并原子写入目标目录，返回生成的词库字典。"""
    importers = get_core_importers()
    if game not in importers:
        raise ValueError(f"未知核心游戏词库：{game}")
    pack = importers[game](source or Sources(None)).build()
    save_pack(output_dir / f"{game}.json", pack)
    return pack


def main():
    import sys

    importers = get_core_importers()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", nargs="*", metavar="游戏", help="poe1 / poe2 / last_epoch / diablo4，默认全部")
    parser.add_argument("--cache-dir", type=Path, help="可选的原始资料快照目录，已有缓存会被复用")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "backend" / "app" / "glossaries")
    args = parser.parse_args()
    games = args.game or list(importers)
    if unknown := set(games) - importers.keys():
        parser.error("未知游戏：" + ", ".join(sorted(unknown)))
    source = Sources(args.cache_dir)
    failed = False
    for game in dict.fromkeys(games):
        try:
            pack = refresh_core_game(game, args.output_dir, source=source)
            print(f"{game}：{len(pack['terms'])} 项译名、{len(pack['effects'])} 条效果", flush=True)
        except (OSError, ValueError, KeyError) as exc:
            print(f"{game} 更新失败，已保留旧词库：{exc}", file=sys.stderr, flush=True)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
