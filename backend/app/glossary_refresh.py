"""游戏术语表每日按需自动更新调度。

当某个游戏的内置术语表在当天首次被触发使用时，自动从资料站拉取并原子替换词库；
同一天内（按本机本地日期判定）若该游戏词库已更新过，则直接跳过不再重复抓取。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import importlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Callable, Literal

from .config import REPO_ROOT

log = logging.getLogger(__name__)

# 与 scripts/refresh_game_glossaries.py 及 scripts/refresh_extra_game_glossaries.py 对应的游戏分区
CORE_GAMES = frozenset({"poe1", "poe2", "last_epoch", "diablo4"})
EXTRA_GAMES = frozenset({
    "diablo2",
    "diablo3",
    "diablo_immortal",
    "grim_dawn",
    "torchlight_infinite",
    "hero_siege",
    "slormancer",
    "titan_quest2",
    "torchlight2",
    "chronicon",
})
SUPPORTED_GAMES = CORE_GAMES | EXTRA_GAMES

# 单次抓取失败后的进程内冷却时间（秒），避免同一次任务的多次阶段调用反复卡超时
DEFAULT_FAILURE_COOLDOWN_SECONDS = 600.0
_UPDATED_UTC_RE = re.compile(r'"updated_utc"\s*:\s*"([^"]+)"')
_TAIL_READ_BYTES = 8192

_state_lock = threading.Lock()
_game_locks: dict[tuple[str, str], threading.Lock] = {}
# 记录已确认在某本地日期更新过的词库：(resolved_dir, game_id) -> 本地日期
_updated_dates: dict[tuple[str, str], date] = {}
# 记录失败尝试冷却信息：(resolved_dir, game_id) -> (失败当天日期, monotonic 时间戳, 是否当日不再重试)
_failed_attempts: dict[tuple[str, str], tuple[date, float, bool]] = {}
_script_module_cache: dict[str, object] = {}


@dataclass(frozen=True)
class GlossaryRefreshResult:
    """单次词库自动更新检查的执行结果。"""

    game_id: str
    status: Literal[
        "updated",
        "skipped_fresh",
        "skipped_disabled",
        "skipped_cooldown",
        "skipped_unsupported",
        "failed",
    ]
    terms: int = 0
    effects: int = 0
    elapsed_seconds: float = 0.0
    error: str | None = None


def is_auto_refresh_enabled() -> bool:
    """检查是否启用术语表每日按需自动更新（默认开启）。"""
    raw = os.getenv("GLOSSARY_AUTO_REFRESH", "true").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def reset_refresh_state() -> None:
    """清空进程内更新缓存和失败冷却状态（主要用于单元测试）。"""
    with _state_lock:
        _updated_dates.clear()
        _failed_attempts.clear()


def _local_today(now: datetime | None = None) -> date:
    """获取当前本机时区的日期，用于“今日是否已更新”判定。"""
    current = now if now is not None else datetime.now().astimezone()
    if current.tzinfo is None:
        current = current.astimezone()
    return current.astimezone().date()


def _parse_updated_utc(raw: object) -> date | None:
    """解析词库 JSON 中的 updated_utc 字符串并转换为本机日期。"""
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone().date()


def _read_updated_local_date(path: Path) -> date | None:
    """从词库文件读取上次更新对应的本机日期，优先快速扫描文件尾部避免解析整份大 JSON。"""
    if not path.is_file():
        return None
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > _TAIL_READ_BYTES:
                handle.seek(size - _TAIL_READ_BYTES)
            tail = handle.read().decode("utf-8", errors="ignore")
        match = _UPDATED_UTC_RE.search(tail)
        if match:
            parsed = _parse_updated_utc(match.group(1))
            if parsed is not None:
                return parsed
        # 若文件并非按 key 排序写入导致 updated_utc 不在末尾，回退完整读取 JSON
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return _parse_updated_utc(payload.get("updated_utc"))
    except (OSError, ValueError):
        return None
    return None


def _get_game_lock(key: tuple[str, str]) -> threading.Lock:
    """获取指定目录与游戏维度的互斥锁，避免并发请求重复抓取同一词库。"""
    with _state_lock:
        lock = _game_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _game_locks[key] = lock
        return lock


def _load_script_module(module_name: str, filename: str):
    """安全加载 scripts 目录下的刷新脚本模块，不依赖调用方将 scripts 加入 sys.path。"""
    with _state_lock:
        cached = _script_module_cache.get(module_name)
    if cached is not None:
        return cached

    script_path = REPO_ROOT / "scripts" / filename
    try:
        module = importlib.import_module(f"scripts.{module_name}")
    except ModuleNotFoundError:
        spec = importlib.util.spec_from_file_location(f"youdub_scripts_{module_name}", script_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"无法加载词库刷新脚本：{script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

    with _state_lock:
        _script_module_cache[module_name] = module
    return module


def _refresh_game_pack(game_id: str, glossary_dir: Path) -> dict:
    """调用对应脚本的刷新入口更新单个游戏词库，返回刷新后的词库字典。"""
    if game_id in CORE_GAMES:
        module = _load_script_module("refresh_game_glossaries", "refresh_game_glossaries.py")
        return module.refresh_core_game(game_id, glossary_dir)
    if game_id in EXTRA_GAMES:
        module = _load_script_module("refresh_extra_game_glossaries", "refresh_extra_game_glossaries.py")
        return module.refresh_extra_game(game_id, glossary_dir)
    raise ValueError(f"不支持自动刷新的游戏词库：{game_id}")


def _is_in_failure_cooldown(
    key: tuple[str, str],
    today: date,
    now_monotonic: float,
    cooldown_seconds: float,
) -> bool:
    """判断指定游戏是否处于失败冷却期，避免同一任务反复卡网络超时。"""
    with _state_lock:
        attempt = _failed_attempts.get(key)
    if attempt is None:
        return False
    attempt_date, attempt_ts, skip_rest_of_day = attempt
    if attempt_date != today:
        return False
    if skip_rest_of_day:
        return True
    return (now_monotonic - attempt_ts) < cooldown_seconds


def ensure_glossary_fresh(
    game_id: str,
    *,
    glossary_dir: Path | None = None,
    now: datetime | None = None,
    cooldown_seconds: float = DEFAULT_FAILURE_COOLDOWN_SECONDS,
    on_start: Callable[[str], None] | None = None,
) -> GlossaryRefreshResult:
    """在当天首次使用某个游戏术语表时自动刷新；若今日已更新过则跳过。

    任何刷新错误都会被捕获并保留现有词库文件，不会中断调用方的翻译或校对流程。
    """
    if not is_auto_refresh_enabled():
        return GlossaryRefreshResult(game_id=game_id, status="skipped_disabled")
    if game_id not in SUPPORTED_GAMES:
        return GlossaryRefreshResult(game_id=game_id, status="skipped_unsupported")

    target_dir = glossary_dir if glossary_dir is not None else Path(__file__).with_name("glossaries")
    path = target_dir / f"{game_id}.json"
    key = (str(target_dir.resolve()), game_id)
    today = _local_today(now)

    # 快速无锁检查：内存已记录今日更新过且词库文件仍在磁盘上，直接返回
    with _state_lock:
        if _updated_dates.get(key) == today and path.is_file():
            return GlossaryRefreshResult(game_id=game_id, status="skipped_fresh")

    if _is_in_failure_cooldown(key, today, time.monotonic(), cooldown_seconds):
        return GlossaryRefreshResult(game_id=game_id, status="skipped_cooldown")

    game_lock = _get_game_lock(key)
    with game_lock:
        # 加锁后二次检查，防止并发线程重复刷新
        with _state_lock:
            if _updated_dates.get(key) == today and path.is_file():
                return GlossaryRefreshResult(game_id=game_id, status="skipped_fresh")

        if _is_in_failure_cooldown(key, today, time.monotonic(), cooldown_seconds):
            return GlossaryRefreshResult(game_id=game_id, status="skipped_cooldown")

        # 检查磁盘词库的 updated_utc（兼容服务重启、跨进程调用及手动运行刷新脚本）
        updated_date = _read_updated_local_date(path)
        if updated_date is not None and updated_date >= today:
            with _state_lock:
                _updated_dates[key] = today
                _failed_attempts.pop(key, None)
            return GlossaryRefreshResult(game_id=game_id, status="skipped_fresh")

        log.info("触发游戏术语表每日自动更新：%s", game_id)
        if on_start is not None:
            try:
                on_start(game_id)
            except Exception:
                pass

        started = time.monotonic()
        try:
            payload = _refresh_game_pack(game_id, target_dir)
        except Exception as exc:
            elapsed = time.monotonic() - started
            # 缺少 bs4 等确定性依赖缺失时，当日进程内不再重复尝试
            skip_rest_of_day = isinstance(exc, ModuleNotFoundError)
            with _state_lock:
                _failed_attempts[key] = (today, time.monotonic(), skip_rest_of_day)
            log.warning(
                "游戏术语表 %s 自动更新失败，已保留旧词库（耗时 %.1fs）：%s",
                game_id,
                elapsed,
                exc,
            )
            return GlossaryRefreshResult(
                game_id=game_id,
                status="failed",
                elapsed_seconds=elapsed,
                error=str(exc),
            )

        elapsed = time.monotonic() - started
        terms_count = len(payload.get("terms", {})) if isinstance(payload, dict) else 0
        effects_count = len(payload.get("effects", {})) if isinstance(payload, dict) else 0
        with _state_lock:
            _updated_dates[key] = today
            _failed_attempts.pop(key, None)
        log.info(
            "游戏术语表 %s 自动更新完成：%d 项译名、%d 条效果（耗时 %.1fs）",
            game_id,
            terms_count,
            effects_count,
            elapsed,
        )
        return GlossaryRefreshResult(
            game_id=game_id,
            status="updated",
            terms=terms_count,
            effects=effects_count,
            elapsed_seconds=elapsed,
        )
