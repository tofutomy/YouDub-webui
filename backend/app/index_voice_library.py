"""IndexTTS 音色目录和本地参考导入。"""

from __future__ import annotations

import io
import json
import re
import threading
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import soundfile as sf

from .adapters.youtube_assets import _save

MAX_REFERENCE_BYTES = 16 * 1024 * 1024
_REFERENCE_NAME = re.compile(r"speaker-(male|female)--([a-z]+--[a-z0-9_]+)\.wav")
_IMPORT_LOCK = threading.Lock()
_SAMPLE_PATHS = {
    "portal.volccdn.com": "/obj/volcfe/cloud-universal-doc/",
    "help-static-aliyun-doc.aliyuncs.com": "/file-manage-files/zh-CN/",
}


class OfficialSampleUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _library() -> tuple[list[dict], dict[str, dict]]:
    sources = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
    groups, entries = [], {}
    for source_id, source in sources.items():
        voices = []
        for item in source["voices"]:
            catalog_id = f"{source_id}--{item['id']}"
            voice = {**item, "catalog_id": catalog_id}
            voices.append(voice)
            entries[catalog_id] = voice
        groups.append({"id": source_id, "name": source["name"], "url": source["url"], "voices": voices})
    return groups, entries


def list_sources() -> list[dict]:
    return _library()[0]


def local_voice_display(path: Path) -> dict:
    match = _REFERENCE_NAME.fullmatch(path.name)
    if match:
        voice = _library()[1].get(match[2])
        if voice and voice["group"] == match[1]:
            return {"name": voice["name"], "catalog_id": voice["catalog_id"]}
    return {"name": path.stem}


def _fetch_official_sample(url: str) -> bytes:
    parsed = urlsplit(url)
    prefix = _SAMPLE_PATHS.get(parsed.netloc)
    if parsed.scheme != "https" or not prefix or not parsed.path.startswith(prefix):
        raise OfficialSampleUnavailable("该音色没有可直接读取的官方样音。")
    try:
        # 只读取目录里公开的样音地址。遇到重定向或访问限制时交给本地上传入口。
        with httpx.stream("GET", url, follow_redirects=False, timeout=10.0) as response:
            response.raise_for_status()
            content = bytearray()
            for chunk in response.iter_bytes(chunk_size=65_536):
                if len(content) + len(chunk) > MAX_REFERENCE_BYTES:
                    raise OfficialSampleUnavailable("官方样音超过 16 MB，请选择较短的本地参考。")
                content.extend(chunk)
    except httpx.HTTPError as exc:
        raise OfficialSampleUnavailable("无法读取官方样音，请重试或使用本地参考。") from exc
    return bytes(content)


def _encode_reference(content: bytes) -> bytes:
    if not content or len(content) > MAX_REFERENCE_BYTES:
        raise ValueError("参考音频为空或超过 16 MB。")
    encoded = io.BytesIO()
    try:
        # 检查真实格式和解码体积，再转为 IndexTTS 使用的 PCM WAV。
        with sf.SoundFile(io.BytesIO(content)) as source:
            if source.format not in {"WAV", "WAVEX", "MP3", "MPEG"}:
                raise ValueError("请选择 WAV 或 MP3 格式的参考音频。")
            if not 0 < source.frames * source.channels <= 8_000_000:
                raise ValueError("参考音频为空或过长，请选择较短的单人片段。")
            samples = source.read(dtype="float32")
            if len(samples) == 0:
                raise ValueError("参考音频没有可用音频帧。")
            sf.write(encoded, samples, source.samplerate, format="WAV", subtype="PCM_16")
    except (OSError, RuntimeError) as exc:
        raise ValueError("无法读取该音频，请检查文件是否完整。") from exc
    return encoded.getvalue()


def add_local_reference(runtime: Path, catalog_id: str, content: bytes | None = None) -> dict:
    voice = _library()[1][catalog_id]
    name = f"speaker-{voice['group']}--{catalog_id}.wav"
    if not _REFERENCE_NAME.fullmatch(name):
        raise ValueError("该音色的目录 ID 无法用作本地参考。")
    target = runtime / name
    if not target.is_file():
        if content is None:
            try:
                encoded = _encode_reference(_fetch_official_sample(voice["sample_url"]))
            except ValueError as exc:
                raise OfficialSampleUnavailable("官方样音不能用作参考，请上传本地音频。") from exc
        else:
            encoded = _encode_reference(content)
        # 两个请求同时添加时只保留先保存的一份，避免改变已排入优先级的参考。
        with _IMPORT_LOCK:
            if not target.is_file():
                _save(target, encoded)
    return {"id": name, "group": voice["group"], **local_voice_display(target)}
