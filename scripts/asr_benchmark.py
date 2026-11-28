"""用 YouDub 的 ASR 路由对固定字幕样本做独立评测。"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib import import_module
import json
import math
import os
import platform
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from time import perf_counter
import traceback
from unittest.mock import patch
import wave
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import config
from backend.app.adapters.remote_funasr_asr import requires_remote_vllm
from backend.app.task_config_schema import ASR_MODEL_OPTIONS

BASELINE = "whisper:large-v3-turbo"
SLUG = re.compile(r"[a-z0-9][a-z0-9-]*\Z")


@dataclass(frozen=True)
class Model:
    id: str
    label: str
    adapter: str | None = None


@dataclass(frozen=True)
class Sample:
    id: str
    title: str
    track: str
    audio: Path
    start_ms: int
    audio_ms: int
    reference: list
    focus_ms: int | None = None


def registered_models() -> dict[str, Model]:
    return {
        model_id: Model(model_id, record["label"]["zh"])
        for record in ASR_MODEL_OPTIONS
        if not (
            (model_id := record["value"] or BASELINE).startswith("funasr:")
            and requires_remote_vllm(model_id.split(":", 1)[1])
        )
    }


def parse_models(args, parser) -> list[Model]:
    available = registered_models()
    for spec in args.adapter:
        model_id, separator, entry = spec.partition("=")
        if (not separator or model_id in available or not SLUG.fullmatch(model_id)
                or not re.fullmatch(r"[\w.]+:\w+", entry)):
            parser.error(f"无效或重复的适配器定义 {spec!r}。格式为 模型代号=模块:函数")
        available[model_id] = Model(model_id, model_id, entry)
    if args.list_models:
        for model in available.values():
            print(f"{model.id:<42} {model.label}")
        return []
    selected = args.model
    if args.choose and not selected:
        choices = list(available)
        for i, model in enumerate(available.values(), 1):
            print(f" {i}. {model.label}")
        print(" A. 全部本机模型")
        try:
            choice = input("选择模型编号，可空格分隔，直接回车选基线。").strip().lower()
        except EOFError:
            parser.error("当前终端没有交互输入，请通过 --model 指定模型")
        if choice == "a":
            selected = choices
        elif choice:
            indices = choice.split()
            if any(not n.isdecimal() or not 1 <= int(n) <= len(choices) for n in indices):
                parser.error("请输入列表中的模型编号")
            selected = [choices[int(n) - 1] for n in indices]
    selected = selected or ([model.id for model in available.values() if model.adapter] or [BASELINE])
    ids = selected if args.no_baseline else [BASELINE, *selected]
    for model_id in ids:
        if model_id not in available:
            parser.error(f"未知模型或需要 Linux 的模型 {model_id!r}。使用 --list-models 查看本机模型")
    return [available[model_id] for model_id in dict.fromkeys(ids)]


def read_suite(path, parser, selected_cases):
    try:
        cases = json.loads(path.read_text(encoding="utf-8-sig"))["cases"]
        ids = [c["id"] for c in cases]
        if not ids or any(not SLUG.fullmatch(i) for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("样本 ID 必须唯一，由小写字母、数字和连字符组成")
        if set(selected_cases) - set(ids):
            raise ValueError(f"未知样本 {', '.join(sorted(set(selected_cases) - set(ids)))}")
        return [c for c in cases if not selected_cases or c["id"] in selected_cases]
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(f"样本清单 {path} 无效。{exc}")


def audio_duration(path):
    try:
        with wave.open(str(path), "rb") as audio:
            return round(audio.getnframes() * 1000 / audio.getframerate())
    except wave.Error:
        probe = subprocess.run(
            [config.ffprobe_binary(), "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            check=True, capture_output=True, text=True,
        )
        return round(float(probe.stdout.strip()) * 1000)


def prepare(case, media_root, output, full):
    from scripts.asr_benchmark_metrics import Unit, read_cues

    folder = media_root / case["directory"]
    audio = folder / case.get("audio", "media/audio_vocals.wav")
    subtitle = folder / case.get("vtt", "metadata/source.en.vtt")
    track = case["reference"]
    if track not in {"manual", "automatic"}:
        raise ValueError("reference 必须为 manual 或 automatic")
    cues = read_cues(subtitle.read_text(encoding="utf-8-sig"), automatic=track == "automatic")
    duration = audio_duration(audio)
    seconds = [(0, duration / 1000)] if full else case["quick"]
    if not seconds:
        raise ValueError("快测样本至少需要一个窗口")
    for index, (start_seconds, end_seconds) in enumerate(seconds, 1):
        start, end = round(start_seconds * 1000), min(round(end_seconds * 1000), duration)
        matching = [cue for cue in cues if cue.start < end and cue.end > start]
        if not (0 <= start < end) or not matching:
            raise ValueError(f"第 {index} 个窗口 {start_seconds}–{end_seconds} 秒没有可评分的音频和字幕")
        if not full:
            start = max(0, min(start, matching[0].start))
            end = min(duration, max(end, max(cue.end for cue in matching)))
        name = case["id"] if full else f'{case["id"]}-{index:02d}'
        sample_audio = audio
        if start or end != duration:
            sample_audio = output / "audio" / f"{name}.wav"
            sample_audio.parent.mkdir(parents=True, exist_ok=True)
            result = subprocess.run(
                [config.ffmpeg_binary(), "-nostdin", "-v", "error", "-n", "-ss", f"{start / 1000:.3f}",
                 "-i", str(audio), "-t", f"{(end - start) / 1000:.3f}", "-vn", "-c:a", "pcm_s16le",
                 str(sample_audio)], capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            if result.returncode:
                raise RuntimeError(result.stderr.strip() or "FFmpeg 截取音频失败")
        audio_ms = audio_duration(sample_audio)
        reference = [
            Unit(cue.text, max(0, cue.start - start), min(audio_ms, cue.end - start))
            for cue in matching if cue.start < audio_ms + start and cue.end > start
        ]
        focus = case.get("focus_seconds")
        focus_ms = round(focus * 1000) if focus is not None else None
        if focus_ms is not None and not start <= focus_ms < start + audio_ms:
            focus_ms = None
        yield Sample(name, case["title"], track, sample_audio, start, audio_ms, reference, focus_ms)


def cached_model(model_id):
    cache = Path(os.environ.get("MODELSCOPE_CACHE") or config.MODEL_CACHE_DIR)
    for folder in (cache / "models" / model_id, cache / model_id):
        if (folder / "configuration.json").is_file() and (folder / "model.pt").is_file():
            return folder
    return None


def run_registered(model, audio, session):
    from backend.app.adapters import whisper_asr
    from backend.app.pipeline import PipelineRunner

    class BenchmarkRunner(PipelineRunner):
        def stage_message(self, stage, message):
            print(f"  {message}", flush=True)

    runner = BenchmarkRunner("asr-benchmark")
    runner.artifacts.session = session
    runner.artifacts.vocals_file = audio
    task = {
        "url": "https://www.youtube.com/watch?v=00000000000",
        "asr_language": "en",
        "target_language": "zh",
        "asr_model": "" if model.id == BASELINE else model.id,
    }
    if model.id == "funasr:iic/SenseVoiceSmall":
        local = cached_model("iic/SenseVoiceSmall")
        if local is not None:
            task["asr_model"] = f"funasr:{local}"
    if model.id.startswith("whisper:"):
        env = {"WHISPER_MODEL": model.id.partition(":")[2]}
        original_recognize = whisper_asr.recognize_speech
        raw = None

        def recognize(vocals_file, output_session, language):
            loaded = whisper_asr._load_model()
            original_transcribe = loaded.transcribe

            def transcribe(*args, **kwargs):
                nonlocal raw
                raw = original_transcribe(*args, **kwargs)
                return raw

            # 保留模型原始结果，使用与生产相同的推理参数。
            with patch.object(loaded, "transcribe", new=transcribe):
                return original_recognize(vocals_file, output_session, language=language)

        with patch.dict(os.environ, env):
            try:
                with patch.object(whisper_asr, "recognize_speech", new=recognize):
                    runner._asr(task)
            finally:
                if raw is not None:
                    target = session / "metadata" / "asr.raw.whisper.json"
                    target.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    else:
        # 当前默认分支是 Whisper，接错模型 ID 时要让评测明确失败。
        with patch.object(whisper_asr, "recognize_speech", side_effect=RuntimeError(
            f"{model.id} 没有独立的 YouDub ASR 路由",
        )):
            runner._asr(task)
    return runner.artifacts.asr_file


def run_adapter(model, audio, session):
    if model.adapter is None:
        return run_registered(model, audio, session)
    module, name = model.adapter.rsplit(":", 1)
    return Path(getattr(import_module(module), name)(audio, session, language="en"))


def read_output(path, session):
    path = Path(path).resolve()
    if not path.is_relative_to(session.resolve()):
        raise ValueError("适配器的输出必须保存在这次评测的独立目录")
    utterances = json.loads(path.read_text(encoding="utf-8"))["result"]["utterances"]
    if not isinstance(utterances, list) or not utterances:
        raise ValueError("ASR 输出没有片段")
    for utterance in utterances:
        if not isinstance(utterance["text"], str):
            raise ValueError("片段 text 必须为字符串")
        for key in ("start_time", "end_time"):
            value = utterance[key]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"片段 {key} 必须为毫秒数")
            utterance[key] = round(value)
    return sorted(utterances, key=lambda u: u["start_time"])


def input_summary(sample):
    return {
        "sample": sample.id, "title": sample.title, "track": sample.track,
        "start_ms": sample.start_ms, "audio_ms": sample.audio_ms,
        "reference_start_ms": sample.start_ms + min(u.start for u in sample.reference),
        "reference_end_ms": sample.start_ms + max(u.end for u in sample.reference),
    }


def evaluate(model, sample, session, output, minimum_reference):
    from scripts.asr_benchmark_metrics import Unit, decimal_splits, score_case, segment_metrics

    row = {"model_id": model.id, "model": model.label, **input_summary(sample)}
    start = perf_counter()
    try:
        asr_path = run_adapter(model, sample.audio, session)
        row["seconds"] = round(perf_counter() - start, 3)
        raw = read_output(asr_path, session)
        row["asr_file"] = Path(asr_path).resolve().relative_to(output.resolve()).as_posix()
        row["raw_files"] = [p.relative_to(output).as_posix()
                            for p in sorted((session / "metadata").glob("asr.raw*.json"))]
        utterances = [Unit(u["text"], u["start_time"], u["end_time"]) for u in raw if u["text"].strip()]
        row.update(score_case(sample.reference, utterances, sample.start_ms))
        row.update(segment_metrics(raw, sample.audio_ms, minimum_reference))
        row["status"] = "ok" if utterances else "empty"
        row["rtf"] = row["seconds"] * 1000 / sample.audio_ms
        row["asr_start_ms"] = sample.start_ms + utterances[0].start if utterances else None
        row["asr_end_ms"] = sample.start_ms + max(u.end for u in utterances) if utterances else None
        row["uncovered_head_ms"] = max(0, row["asr_start_ms"] - row["reference_start_ms"]) if utterances else None
        row["uncovered_tail_ms"] = max(0, row["reference_end_ms"] - row["asr_end_ms"]) if utterances else None
        row["decimal_splits"] = decimal_splits(sample.reference, utterances, sample.start_ms)
        if sample.focus_ms is not None:
            nearby = sample.focus_ms - sample.start_ms
            row["focus"] = {"time_ms": sample.focus_ms}
            for key, units in (("reference", sample.reference), ("asr", utterances)):
                row["focus"][key] = [
                    {"start_ms": u.start + sample.start_ms, "end_ms": u.end + sample.start_ms, "text": u.text}
                    for u in units if u.start <= nearby + 3000 and u.end >= nearby - 3000
                ]
    except Exception as exc:
        log = session / "error.txt"
        log.write_text(traceback.format_exc(), encoding="utf-8")
        row.update(status="error", error=f"{type(exc).__name__}: {exc}",
                   error_file=log.relative_to(output).as_posix())
        row.setdefault("seconds", round(perf_counter() - start, 3))
    return row


def evaluate_isolated(model, sample, session, output, minimum_reference, timeout):
    session.mkdir(parents=True)
    request = {
        "model": asdict(model), "sample": {**asdict(sample), "audio": str(sample.audio.resolve())},
        "output": str(output), "minimum_reference_ms": minimum_reference,
    }
    (session / "request.json").write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
    log = session / "run.log"
    result = session / "result.json"
    start = perf_counter()
    try:
        with log.open("w", encoding="utf-8") as handle:
            subprocess.run(
                [sys.executable, "-B", "-u", "-X", "utf8", str(Path(__file__).resolve()), "--_worker", str(session)],
                stdout=handle, stderr=subprocess.STDOUT, check=True, timeout=timeout,
            )
        return json.loads(result.read_text(encoding="utf-8"))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        message = f"超过 {timeout:g} 秒" if isinstance(exc, subprocess.TimeoutExpired) else str(exc)
        return {"model_id": model.id, "model": model.label, **input_summary(sample),
                "status": "error", "error": message, "error_file": log.relative_to(output).as_posix(),
                "seconds": round(perf_counter() - start, 3)}


def worker(session):
    from scripts.asr_benchmark_metrics import Unit

    request = json.loads((session / "request.json").read_text(encoding="utf-8"))
    fields = request["sample"]
    fields["audio"] = Path(fields["audio"])
    fields["reference"] = [Unit(**u) for u in fields["reference"]]
    row = evaluate(Model(**request["model"]), Sample(**fields), session, Path(request["output"]),
                   request["minimum_reference_ms"])
    (session / "result.json").write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    return 0


def setup_environment(output):
    # Windows 动态编译使用独立缓存，也复用已装模型与权重。
    for key, folder in (("TORCHINDUCTOR_CACHE_DIR", "torchinductor"),
                        ("TRITON_CACHE_DIR", "triton"), ("HF_MODULES_CACHE", "hf-modules")):
        if not os.getenv(key):
            os.environ[key] = str(output.parent / "cache" / folder)
    os.environ.setdefault("MODELSCOPE_CACHE", str(config.MODEL_CACHE_DIR))
    vad_id = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"
    if os.getenv("FUNASR_VAD_MODEL", "fsmn-vad") in {"fsmn-vad", vad_id}:
        if (vad_path := cached_model(vad_id)) is not None:
            os.environ["FUNASR_VAD_MODEL"] = str(vad_path)
    cached = Path(os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "whisper" / "large-v3.pt"
    if not os.getenv("WHISPER_DOWNLOAD_ROOT") and not cached.is_file():
        # 复用此前评测下载的 large-v3 权重。
        legacy = next(iter(sorted(config.DATA_DIR.glob("asr-benchmark-*/weights/large-v3.pt"))), None)
        if legacy is not None:
            return legacy.parent
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description="用同一批英文字幕样本快速比较 YouDub ASR。")
    parser.add_argument("--model", action="append", default=[], metavar="ID", help="可重复。默认加入 Whisper turbo 对照")
    parser.add_argument("--adapter", action="append", default=[], metavar="ID=MODULE:FUNCTION", help="运行尚未登记的本地适配器")
    parser.add_argument("--no-baseline", action="store_true", help="省略自动加入的 Whisper turbo")
    parser.add_argument("--full", action="store_true", help="改为使用所选视频的全片")
    parser.add_argument("--case", action="append", default=[], help="可重复。内置样本 boss、harvest、paladin、farmer")
    parser.add_argument("--suite", type=Path, default=ROOT / "scripts" / "asr_benchmark_cases.json")
    parser.add_argument("--media-root", type=Path, default=Path(
        os.getenv("YOUDUB_ASR_BENCHMARK_ROOT", "G:/FFOutput/lootGameVideo")))
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "asr-benchmarks")
    parser.add_argument("--timeout", type=float, metavar="秒", help="每组超时，默认取 180 秒和两倍音频时长的较大值")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--choose", action="store_true", help="交互选择模型")
    parser.add_argument("--open", action="store_true", help="完成后在浏览器打开报告")
    args = parser.parse_args(argv)
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("--timeout 必须为正数")
    models = parse_models(args, parser)
    if args.list_models:
        return 0
    cases = read_suite(args.suite, parser, args.case)
    try:
        minimum_reference = int(os.getenv("VOXCPM_MIN_REFERENCE_MS", "1200"))
        if minimum_reference <= 0:
            raise ValueError
    except ValueError:
        parser.error("VOXCPM_MIN_REFERENCE_MS 必须为正整数")
    parent = args.output.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=parent))
    legacy_whisper = setup_environment(output)
    from scripts.asr_benchmark_report import save_report

    report = {
        "mode": "full" if args.full else "quick", "suite": args.suite.name,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "minimum_reference_ms": minimum_reference,
        "environment": {"os": platform.system(), "python": platform.python_version(),
                        "device": config.device()},
        "models": [{"id": model.id, "label": model.label, "adapter": model.adapter} for model in models],
        "preparation_errors": [], "rows": [],
    }
    print(f"评测目录 {output}", flush=True)
    samples = []
    for case in cases:
        try:
            samples.extend(prepare(case, args.media_root, output, args.full))
        except (OSError, ValueError, KeyError, RuntimeError, TypeError, subprocess.SubprocessError) as exc:
            report["preparation_errors"].append({"case": case["id"], "error": f"{type(exc).__name__}: {exc}"})
            print(f"样本 {case['id']} 准备失败：{exc}", flush=True)
    report["samples"] = [input_summary(sample) for sample in samples]
    total = sum(s.audio_ms for s in samples)
    print(f"{len(samples)} 个窗口，每个模型 {total / 60000:.1f} 分钟音频", flush=True)
    try:
        for index, model in enumerate(models, 1):
            for sample in samples:
                print(f"{model.label} / {sample.id}", flush=True)
                session = output / f"model-{index:02d}" / sample.id
                env = ({"WHISPER_DOWNLOAD_ROOT": str(legacy_whisper)}
                       if model.id == "whisper:large-v3" and legacy_whisper else {})
                timeout = args.timeout or max(180, 2 * sample.audio_ms / 1000)
                with patch.dict(os.environ, env):
                    row = evaluate_isolated(model, sample, session, output, minimum_reference, timeout)
                report["rows"].append(row)
                if row["status"] == "ok":
                    print(f'  {row["seconds"]:.1f} 秒 · 归一 WER {row["filtered"]["wer"]:.1%}', flush=True)
                else:
                    print(f"  {row.get('error', 'ASR 未识别出文字')}", flush=True)
            save_report(output, report)
    except KeyboardInterrupt:
        report["interrupted"] = True
    finally:
        report_path = save_report(output, report)
        print(f"评测报告 {report_path}", flush=True)
        if args.open:
            webbrowser.open(report_path.as_uri())
    return int(bool(report["preparation_errors"] or report.get("interrupted") or not samples
                    or any(row["status"] != "ok" for row in report["rows"])))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--_worker":
        raise SystemExit(worker(Path(sys.argv[2])))
    raise SystemExit(main())
