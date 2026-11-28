"""用 Sherpa-ONNX 推理 Parakeet v3 INT8。"""

from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np

from ._native_asr_audio import MODEL_ROOT, SAMPLE_RATE, as_ms, chunk_ranges, load_pcm, timed_sentences, write_result

MODEL_ID = "parakeet:tdt-0.6b-v3-int8"


def _recognizer():
    runtime = MODEL_ROOT / "sherpa-python"
    portable = runtime.is_dir()
    if portable:
        if os.name == "nt" and not (runtime / "sherpa_onnx/lib/onnxruntime.dll").is_file():
            raise RuntimeError("Sherpa-ONNX 的配套 DLL 缺失，请重跑原生 ASR 安装脚本。")
        sys.path.insert(0, str(runtime))
    try:
        import sherpa_onnx
    except ImportError as exc:
        raise RuntimeError("请先运行 scripts/install-native-asr.ps1 安装 Parakeet。") from exc
    finally:
        if portable:
            sys.path.pop(0)

    model = Path(os.getenv("PARAKEET_ASR_MODEL_DIR") or MODEL_ROOT / "parakeet-v3-int8")
    names = {"encoder": "encoder.int8.onnx", "decoder": "decoder.int8.onnx",
             "joiner": "joiner.int8.onnx", "tokens": "tokens.txt"}
    missing = [name for name in names.values() if not (model / name).is_file()]
    if missing:
        raise RuntimeError(f"Parakeet 权重目录 {model} 缺少 {', '.join(missing)}，请运行安装脚本。")
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        **{key: str(model / name) for key, name in names.items()},
        model_type="nemo_transducer",
        num_threads=int(os.getenv("PARAKEET_ASR_THREADS", "8")),
    )


def _word_times(tokens, timestamps, durations, offset, limit):
    words = []
    separate = False
    # Sherpa 的 Parakeet BPE 空格表示新词；小数的点和数字属于同一词。
    for token, timestamp, duration in zip(tokens, timestamps, durations, strict=True):
        token = token.replace("▁", " ")
        if not token.strip():
            separate = True
            continue
        starts_word = token[0].isspace()
        start = min(limit - 1, max(offset, offset + round(timestamp * 1000)))
        end = min(limit, max(start + 1, offset + round((timestamp + duration) * 1000)))
        # 独立空格 token 也会开启新词，后续数字没有前导空格。
        if starts_word or not words or separate:
            words.append({"text": token.strip(), "start_time": start, "end_time": end})
        else:
            words[-1]["text"] += token
            words[-1]["end_time"] = max(words[-1]["end_time"], end)
        separate = False
    return words


def recognize_speech(vocals_file: Path, session: Path, language: str) -> Path:
    if language != "en":
        raise ValueError("YouDub 当前的 Parakeet 模型选项支持英文音轨。")
    output = session / "metadata" / "asr.json"
    if output.is_file():
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    model = _recognizer()
    pcm = load_pcm(vocals_file)
    utterances = []
    chunks = []
    for begin, end in chunk_ranges(pcm):
        stream = model.create_stream()
        stream.accept_waveform(SAMPLE_RATE, pcm[begin:end].astype(np.float32) / 32768)
        model.decode_stream(stream)
        result = stream.result
        text = result.text.strip()
        tokens, stamps, durations = list(result.tokens), list(result.timestamps), list(result.durations)
        left, right = as_ms(begin), as_ms(end)
        words = _word_times(tokens, stamps, durations, left, right)
        chunks.append({"start_time": left, "end_time": right, "text": text,
                       "tokens": tokens, "timestamps": stamps, "durations": durations})
        if text and not words:
            raise RuntimeError("Parakeet 返回了文字但缺少词元时间戳。")
        utterances.extend(timed_sentences(words, text))
    raw = {"model": MODEL_ID, "backend": "sherpa-onnx/cpu", "chunks": chunks}
    return write_result(output, as_ms(len(pcm)), utterances, raw, "parakeet")
