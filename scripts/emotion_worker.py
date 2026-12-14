"""公共原声情绪识别独立子进程入口。

供 Breeze TTS 2 / VoxCPM2 / Drama-3 / Fun-CosyVoice3 等多款 TTS 引擎共享，
通过独立子进程执行情绪模型推理，完成后自动释放显存再交给 TTS 阶段。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# 确保直接运行 scripts/emotion_worker.py 时可导入同目录的情绪识别引擎模块
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from breeze_emotion_engines import classify_emotions


def main(manifest: Path) -> None:
    request = json.loads(manifest.read_text(encoding="utf-8"))
    engine = str(request.get("emotion_engine") or "emotion2vec")
    models = dict(request.get("emotion_models") or {})
    if not models and request.get("emotion_model"):
        models = {"model": str(request["emotion_model"])}
    jobs = list(request.get("jobs") or [])
    output_path = Path(request["output"])
    progress = manifest.with_suffix(".progress")

    print(f"正在分析每句原声的情绪（公共情绪引擎={engine}，共 {len(jobs)} 句）", flush=True)
    emotions = classify_emotions(engine, jobs, models, progress)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp = output_path.with_suffix(".partial.json")
    temp.write_text(json.dumps(emotions, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(output_path)
    progress.touch()
    print(f"原声情绪识别完成 -> {output_path}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
