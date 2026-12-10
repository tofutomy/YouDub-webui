import json
from pathlib import Path
from unittest.mock import patch

import pytest
import soundfile as sf

from backend.app import database
from backend.app.adapters import indextts
from backend.app.pipeline import PipelineRunner


def test_indextts_route_preserves_fixed_voice_and_isolates_emotion_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(database, "get_setting", lambda key, default: default)
    runtime = tmp_path / "runtime"
    engine = runtime / "engine" / ".venv"
    for relative in ("Scripts/python.exe", "bin/python"):
        executable = engine / relative
        executable.parent.mkdir(parents=True)
        executable.touch()
    weights = runtime / "checkpoints"
    weights.mkdir()
    for name in ("config.yaml", "gpt.pth"):
        (weights / name).touch()
    speaker = runtime / "speaker.wav"
    sf.write(speaker, [0.1] * 320, 16000)
    monkeypatch.setenv("INDEXTTS_RUNTIME_DIR", str(runtime))
    monkeypatch.delenv("INDEXTTS_SPEAKER_WAV", raising=False)

    session = tmp_path / "session"
    vocals = session / "segments" / "vocals"
    vocals.mkdir(parents=True)
    reference = vocals / "0001.wav"
    sf.write(reference, [0.1] * 160, 16000)
    translation = session / "translation.json"
    translation.write_text(json.dumps({"translation": [{"dst": "你好"}, {"dst": ""}]}), encoding="utf-8")
    task = {"url": "https://www.youtube.com/watch?v=example0001", "target_language": "zh", "tts_mode": "indextts25"}

    manifests = []

    def simulate_inference(python, engine, manifest, runtime, total, progress_callback, check_cancelled):
        request = json.loads(manifest.read_text(encoding="utf-8"))
        manifests.append(request)
        for job in request["jobs"]:
            sf.write(Path(job["output"]), [0.1] * 160, 16000)

    monkeypatch.setattr(indextts, "_run_inference", simulate_inference)
    with patch.object(PipelineRunner, "stage_message"), patch.object(PipelineRunner, "stage_progress"):
        runner = PipelineRunner("example")
        runner.artifacts.session = session
        runner.artifacts.translation_file = translation
        runner.artifacts.vocals_dir = vocals
        monkeypatch.setenv("INDEXTTS_EMO_ALPHA", "0")
        runner._tts(task)
        neutral = runner.artifacts.tts_dir
        monkeypatch.setenv("INDEXTTS_EMO_ALPHA", "0.7")
        runner._tts(task)
        expressive = runner.artifacts.tts_dir
        runner._tts(task)

    assert expressive != neutral
    assert expressive == indextts.get_indextts_output_dir(session)
    assert len(manifests) == 2
    for request, alpha in zip(manifests, (0, 0.7)):
        assert request["speaker"] == str(speaker)
        assert request["alpha"] == alpha
        assert request["language"] == "ZH"
        assert request["jobs"][0]["emotion_audio"] == str(reference)
        assert request["jobs"][1]["emotion_audio"] is None
    assert sorted(path.name for path in expressive.iterdir()) == ["0001.wav", "0002.wav"]

    with pytest.raises(ValueError, match="0 到 1"):
        monkeypatch.setenv("INDEXTTS_EMO_ALPHA", "1.5")
        indextts.generate_tts(translation, vocals, session, target_language="zh")
