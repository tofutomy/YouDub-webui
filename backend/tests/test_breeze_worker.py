import json
import os
import subprocess
import sys
from unittest.mock import Mock

import pytest
import soundfile as sf

from backend.app.adapters import breeze_tts
from scripts.breeze_tts_worker import INSTRUCTIONS, _select_emotion


def test_emotion_instructions():
    names = {"angry": "愤怒", "disgusted": "厌恶", "fearful": "恐惧", "happy": "高兴",
             "neutral": "中性", "sad": "难过", "surprised": "惊讶"}
    assert INSTRUCTIONS.keys() == names.keys()
    for label, name in names.items():
        result = _select_emotion({label: 0.65, "other": 0.35})
        assert result["label"] == label
        assert INSTRUCTIONS[label] == f"请用{name}的语气说这句话。"
    for label in ("other", "<unk>", "unknown"):
        assert _select_emotion({label: 0.99, "happy": 0.01})["label"] == "neutral"
    assert _select_emotion({"angry": 0.64, "sad": 0.36})["label"] == "neutral"


@pytest.mark.parametrize("phase,stage", [("emotion", "情绪识别"), ("tts", "语音合成")])
def test_stalled_worker_is_reaped(tmp_path, monkeypatch, phase, stage):
    runner = tmp_path / "stall.py"
    runner.write_text("import time\ntime.sleep(30)\n")
    monkeypatch.setattr(breeze_tts, "_WORKER_IDLE_SECONDS", 0.2)
    started = []
    spawn = subprocess.Popen

    def capture(*args, **kwargs):
        started.append(spawn(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(subprocess, "Popen", capture)
    with pytest.raises(TimeoutError, match=stage):
        breeze_tts._run_worker(sys.executable, runner, tmp_path / "request.json", phase,
                               tmp_path, [], None, None)
    assert started[0].returncode is not None


def test_completed_sentence_extends_timeout(tmp_path, monkeypatch):
    manifest = tmp_path / "request.json"
    progress = manifest.with_suffix(".progress")
    process = Mock(returncode=0)
    process.poll.side_effect = [None, None, None, 0, 0]
    monkeypatch.setattr(breeze_tts.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(breeze_tts, "time", Mock(monotonic=Mock(side_effect=[0, 500, 550, 1000])))

    def advance(timeout):
        if process.wait.call_count == 1:
            os.utime(progress, (100, 100))
        raise subprocess.TimeoutExpired("worker", timeout)

    process.wait.side_effect = advance
    breeze_tts._run_worker(sys.executable, "worker", manifest, "tts", tmp_path, [], None, None)
    process.terminate.assert_not_called()



def test_sentence_reference_uses_own_clip_without_emotion_model(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("BREEZE_TTS_RUNTIME_DIR", str(runtime))
    for name in ("source/breeze_infer/runtime.py", "source/breeze_infer/templates.py",
                 "model/config.json", "model/model.safetensors.index.json",
                 "model/audio_tokenizer/model.safetensors"):
        path = runtime / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"weight_map": {}}', encoding="utf-8")
    rows = [{"src": "First line.", "dst": "第一句。", "speaker": "spk-01"},
            {"src": "Second line.", "dst": "第二句。", "speaker": "spk-01"},
            {"src": "Third line.", "dst": "第三句。", "speaker": "spk-02"}]
    translation = tmp_path / "translation.zh.json"
    translation.write_text(json.dumps({"translation": rows}), encoding="utf-8")
    audio = [tmp_path / f"{index:04d}.wav" for index in range(1, len(rows) + 1)]
    for path in audio:
        sf.write(path, [0.1] * 1600, 16000)

    def worker(python, runner, manifest, phase, runtime, expected, progress, cancel):
        assert phase == "tts"
        request = json.loads(manifest.read_text(encoding="utf-8"))
        assert not request["use_emotion_labels"]
        assert "emotion_model" not in request
        assert [job["speaker"] for job in request["jobs"]] == list(map(str, audio))
        assert [job["reference_text"] for job in request["jobs"]] == [row["src"] for row in rows]
        for path in expected:
            sf.write(path, [0.1] * 1600, 16000)

    run_worker = Mock(side_effect=worker)
    monkeypatch.setattr(breeze_tts, "_run_worker", run_worker)
    mode = breeze_tts.BREEZE_SENTENCE_MODE
    output = breeze_tts.generate_tts(translation, tmp_path, tmp_path, target_language="zh", mode=mode)
    assert breeze_tts.generate_tts(translation, tmp_path, tmp_path, target_language="zh", mode=mode) == output
    run_worker.assert_called_once()
    assert breeze_tts.get_breeze_output_dir(tmp_path, mode=mode) == output
    with pytest.raises(ValueError, match="配音模式已更改"):
        breeze_tts.get_breeze_output_dir(tmp_path)
