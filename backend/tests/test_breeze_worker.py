import os
import subprocess
import sys
from unittest.mock import Mock

import pytest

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
