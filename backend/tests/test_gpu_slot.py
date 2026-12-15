import threading

import pytest

from backend.app import pipeline, worker
from backend.app.gpu_slot import gpu_slot


@pytest.mark.parametrize("cancelled", [False, True])
def test_tts_waits_for_cover_and_can_be_stopped(monkeypatch, tmp_path, cancelled):
    monkeypatch.setenv("LOOTGAMEVIDEO_GPU_LOCK", str(tmp_path / "gpu.sqlite3"))
    runner = pipeline.PipelineRunner("test-task")
    waiting = threading.Event()
    stop = threading.Event()
    handled = threading.Event()
    failures = []

    monkeypatch.setattr(pipeline.database, "get_task", lambda task_id: {"stages": []})
    monkeypatch.setattr(pipeline.database, "update_task", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline.database, "update_stage", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline.database, "now_iso", lambda: "now")
    monkeypatch.setattr(worker, "is_stop_requested", lambda task_id: stop.is_set())
    monkeypatch.setattr(runner, "log", lambda message: None)
    monkeypatch.setattr(runner, "stage_message", lambda _, message: waiting.set() if message.startswith("等待 GPU") else None)
    runner._stage_handlers["tts"] = lambda task: handled.set()
    runner._stage_handlers["translate"] = lambda task: handled.set()

    def run_tts():
        try:
            runner._run_stage("tts")
        except Exception as error:
            failures.append(error)

    with gpu_slot(lambda: None, lambda: None):
        runner._run_stage("translate")
        assert handled.is_set()
        handled.clear()
        thread = threading.Thread(target=run_tts, daemon=True)
        thread.start()
        assert waiting.wait(3)
        assert not handled.is_set()
        if cancelled:
            stop.set()
            thread.join(timeout=3)
            assert not thread.is_alive()

    thread.join(timeout=3)
    assert not thread.is_alive()
    if cancelled:
        assert not handled.is_set()
        assert len(failures) == 1 and isinstance(failures[0], pipeline.PipelineStopped)
    else:
        assert not failures
        assert handled.is_set()
