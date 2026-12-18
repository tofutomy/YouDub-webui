"""任务配置 Schema 与校验接口单元测试。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app import database, main
from backend.app.glossary import GAMES
from backend.app.routers.tasks import update_task_config
from backend.app.task_config import TaskConfig
from backend.tests.test_settings_and_api import configure_tmp_runtime


def test_schema_covers_all_task_config_fields_and_dynamic_options(monkeypatch, tmp_path):
    """验证 Schema 覆盖 TaskConfig 全部字段，且实时同步翻译提供商和游戏术语表。"""
    configure_tmp_runtime(monkeypatch, tmp_path)
    provider_id = database.create_translate_provider(
        name="DeepSeek",
        base_url="https://api.deepseek.com/v1",
        api_key="sk-test",
        model="deepseek-chat",
        is_default=True,
    )
    client = TestClient(main.app)

    response = client.get("/api/task-config/schema")
    assert response.status_code == 200
    schema = response.json()
    assert schema["version"] == 1

    # 默认值与字段键集合必须完整覆盖 TaskConfig
    model_keys = set(TaskConfig.model_fields.keys())
    assert set(schema["defaults"].keys()) == model_keys

    all_fields = [field for stage in schema["stages"] for field in stage["fields"]]
    schema_keys = {key for field in all_fields for key in field["keys"]}
    assert schema_keys == model_keys

    by_id = {field["id"]: field for field in all_fields}
    # 翻译提供商应包含默认项和刚刚创建的 DeepSeek
    provider_values = {opt["value"] for opt in by_id["translate_provider_id"]["options"]}
    assert "" in provider_values
    assert provider_id in provider_values

    # 游戏术语表应包含 auto、none 与全部 GAMES 键
    glossary_values = {opt["value"] for opt in by_id["translation_glossary"]["options"]}
    assert {"auto", "none", *GAMES.keys()}.issubset(glossary_values)

    # 逐任务配置与仅人工配置的作用域标记准确
    assert by_id["direction"]["scope"] == "per_task"
    assert by_id["translation_glossary"]["scope"] == "per_task"
    assert by_id["stop_after_translate"]["scope"] == "manual_only"
    assert by_id["asr_model"]["scope"] == "global"
    assert schema["defaults"]["merge_short_sentences"] is True
    assert by_id["merge_short_sentences"]["default"] is True
    assert by_id["separate_mode"]["scope"] == "global"
    assert by_id["tts_mode"]["scope"] == "global"
    tts_values = {opt["value"] for opt in by_id["tts_mode"]["options"]}
    assert {"controllable_clone", "hifi_clone", "qwen3_xvec", "qwen3_icl", "indextts25",
            "breeze_voice_direction", "breeze_sentence_reference"}.issubset(tts_values)
    assert schema["defaults"]["tts_short_ref_window"] is True
    assert schema["defaults"]["drama3_long_reference"] is False
    assert by_id["drama3_long_reference"]["scope"] == "per_task"
    assert by_id["drama3_long_reference"]["type"] == "boolean"
    assert by_id["drama3_long_reference"]["visible_when"] == {"tts_mode": "drama3_emotion"}
    assert by_id["tts_short_ref_window"]["scope"] == "global"
    assert by_id["tts_short_ref_window"]["default"] is True
    assert schema["defaults"]["tts_text_normalize"] is False
    assert by_id["tts_text_normalize"]["scope"] == "global"
    assert by_id["tts_text_normalize"]["default"] is False
    assert schema["defaults"]["breeze_emotion_engine"] == "bude_whisper"
    assert by_id["breeze_emotion_engine"]["scope"] == "global"
    assert by_id["breeze_emotion_engine"]["type"] == "select"
    assert by_id["breeze_emotion_engine"]["default"] == "bude_whisper"
    breeze_engines = [opt["value"] for opt in by_id["breeze_emotion_engine"]["options"]]
    assert breeze_engines == ["emotion2vec", "bude_whisper", "bude_whisper_v12", "midashenglm", "qwen25_omni"]
    assert by_id["add_subtitles"]["scope"] == "global"
    assert schema["defaults"]["video_encoder"] == "gpu_h264"
    assert by_id["video_encoder"]["scope"] == "global"
    assert [opt["value"] for opt in by_id["video_encoder"]["options"]] == ["gpu_h264", "gpu_av1", "cpu_h264"]
    assert by_id["enhance_dubbing_audio"]["scope"] == "global"
    assert by_id["enhance_dubbing_audio"]["type"] == "select"
    assert by_id["enhance_dubbing_audio"]["default"] == "standard"
    enhance_values = [opt["value"] for opt in by_id["enhance_dubbing_audio"]["options"]]
    assert enhance_values == ["off", "standard", "strong"]
    assert schema["defaults"]["speaker_diarization"] == "off"
    assert by_id["speaker_diarization"]["scope"] == "global"
    assert by_id["speaker_diarization"]["type"] == "select"
    assert by_id["speaker_diarization"]["default"] == "off"
    diar_values = [opt["value"] for opt in by_id["speaker_diarization"]["options"]]
    assert diar_values == ["off", "campplus", "nemotron3"]


def test_merge_short_sentences_persists_default_and_task_override(monkeypatch, tmp_path):
    configure_tmp_runtime(monkeypatch, tmp_path)
    task_id = database.create_task("https://www.youtube.com/watch?v=mergechecks")
    assert database.get_task(task_id)["merge_short_sentences"] == 1

    client = TestClient(main.app)
    response = client.patch(f"/api/tasks/{task_id}/config", json={"merge_short_sentences": False})
    assert response.status_code == 200
    assert database.get_task(task_id)["merge_short_sentences"] == 0
    assert TaskConfig.from_task_dict(database.get_task(task_id)).merge_short_sentences is False

    # 短句参考音频扩窗默认开启，并支持单任务覆盖关闭
    assert database.get_task(task_id)["tts_short_ref_window"] == 1
    resp_win = client.patch(f"/api/tasks/{task_id}/config", json={"tts_short_ref_window": False})
    assert resp_win.status_code == 200
    assert database.get_task(task_id)["tts_short_ref_window"] == 0
    assert TaskConfig.from_task_dict(database.get_task(task_id)).tts_short_ref_window is False

    # TTS 词条口语化预处理默认关闭，并支持单任务覆盖开启
    assert database.get_task(task_id)["tts_text_normalize"] == 0
    assert TaskConfig.from_task_dict(database.get_task(task_id)).tts_text_normalize is False
    resp_norm = client.patch(f"/api/tasks/{task_id}/config", json={"tts_text_normalize": True})
    assert resp_norm.status_code == 200
    assert database.get_task(task_id)["tts_text_normalize"] == 1
    assert TaskConfig.from_task_dict(database.get_task(task_id)).tts_text_normalize is True

    # Breeze 自动情绪识别引擎默认为 BUD-E V1.0，支持单任务覆盖
    assert database.get_task(task_id)["breeze_emotion_engine"] == "bude_whisper"
    assert TaskConfig.from_task_dict(database.get_task(task_id)).breeze_emotion_engine == "bude_whisper"
    resp_emo = client.patch(f"/api/tasks/{task_id}/config", json={"breeze_emotion_engine": "midashenglm"})
    assert resp_emo.status_code == 200
    assert database.get_task(task_id)["breeze_emotion_engine"] == "midashenglm"
    assert TaskConfig.from_task_dict(database.get_task(task_id)).breeze_emotion_engine == "midashenglm"


def test_video_encoder_default_migration_and_task_override(monkeypatch, tmp_path):
    configure_tmp_runtime(monkeypatch, tmp_path)
    task_id = database.create_task("https://www.youtube.com/watch?v=videoencode")
    assert database.get_task(task_id)["video_encoder"] == "gpu_h264"
    with database.connect() as conn:
        conn.execute("ALTER TABLE tasks DROP COLUMN video_encoder")
    database.init_db()
    assert database.get_task(task_id)["video_encoder"] == "gpu_h264"

    update_task_config(task_id, TaskConfig(video_encoder="gpu_av1"))
    assert TaskConfig.from_task_dict(database.get_task(task_id)).video_encoder == "gpu_av1"
    with pytest.raises(ValidationError):
        TaskConfig.model_validate({"video_encoder": "unknown"})
    assert database.get_task(task_id)["video_encoder"] == "gpu_av1"


def test_legacy_task_without_emotion_engine_uses_default(monkeypatch, tmp_path):
    configure_tmp_runtime(monkeypatch, tmp_path)
    task_id = database.create_task("https://www.youtube.com/watch?v=legacyemotion")
    with database.connect() as conn:
        conn.execute("ALTER TABLE tasks DROP COLUMN breeze_emotion_engine")

    database.init_db()

    assert database.get_task(task_id)["breeze_emotion_engine"] == "bude_whisper"


def test_drama3_long_reference_defaults_off_and_persists_per_task(monkeypatch, tmp_path):
    configure_tmp_runtime(monkeypatch, tmp_path)
    task_id = database.create_task("https://www.youtube.com/watch?v=legacyDrama", tts_mode="drama3_emotion")
    with database.connect() as conn:
        conn.execute("ALTER TABLE tasks DROP COLUMN drama3_long_reference")
    database.init_db()

    assert database.get_task(task_id)["drama3_long_reference"] == 0
    assert TaskConfig.from_task_dict({}).drama3_long_reference is False
    update_task_config(task_id, TaskConfig(drama3_long_reference=True))
    saved = TaskConfig.from_task_dict(database.get_task(task_id))
    assert saved.drama3_long_reference is True
    other_id = database.create_task("https://www.youtube.com/watch?v=newDrama", tts_mode="drama3_emotion")
    assert database.get_task(other_id)["drama3_long_reference"] == 0
    recreated_id = database.create_task(
        "https://www.youtube.com/watch?v=rerunDrama", **saved.to_db_fields(),
    )
    assert database.get_task(recreated_id)["drama3_long_reference"] == 1
    update_task_config(task_id, TaskConfig(drama3_long_reference=False))
    assert database.get_task(task_id)["drama3_long_reference"] == 0


def test_validate_task_config_endpoint(monkeypatch, tmp_path):
    """验证配置校验端点能通过合法配置，并拦截非法自定义术语与语言方向。"""
    configure_tmp_runtime(monkeypatch, tmp_path)
    client = TestClient(main.app)

    ok = client.post(
        "/api/task-config/validate",
        json={
            "asr_model": "qwen3asr:Qwen/Qwen3-ASR-1.7B",
            "demucs_model": "",
            "demucs_shifts": 3,
            "filter_fillers": True,
            "merge_short_sentences": False,
            "translate_mode": "batch",
            "validate_translation": True,
            "translation_terms": "Divine Orb => 神圣石",
            "tts_mode": "hifi_clone",
            "tts_text_normalize": True,
            "add_subtitles": False,
            "enhance_dubbing_audio": False,
        },
    )
    assert ok.status_code == 200
    assert ok.json()["config"]["demucs_shifts"] == 3
    assert ok.json()["config"]["merge_short_sentences"] is False
    assert ok.json()["config"]["tts_text_normalize"] is True
    assert ok.json()["config"]["add_subtitles"] is False
    assert ok.json()["config"]["enhance_dubbing_audio"] == "off"

    strong_ok = client.post(
        "/api/task-config/validate",
        json={"enhance_dubbing_audio": "strong"},
    )
    assert strong_ok.status_code == 200
    assert strong_ok.json()["config"]["enhance_dubbing_audio"] == "strong"

    legacy_true = client.post(
        "/api/task-config/validate",
        json={"enhance_dubbing_audio": True},
    )
    assert legacy_true.status_code == 200
    assert legacy_true.json()["config"]["enhance_dubbing_audio"] == "standard"

    bad_enhance = client.post(
        "/api/task-config/validate",
        json={"enhance_dubbing_audio": "ultra"},
    )
    assert bad_enhance.status_code == 422

    # 原声分人支持新版引擎选择并兼容旧版布尔开关
    nemotron_ok = client.post(
        "/api/task-config/validate",
        json={"speaker_diarization": "nemotron3"},
    )
    assert nemotron_ok.status_code == 200
    assert nemotron_ok.json()["config"]["speaker_diarization"] == "nemotron3"

    legacy_diar_true = client.post(
        "/api/task-config/validate",
        json={"speaker_diarization": True},
    )
    assert legacy_diar_true.status_code == 200
    assert legacy_diar_true.json()["config"]["speaker_diarization"] == "campplus"

    bad_diar = client.post(
        "/api/task-config/validate",
        json={"speaker_diarization": "unknown_engine"},
    )
    assert bad_diar.status_code == 422

    # Breeze 自动情绪识别引擎支持 5 个合法枚举并拦截非法值
    for engine in ("emotion2vec", "bude_whisper", "bude_whisper_v12", "midashenglm", "qwen25_omni"):
        resp_engine = client.post("/api/task-config/validate", json={"breeze_emotion_engine": engine})
        assert resp_engine.status_code == 200
        assert resp_engine.json()["config"]["breeze_emotion_engine"] == engine

    bad_engine = client.post(
        "/api/task-config/validate",
        json={"breeze_emotion_engine": "invalid_emotion_model"},
    )
    assert bad_engine.status_code == 422

    bad_terms = client.post(
        "/api/task-config/validate",
        json={"translation_terms": "缺少分隔符"},
    )
    assert bad_terms.status_code == 422

    bad_direction = client.post(
        "/api/task-config/validate",
        json={"asr_language": "fr", "target_language": "zh"},
    )
    assert bad_direction.status_code == 422
