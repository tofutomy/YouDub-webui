import numpy as np
import soundfile as sf

from backend.app.adapters._source_tts_voice import source_voice_references
from backend.app.adapters.breeze_tts import BREEZE_TTS_MODE, _PERCENT, _percent_to_speech
from backend.app.adapters.indextts import INDEXTTS_MODE, INDEXTTS_SOURCE_MODE
from backend.app.pipeline import _task_diarization_mode


def test_source_voice_references_stay_with_the_confirmed_speaker(tmp_path):
    rows = [
        {"speaker": "spk-01", "src": "Speaker one's short line."},
        {"speaker": "spk-02", "src": "Speaker two's reference."},
        {"speaker": "spk-01", "src": "Speaker one's reference."},
        {"speaker": "unknown-01", "src": "Unconfirmed speaker."},
        {"speaker": "unknown-01", "src": "Another unconfirmed clip."},
    ]
    for index, seconds in enumerate([1, 5, 5, 1, 4], 1):
        sf.write(tmp_path / f"{index:04d}.wav", np.zeros(seconds * 16000), 16000)
    refs = source_voice_references(rows, tmp_path, per_speaker=True, require_transcript=True)
    assert [refs[i][0].name for i in sorted(refs)] == [
        "0003.wav", "0002.wav", "0003.wav", "0004.wav", "0005.wav",
    ]
    assert refs[1][1] == rows[2]["src"]


def test_source_modes_default_to_diarization_without_changing_preset_mode():
    assert _task_diarization_mode({"tts_mode": INDEXTTS_MODE, "speaker_diarization": "off"}) == "off"
    for mode in (INDEXTTS_SOURCE_MODE, BREEZE_TTS_MODE):
        assert _task_diarization_mode({"tts_mode": mode}) == "campplus"
        assert _task_diarization_mode({"tts_mode": mode, "speaker_diarization": "nemotron3"}) == "nemotron3"


def test_breeze_reads_percentages_in_chinese_text():
    assert _PERCENT.sub(_percent_to_speech, "我原本100%想选，12.5%也行") == "我原本百分之百想选，百分之十二点五也行"
