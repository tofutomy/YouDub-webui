"""覆盖评测中容易误判的字幕和错词场景。"""

import json
from pathlib import Path
import wave

from scripts.asr_benchmark import main, registered_models
from scripts.asr_benchmark_metrics import Unit, decimal_splits, read_cues, score_case


def test_equivalent_spellings_still_preserve_decimal_and_negation_errors():
    reference = [Unit("GGG didn't charge 2.5 k gold", 0, 1500)]
    equivalent = [Unit("G G G did not charge 2,500 gold", 0, 1500)]
    error = [Unit("G G G did charge 25,000 gold", 0, 1500)]

    scores = score_case(reference, equivalent, 0)
    assert scores["raw"]["wer"] > 0
    assert scores["filtered"]["wer"] == 0
    edits = score_case(reference, error, 0)["edits"]
    assert {(edit["reference"], edit["asr"]) for edit in edits} == {("not", ""), ("2500", "25000")}


def test_decimal_crossing_asr_segments_remains_visible():
    reference = [Unit("for 2.5 k gold?", 700, 1500)]
    split = [Unit("for 2.", 0, 800), Unit("5 k gold?", 800, 1500)]
    combined = [Unit("for 2.5k gold?", 0, 1500)]

    assert score_case(reference, split, 244000)["filtered"]["wer"] > 0
    assert decimal_splits(reference, split, 244000) == [
        {"time_ms": 244000, "number": "2.5", "asr": "for 2. │ 5 k gold?"},
    ]
    assert not decimal_splits(reference, combined, 244000)


def test_scoring_keeps_head_of_whole_asr_segment_overlapping_subtitles():
    reference = [Unit("the opening is present", 4000, 5000)]
    hypothesis = [Unit("the opening is present", 0, 30000), Unit("unrelated", 31500, 32000)]

    score = score_case(reference, hypothesis, 0)
    assert score["filtered"]["wer"] == 0
    assert score["outside_reference_segments"] == 1


def test_remove_rolling_lines_after_youtube_placeholder():
    subtitle = (
        "WEBVTT\n\n00:00:01.000 --> 00:00:02.000 align:start position:0%\n"
        " \n"
        "the first line\n\n"
        "00:00:02.000 --> 00:00:03.000\n"
        "the first line\n"
        "the second line\n"
    )
    assert [cue.text for cue in read_cues(subtitle, automatic=True)] == [
        "the first line", "the second line",
    ]


def synthetic_asr(vocals_file: Path, session: Path, language: str) -> Path:
    assert language == "en" and vocals_file.is_file()
    target = session / "metadata" / "asr.json"
    target.parent.mkdir()
    utterances = [{"text": "G G G <script>wrong</script>", "start_time": 0, "end_time": 1000}]
    target.write_text(json.dumps({"result": {"utterances": utterances}}), encoding="utf-8")
    return target


def test_custom_adapter_run_generates_a_report_with_only_successful_combinations_scored(tmp_path):
    assert all("Nano" not in model for model in registered_models())
    case = tmp_path / "sample"
    case.mkdir()
    with wave.open(str(case / "speech.wav"), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(32000))
    subtitle = case / "captions.vtt"
    original = "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nGGG right\n"
    subtitle.write_text(original, encoding="utf-8")
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps({"cases": [
        {"id": "sample", "title": "Sample", "directory": "sample", "reference": "manual",
         "quick": [[0, 1]], "audio": "speech.wav", "vtt": "captions.vtt"},
    ]}), encoding="utf-8")

    output = tmp_path / "runs"
    result = main([
        "--adapter", "bad=bad_module:broken",
        "--adapter", "synthetic=backend.tests.test_asr_benchmark:synthetic_asr",
        "--no-baseline", "--full", "--suite", str(suite), "--media-root", str(tmp_path), "--output", str(output),
    ])
    report_file, = output.glob("*/report.json")
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["mode"] == "full" and report["samples"][0]["audio_ms"] == 1000
    rows = report["rows"]
    assert result == 1
    assert [row["status"] for row in rows] == ["error", "ok"]
    assert (report_file.parent / rows[1]["asr_file"]).is_file()
    assert "&lt;script&gt;wrong&lt;/script&gt;" in report_file.with_suffix(".html").read_text(encoding="utf-8")
    assert subtitle.read_text(encoding="utf-8") == original
