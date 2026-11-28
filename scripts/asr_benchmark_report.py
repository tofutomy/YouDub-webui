"""生成可离线阅读的 ASR 对照报告。"""

from collections import defaultdict
from html import escape
import json

from scripts.asr_benchmark_metrics import clock


def markup(value):
    return escape(str(value)) if value is not None and value != "" else "—"


def timecode(value):
    return clock(value) if value is not None else "—"


def percent(value):
    return f"{value:.1%}" if value is not None else "—"


def table(headings, rows):
    header = "".join(f"<th>{markup(title)}</th>" for title in headings)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def rollup(rows, samples):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["model_id"], row["track"]].append(row)
    for (_, track), group in grouped.items():
        ok = [r for r in group if r["status"] == "ok"]
        wers = []
        for key in ("raw", "filtered"):
            scores = [r[key] for r in ok]
            count = sum(s["reference_words"] for s in scores)
            errors = sum(s["replacements"] + s["deletions"] + s["insertions"] for s in scores)
            wers.append(percent(errors / count if count else None))
        yield [markup(group[0]["model"]), track_name(track), f'{len(ok)} / {sum(s["track"] == track for s in samples)}',
               *wers, f'{sum(r["seconds"] for r in ok):.1f}' if ok else "—"]


def track_name(track):
    return {"manual": "人工", "automatic": "自动"}[track]


def summary_row(row):
    label = [markup(row["model"]), markup(row["sample"]), track_name(row["track"])]
    seconds = f'{row["seconds"]:.1f}'
    if row["status"] != "ok":
        return [*label, markup(row.get("error", "未输出文字")), "—", "—", "—", "—", seconds, "—", "—", "—", "—", "—"]
    score = row["filtered"]
    counts = f'{score["replacements"]} / {score["deletions"]} / {score["insertions"]}'
    loss = row["longest_deleted"]
    lost = f'{loss["words"]} 词 · {timecode(loss["start_ms"])}' if loss else "—"
    n = row["reference_segments"]
    short = f'{row["short_reference_count"]}/{n} ({percent(row["short_reference_count"] / n)})' if n else "—"
    median = row["median_reference_ms"]
    return [*label, "完成", percent(row["raw"]["wer"]), percent(score["wer"]), counts, lost, seconds,
            f'{row["rtf"]:.3f}', str(n), short, f'{median / 1000:.2f}' if median is not None else "—",
            str(row["long_reference_count"])]


def range_text(first, last):
    return f"{timecode(first)} – {timecode(last)}"


def box(row):
    title = f'{markup(row["model"])} · {markup(row["sample"])}'
    fields = f'data-model="{markup(row["model_id"])}" data-case="{markup(row["sample"])}"'
    if row["status"] == "error":
        log = markup(row["error_file"])
        return (f'<details {fields}><summary>{title} · 失败</summary>'
                f'<p>{markup(row["error"])} · <a href="{log}">错误日志</a></p></details>')
    reference = range_text(row["reference_start_ms"], row["reference_end_ms"])
    hypothesis = range_text(row["asr_start_ms"], row["asr_end_ms"])
    actual = range_text(row["start_ms"], row["start_ms"] + row["audio_ms"])
    output = markup(row["asr_file"])
    raw = "".join(f' · <a href="{markup(path)}">原始识别</a>' for path in row["raw_files"])
    result = [
        f"<p>{markup(row['title'])} · {track_name(row['track'])}字幕 · 音频 {actual} · "
        f"字幕 {reference} · ASR {hypothesis} · <a href='{output}'>ASR JSON</a>{raw}</p>",
        f'<p>字幕范围外 {row["outside_reference_segments"]} 段 · 异常时间戳 '
        f'{row["invalid_timestamps"]} 段 · 克隆参考 ≥15 秒 {row["long_reference_count"]} 段。</p>',
    ]
    head = row["uncovered_head_ms"]
    tail = row["uncovered_tail_ms"]
    if head or tail:
        result.append(f"<p>字幕首尾与 ASR 边界相差 {head / 1000:.2f} 秒 / {tail / 1000:.2f} 秒。</p>")
    if loss := row["longest_deleted"]:
        gap = range_text(loss["start_ms"], loss["end_ms"])
        result.append(f'<p>最长连续漏词 {loss["words"]} 词 · {gap} · {markup(loss["text"])}</p>')
    if focus := row.get("focus"):
        result.append(f'<h3>回归位置 {timecode(focus["time_ms"])}</h3>')
        result.append(table(["来源", "原片时间", "原样文本"], (
            [label, range_text(u["start_ms"], u["end_ms"]), markup(u["text"])]
            for key, label in (("reference", "字幕"), ("asr", "ASR")) for u in focus[key]
        )))
    for split in row["decimal_splits"]:
        result.append(f'<p>疑似跨段小数 · {timecode(split["time_ms"])} · {markup(split["number"])} · {markup(split["asr"])}</p>')
    result.append(table(["字幕时间", "ASR 时间", "类别", "参考", "识别", "字幕上下文", "ASR 上下文"], (
        [timecode(e["reference_ms"]), timecode(e["asr_ms"]), f'{markup(e["type"])} · {markup(e["hint"])}',
         markup(e["reference"]), markup(e["asr"]), markup(e["reference_context"]), markup(e["asr_context"])]
        for e in row["edits"]
    )))
    return f'<details {fields}><summary>{title} · {len(row["edits"])} 处差异</summary>{"".join(result)}</details>'


def options(values):
    return "".join(f'<option value="{markup(key)}">{markup(label)}</option>' for key, label in values)


def save_report(output, data):
    (output / "report.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = data["rows"]
    samples = data.get("samples", [])
    aggregate = table(["模型", "字幕", "完成窗口", "原始 WER", "归一 WER", "秒"],
                      rollup(rows, samples))
    comparison = table(["模型", "样本", "字幕", "状态", "原始 WER", "归一 WER", "换 / 漏 / 多词",
                        "最长漏词", "秒", "RTF", "参考段数", "短参考", "参考中位秒", "参考 ≥15 秒"],
                       (summary_row(row) for row in rows))
    errors = "".join(f'<li>{markup(e["case"])} · {markup(e["error"])}</li>' for e in data["preparation_errors"])
    if data.get("interrupted"):
        errors += "<li>评测中断，报告保留已完成的组。</li>"
    status = f"<ul>{errors}</ul>" if errors else ""
    model_options = options((m["id"], m["label"]) for m in data["models"])
    case_options = options((s["sample"], s["sample"]) for s in samples)
    mode = "短样本" if data["mode"] == "quick" else "全片"
    env = data["environment"]
    path = output / "report.html"
    path.write_text(f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>YouDub ASR 评测</title>
<style>
body {{font: 15px/1.6 system-ui,sans-serif;max-width:1480px;margin:28px auto;padding:0 20px;color:#142431;background:#f5f8fa}}
h1,h2,h3,p {{margin:0 0 12px}} h2 {{margin-top:26px}}
.scroll {{overflow-x:auto;margin:0 0 16px}}
table {{width:100%;border-collapse:collapse;background:white}}
td,th {{text-align:left;vertical-align:top;padding:6px 10px;border-bottom:1px solid #dde4e9}}
th {{background:#e7edf3}} tr:nth-child(even) td {{background:#f9fbfc}}
details {{background:#fff;margin:8px 0;padding:12px;border:1px solid #d8e0e7;border-radius:5px}}
summary {{cursor:pointer;font-weight:600}} details[open] summary {{margin-bottom:10px}}
label {{display:inline-block;margin:0 12px 10px 0}} select {{padding:4px}}
a {{color:#125782}}
</style></head>
<body>
<h1>YouDub ASR 评测</h1>
<p>{mode} · {markup(data["created"])} · {markup(data["suite"])} · {markup(env["os"])} ·
Python {markup(env["python"])} · 设备设置 {markup(env["device"])} · <a href="report.json">完整 JSON</a></p>
{status}
<h2>按字幕来源汇总</h2>
<p>同一来源按参考词数加权。缺失窗口会缩小统计范围，请先比较完成数。</p>
{aggregate}
<h2>各样本表现</h2>
<p>归一 WER 忽略等值的拼写、拆写和数值写法。自动字幕或音频覆盖不全时，差异需要核听。
RTF 为 ASR 耗时除以音频时长，含模型初始化及释放。短参考阈值 {data["minimum_reference_ms"]} ms，时长按现有配音取样逻辑估算。</p>
{comparison}
<h2>带时间码的错词与断句</h2>
<label>模型 <select id="model"><option value="">全部</option>{model_options}</select></label>
<label>样本 <select id="sample"><option value="">全部</option>{case_options}</select></label>
{"".join(box(row) for row in rows)}
<script>
const selectors = [document.querySelector('#model'), document.querySelector('#sample')];
for (const selector of selectors) selector.addEventListener('change', () => {{
  const [model, sample] = selectors.map(x => x.value);
  for (const box of document.querySelectorAll('details')) {{
    box.hidden = Boolean((model && model !== box.dataset.model) || (sample && sample !== box.dataset.case));
  }}
}});
</script></body></html>
""", encoding="utf-8")
    return path
