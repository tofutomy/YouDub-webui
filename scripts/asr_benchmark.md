# YouDub ASR 对照评测

在 Windows 上双击项目根目录的 **Benchmark-YouDub-ASR.cmd**，输入模型编号。默认用 Whisper large-v3-turbo 做对照，完成后打开 HTML。接入新的 YouDub ASR 路由并登记进后端 ASR 模型列表后，入口会自动显示它。

| 样本 | 参考 | 快测覆盖 |
| --- | --- | --- |
| Boss 速刷 200 张 Abomination 地图 | YouTube 自动字幕 | 片头约 2 分钟，覆盖已知长段漏识别 |
| 15div/HR Harvest | 人工字幕 | 开头及中后段的 PoE 术语 |
| Fire Radiant Lance Paladin | 人工字幕 | 开头的技能名和数值 |
| 100K Gold Into 1 Mirror | YouTube 自动字幕 | 04:05 附近的小数与断句 |

快测从已有的人声音轨截取五个窗口，共约 5 分 40 秒。窗口边缘延伸到相交参考字幕的边界。全片模式直接读取原人声文件，保留模型面对长输入时的上下文。每组独立进程，模型启动或推理失败后继续下一组。评测只执行 ASR，使用独立输出目录。

## 命令行

```powershell
.\Benchmark-YouDub-ASR.cmd --list-models
.\Benchmark-YouDub-ASR.cmd --model arkasr:AutoArk-AI/ARK-ASR-3B --open
.\Benchmark-YouDub-ASR.cmd --model whisper:large-v3 --case boss --full --open
.\Benchmark-YouDub-ASR.cmd --adapter new-asr=my_module:recognize_speech --case farmer --open
```

- 可重复传入 `--model` 或 `--case`。用 `--no-baseline` 只跑选中的模型。需要 WSL/Linux 的 Fun-ASR-Nano 已从名单过滤。
- 已有素材的默认目录为 `G:\FFOutput\lootGameVideo`。用 `--media-root` 或 `YOUDUB_ASR_BENCHMARK_ROOT` 指定其他目录。
- 用 `--suite` 传入另一份 JSON 清单。复制 [内置样本清单](asr_benchmark_cases.json) 的结构，填写唯一 ID、素材目录、字幕来源及秒级窗口。每项可用 `audio` 或 `vtt` 改写默认相对路径。
- `--adapter` 用于试跑本机的 Python 适配器。函数接收 `vocals_file, session, language`，返回本次目录内 `asr.json` 的路径。JSON 应有 `result.utterances`，片段包含 `text`、`start_time`、`end_time`，时间为相对输入的毫秒。适配器负责把模型结果转换为这些字段。
- 结果默认保存在 `data\asr-benchmarks` 的独立时间目录。用 `--output` 改变根目录。每组默认至少允许 180 秒，全片按两倍音频时长放宽，可用 `--timeout` 手动覆盖。首次缺少权重时，模型适配器可能自行下载。

## Windows 原生模型

这几项会出现在网页的 ASR 模型菜单和快测菜单中。先安装对应模型的权重和独立运行时，再选择模型。

```powershell
.\scripts\install-native-asr.ps1 -Model Parakeet
.\scripts\install-native-asr.ps1 -Model Granite470M -Vulkan
.\scripts\install-native-asr.ps1 -Model Granite2B -Vulkan
.\scripts\install-native-asr.ps1 -Model Cohere2 -Cuda
.\scripts\install-native-asr.ps1 -Model Cohere2Nano -Cuda
.\Benchmark-YouDub-ASR.cmd --model cohere:transcribe-2.0 --model cohere:transcribe-2.0-nano --open
```

- **Parakeet v3 INT8** 使用 Sherpa-ONNX CPU，按原生词元时间重建词和小数。当前 YouDub 选项支持英文。
- **Granite 470M** 读取 audio.cpp 的原生词时间戳。**Granite 2B** 使用 Qwen3 强制对齐器补时间戳，个别对齐失败的块会在原始结果标为 `estimated`。当前两个 Granite 选项支持英文和日文。
- **Cohere Transcribe 2.0 (2B / Nano 450M)** 使用 `audio.cpp v0.9.8+` 的 `cohere_asr2` 家族与 Q8_0 GGUF 权重（对齐头保持 F32 精度），内置 10ms 词级时间戳与自动静音分块，原生覆盖中/英/日等 14 种语言。默认优先选用已安装的 CUDA -> Vulkan -> CPU 后端，可通过 `COHERE_ASR_BACKEND`、`COHERE_ASR_TRANSCRIPT_MODE`（`verbatim`/`clean`）和 `COHERE_ASR_NUM_BEAMS` 覆盖。
- Granite 默认使用 CPU。已装 Vulkan 且本机兼容时，可在 `.env` 设置 `GRANITE_ASR_BACKEND=vulkan`。Granite 2B 可通过 `GRANITE_ASR_KEYWORDS` 传入逗号分隔的英文游戏术语。比较无提示识别时应清空该变量。
- 权重和运行时默认放在 `data\asr-models`。较大的 Granite 2B 权重约 4.6 GB。两款 Granite 使用各自的原始 checkpoint，运行时独立于 YouDub 的 Transformers 环境。

## 报告怎么读

1. **文字准确度**。先看人工字幕的归一 WER，再看自动字幕给出的回归信号。原始 WER 统一大小写和常见标点。归一 WER 再合并明确等值的拆写、缩约、英美拼法和数字写法，例如 `G G G`、`GGG`，以及 `2.5k`、`2,500`。换词、漏词、多词和原文上下文都保留。归一 WER 是翻译影响的近似值，明显冲突可以按时间码核听。
2. **漏句和覆盖**。看最长连续漏词及首尾时间。先确认字幕本身有覆盖。与参考范围重叠的 ASR 整段进入评分，避免粗时间戳把片头词截掉。这也可能把窗口边缘的额外词计为多词。短样本通过后，可用 `--full` 复查全片的上下文和片尾覆盖。
3. **断句和克隆**。看 `04:04.770` 附近的原样文本、疑似跨段小数、参考段长中位数、短参考比例及 ≥15 秒的长段数。短参考阈值读取 `VOXCPM_MIN_REFERENCE_MS`，默认 1200 毫秒。长度按 ASR 时间边界和现有切片补边估算，克隆音质由后续配音试听确认。
4. **耗时**。秒数包含适配器初始化、推理和模型释放。RTF 是秒数除以音频时长，值越小越快。同一台机器比较时，先让权重已缓存，并尽量在 GPU 空闲时运行。
