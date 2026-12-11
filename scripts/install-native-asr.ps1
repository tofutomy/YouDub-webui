param(
    [ValidateSet('All', 'Parakeet', 'Granite470M', 'Granite2B', 'Cohere2', 'Cohere2Nano')]
    [string]$Model = 'All',
    [switch]$Vulkan,
    [switch]$Cuda
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw '请先安装 YouDub 后端的 Windows Python 环境。'
}
$models = Join-Path $repo 'data\asr-models'
New-Item -ItemType Directory -Force -Path $models | Out-Null

function Install-Weights([string]$RepoId, [string]$Folder, [string[]]$Files) {
    & $python -B -X utf8 -m huggingface_hub.cli.hf download $RepoId --local-dir (Join-Path $models $Folder) --include @Files
    if ($LASTEXITCODE -ne 0) { throw "模型下载失败 $RepoId。" }
}

function Download-ReleaseZip($Release, [string]$AssetName, [string]$TargetDir) {
    $asset = $Release.assets | Where-Object name -EQ $AssetName
    if (-not $asset -or $asset.digest -notmatch '^sha256:[a-f0-9]{64}$') {
        throw "未找到带有 SHA-256 的安装包 $AssetName。"
    }
    $archive = Join-Path $TargetDir $AssetName
    $expectedHash = $asset.digest.Substring(7)
    if (-not (Test-Path -LiteralPath $archive -PathType Leaf) -or
        (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expectedHash) {
        curl.exe -fLsS --retry 2 -o $archive $asset.browser_download_url
        if ($LASTEXITCODE -ne 0) { throw "运行时下载失败 $AssetName。" }
        if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expectedHash) {
            throw "运行时 SHA-256 校验失败 $AssetName。"
        }
    }
    Expand-Archive -LiteralPath $archive -DestinationPath $TargetDir -Force
}

function Install-AudioCpp([ValidateSet('cpu', 'vulkan', 'cuda')][string]$Backend) {
    $version = 'v0.9.8'
    $folder = switch ($Backend) {
        'cpu' { 'audiocpp' }
        'vulkan' { 'audiocpp-vulkan' }
        'cuda' { 'audiocpp-cuda' }
    }
    $assets = switch ($Backend) {
        'cpu' { @("audio-$version-bin-windows-x64-cpu-portable.zip") }
        'vulkan' { @("audio-$version-bin-windows-x64-vulkan-portable.zip") }
        'cuda' { @("audio-$version-bin-windows-x64-cuda12.4.zip", "audio-$version-cudart-windows-x64-cuda12.4.zip") }
    }
    $target = Join-Path $models $folder
    $cli = Join-Path $target 'audiocpp_cli.exe'
    $marker = Join-Path $target ".installed-$version"
    if ((Test-Path -LiteralPath $cli -PathType Leaf) -and
        (Test-Path -LiteralPath $marker -PathType Leaf)) { return }
    New-Item -ItemType Directory -Force -Path $target | Out-Null
    $release = Invoke-RestMethod "https://api.github.com/repos/0xShug0/audio.cpp/releases/tags/$version"
    foreach ($assetName in $assets) {
        Download-ReleaseZip $release $assetName $target
    }
    if (-not (Test-Path -LiteralPath $cli -PathType Leaf)) {
        throw "安装后未找到 audio.cpp 可执行文件 $cli。"
    }
    # 包括 CUDA 依赖在内的所有压缩包均已校验并解压。
    New-Item -ItemType File -Path $marker -Force | Out-Null
}

if ($Model -in @('All', 'Parakeet')) {
    $runtime = Join-Path $models 'sherpa-python'
    if (-not (Test-Path -LiteralPath (Join-Path $runtime 'sherpa_onnx\lib\onnxruntime.dll'))) {
        & $python -m pip install --target $runtime --upgrade 'sherpa-onnx==2.0.3'
        if ($LASTEXITCODE -ne 0) { throw 'Sherpa-ONNX 安装失败。' }
        $dll = Join-Path $runtime 'sherpa_onnx\lib\onnxruntime.dll'
        if (-not (Test-Path -LiteralPath $dll)) {
            throw "Sherpa-ONNX 配套 DLL 缺失 $dll。"
        }
    }
    Install-Weights 'csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8' 'parakeet-v3-int8' @('*.onnx', 'tokens.txt')
}
if ($Model -ne 'Parakeet') {
    Install-AudioCpp 'cpu'
    if ($Vulkan) { Install-AudioCpp 'vulkan' }
    if ($Cuda) { Install-AudioCpp 'cuda' }
}
if ($Model -in @('All', 'Granite470M')) {
    Install-Weights 'ibm-granite/granite-speech-5.0-470m-turboctc' 'granite-470m' @('*.json', 'model.safetensors')
}
if ($Model -in @('All', 'Granite2B')) {
    Install-Weights 'ibm-granite/granite-speech-5.0-2b' 'granite-2b' @('*.json', '*.txt', '*.jinja', 'model.safetensors')
    # 默认使用已有的 YouDub 对齐模型，也支持独立配置路径。
    $env:YOUDUB_NATIVE_SETUP_ROOT = $repo
    $existing = & $python -B -X utf8 -c "import sys, os; sys.path.insert(0, os.environ['YOUDUB_NATIVE_SETUP_ROOT']); from backend.app.config import MODEL_CACHE_DIR; print(MODEL_CACHE_DIR / 'models/Qwen/Qwen3-ForcedAligner-0.6B')"
    if (-not (Test-Path -LiteralPath $existing) -and -not $env:GRANITE_ASR_ALIGNER_DIR) {
        Install-Weights 'Qwen/Qwen3-ForcedAligner-0.6B' 'granite-aligner' @('*.json', '*.txt', '*.safetensors')
    }
}
if ($Model -in @('All', 'Cohere2')) {
    # Cohere Transcribe 2.0 (2B Q8_0，对齐头保持 F32 精度)
    Install-Weights 'audio-cpp/audio.cpp-gguf' 'cohere-transcribe-2' @('Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-q8_0.gguf')
}
if ($Model -in @('All', 'Cohere2Nano')) {
    # Cohere Transcribe 2.0 Nano (450M Q8_0，对齐头保持 F32 精度)
    Install-Weights 'audio-cpp/audio.cpp-gguf' 'cohere-transcribe-2' @('Cohere-Transcribe-2-GGUF/cohere-transcribe-2.0-nano-q8_0.gguf')
}
