param(
    [ValidateSet('All', 'Parakeet', 'Granite470M', 'Granite2B')]
    [string]$Model = 'All',
    [switch]$Vulkan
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

function Install-AudioCpp([bool]$UseVulkan) {
    $backend = if ($UseVulkan) { 'vulkan' } else { 'cpu' }
    $folder = if ($UseVulkan) { 'audiocpp-vulkan' } else { 'audiocpp' }
    $target = Join-Path $models $folder
    if (Test-Path -LiteralPath (Join-Path $target 'audiocpp_cli.exe')) { return }
    New-Item -ItemType Directory -Force -Path $target | Out-Null
    $version = 'v0.9.6'
    $release = Invoke-RestMethod "https://api.github.com/repos/0xShug0/audio.cpp/releases/tags/$version"
    $name = "audio-$version-bin-windows-x64-$backend-portable.zip"
    $asset = $release.assets | Where-Object name -EQ $name
    if (-not $asset -or $asset.digest -notmatch '^sha256:[a-f0-9]{64}$') {
        throw '未找到带有 SHA-256 的 audio.cpp Windows 安装包。'
    }
    $archive = Join-Path $target $name
    curl.exe -fLsS --retry 2 -o $archive $asset.browser_download_url
    if ($LASTEXITCODE -ne 0) { throw "运行时下载失败 $name。" }
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $asset.digest.Substring(7)) {
        throw "运行时 SHA-256 校验失败 $name。"
    }
    Expand-Archive -LiteralPath $archive -DestinationPath $target -Force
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
    Install-AudioCpp $false
    if ($Vulkan) { Install-AudioCpp $true }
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
