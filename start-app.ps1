param([string]$CondaEnv = "D:\conda\envs\test")

$ErrorActionPreference = "Stop"
$python = Join-Path $CondaEnv "python.exe"
$packages = Join-Path $CondaEnv "livekit-deps"
if (!(Test-Path -LiteralPath $python -PathType Leaf) -or
    !(Test-Path -LiteralPath (Join-Path $packages "livekit") -PathType Container)) {
    throw "The Conda environment and LiveKit dependencies must both be installed at $CondaEnv."
}

$previousPath = $env:PYTHONPATH
$previousTemp = $env:TEMP
$previousTmp = $env:TMP
$previousCudaCache = $env:CUDA_CACHE_PATH
$env:PYTHONPATH = $packages
$funasrPackages = Join-Path $CondaEnv "funasr-deps"
if (Test-Path -LiteralPath $funasrPackages -PathType Container) {
    $env:PYTHONPATH += [IO.Path]::PathSeparator + $funasrPackages
}
$agentPackages = Join-Path $CondaEnv "agent-deps"
if (Test-Path -LiteralPath $agentPackages -PathType Container) {
    $env:PYTHONPATH += [IO.Path]::PathSeparator + $agentPackages
}
$env:TEMP = Join-Path $PSScriptRoot ".install-temp"
$env:TMP = $env:TEMP
$env:CUDA_CACHE_PATH = Join-Path $env:TEMP "cuda"
try {
    New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
    Push-Location -LiteralPath $PSScriptRoot
    try {
        & $python -m uvicorn voice.app:create_app --factory --host 127.0.0.1 --port 8000
        $result = $LASTEXITCODE
    } finally {
        Pop-Location
    }
} finally {
    $env:PYTHONPATH = $previousPath
    $env:TEMP = $previousTemp
    $env:TMP = $previousTmp
    $env:CUDA_CACHE_PATH = $previousCudaCache
}
exit $result
