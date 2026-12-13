param([string]$Python)
$ErrorActionPreference = "Stop"
Push-Location -LiteralPath $PSScriptRoot
try {
    if ((Get-Location).Drive.Name -ne "D") {
        throw "Clone or copy this project to D: before running setup."
    }
    New-Item -ItemType Directory -Path .install-temp -Force | Out-Null
    $env:TEMP = (Resolve-Path .install-temp).Path
    $env:TMP = $env:TEMP
    $env:UV_CACHE_DIR = Join-Path $PSScriptRoot ".uv-cache"
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $PSScriptRoot ".python"
    $env:UV_PROJECT_ENVIRONMENT = Join-Path $PSScriptRoot ".venv"
    $env:UV_LINK_MODE = "copy"
    $pythonOptions = @()
    if (!$Python) {
        $Python = "3.14.7"
        uv python install $Python --no-bin
        if ($LASTEXITCODE -ne 0) { throw "Managed Python setup failed." }
        $pythonOptions += "--managed-python"
    }
    uv sync --locked --no-python-downloads --python $Python --group test @pythonOptions
    if ($LASTEXITCODE -ne 0) { throw "Python dependency setup failed." }
    npm ci --no-audit --no-fund --cache (Join-Path $PSScriptRoot ".npm-cache")
    if ($LASTEXITCODE -ne 0) { throw "Frontend dependency setup failed." }
    npm run build
    if ($LASTEXITCODE -ne 0) { throw "Frontend build failed." }
    if (!(Test-Path -LiteralPath .env)) {
        Copy-Item -LiteralPath .env.example -Destination .env
    }
} finally {
    Pop-Location
}
