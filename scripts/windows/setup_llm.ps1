# Local LLM for HAMILTON's agents on Windows: Ollama + Qwen3 (CPU only, no account, nothing leaves the laptop).
#   Double-click setup_llm.bat in the repo root, or:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\setup_llm.ps1 [-Model qwen3:1.7b] [-Also4b]
#
# 1. installs Ollama with winget if it is not installed (about 1 GB on disk)
# 2. starts the Ollama server if it is not answering on 127.0.0.1:11434
# 3. pulls the model (qwen3:1.7b about 1.4 GB; with -Also4b also qwen3:4b-instruct-2507-q4_K_M, about 2.5 GB)
# 4. benchmarks the HAMILTON agent and the handoff brief on a canned call (python -m air.hamilton.agentbench)
param(
    [string]$Model = "qwen3:1.7b",
    [switch]$Also4b,
    [switch]$SkipBench
)
$ErrorActionPreference = "Stop"
$Repo = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Repo
$env:PYTHONUTF8 = "1"

function Step($msg) { Write-Host ""; Write-Host "==> $msg" -ForegroundColor Cyan }
function Fail($msg) { Write-Host ""; Write-Host "LLM SETUP FAILED: $msg" -ForegroundColor Red; exit 1 }

function Find-Ollama {
    $cmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $p = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (Test-Path $p) { return $p }
    return $null
}

function Test-Server {
    try { Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/version" -TimeoutSec 3 | Out-Null; return $true }
    catch { return $false }
}

Step "Ollama"
$Ollama = Find-Ollama
if (-not $Ollama) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        Fail "winget not found. Install Ollama from https://ollama.com/download/windows and run this again."
    }
    winget install -e --id Ollama.Ollama --accept-package-agreements --accept-source-agreements
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "User") + ";" + [Environment]::GetEnvironmentVariable("Path", "Machine")
    $Ollama = Find-Ollama
    if (-not $Ollama) { Fail "Ollama installed but ollama.exe not found; open a new window and run this again." }
}
Write-Host "using $Ollama"

if (-not (Test-Server)) {
    Write-Host "starting the Ollama server..."
    Start-Process -FilePath $Ollama -ArgumentList "serve" -WindowStyle Hidden
    $ok = $false
    for ($i = 0; $i -lt 30; $i++) { Start-Sleep -Seconds 1; if (Test-Server) { $ok = $true; break } }
    if (-not $ok) { Fail "the Ollama server did not start on 127.0.0.1:11434" }
}
Write-Host "server answering on 127.0.0.1:11434"

Step "Model $Model"
& $Ollama pull $Model
if ($LASTEXITCODE -ne 0) { Fail "ollama pull $Model failed (network?)" }
if ($Also4b) {
    & $Ollama pull qwen3:4b-instruct-2507-q4_K_M
    if ($LASTEXITCODE -ne 0) { Fail "ollama pull qwen3:4b-instruct-2507-q4_K_M failed" }
}

$Py = Join-Path $Repo ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { Fail "run setup_windows.bat first (no .venv)" }
& $Py -c "import httpx" 2>$null
if ($LASTEXITCODE -ne 0) {
    & $Py -m pip install -r requirements-windows.txt --quiet
    if ($LASTEXITCODE -ne 0) { Fail "pip install failed (httpx)" }
}

if (-not $SkipBench) {
    Step "Benchmark (HAMILTON agent + handoff brief on a canned call)"
    & $Py -m air.hamilton.agentbench --model $Model --runs 2
    if ($LASTEXITCODE -ne 0) { Fail "agent benchmark failed; see above" }
}

Write-Host ""
Write-Host "LLM ready. In the live screen keep 'Qwen3 agents (local LLM)' ticked." -ForegroundColor Green
