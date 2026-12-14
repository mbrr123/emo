# One-time setup of the EMOTE live demo on Windows 10/11 (CPU only).
#   Double-click setup_windows.bat in the repo root, or:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\setup.ps1 [-Bundles <folder>]
#
# 1. finds Python 3.12 (installs it with winget if missing)
# 2. creates .venv and installs pinned packages (requirements-windows.txt, about 350 MB download)
# 3. downloads the wav2vec2 ONNX encoder from Zenodo (about 610 MB, once)
# 4. copies the EMOTE bundles (emote_w2v2.joblib, emote_egemaps.joblib) into models\emote
#    from -Bundles, or from your Downloads folder if they are there
# 5. runs the self-test and lists microphones
# 6. installs Ollama and the Qwen3 model for HAMILTON's agents (scripts\windows\setup_llm.ps1; skip with -SkipLLM)
param(
    [string]$Bundles = "",
    [switch]$SkipModel,
    [switch]$SkipLLM
)
$ErrorActionPreference = "Stop"
$Repo = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Repo
$env:PYTHONUTF8 = "1"

function Step($msg) { Write-Host ""; Write-Host "==> $msg" -ForegroundColor Cyan }
function Fail($msg) { Write-Host ""; Write-Host "SETUP FAILED: $msg" -ForegroundColor Red; exit 1 }

function Test-Py312 {
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) { return $false }
    # Windows PowerShell 5.1 turns redirected stderr into a terminating error under "Stop".
    $ErrorActionPreference = "Continue"
    try { & py -3.12 -c "import sys" *> $null } catch { return $false }
    return ($LASTEXITCODE -eq 0)
}

Step "Python 3.12"
if (-not (Test-Py312)) {
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        Write-Host "Python 3.12 not found; installing it with winget (per-user)..."
        winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
        $env:Path = [Environment]::GetEnvironmentVariable("Path", "User") + ";" + [Environment]::GetEnvironmentVariable("Path", "Machine")
    }
    if (-not (Test-Py312)) {
        Fail "Install Python 3.12 (64-bit) from https://www.python.org/downloads/windows/ (tick 'py launcher'), then run this again."
    }
}
& py -3.12 -c "import sys, struct; print(sys.version); assert struct.calcsize('P') == 8, '64-bit Python needed'"
if ($LASTEXITCODE -ne 0) { Fail "Python 3.12 must be 64-bit." }

Step "Virtual environment (.venv)"
$Py = Join-Path $Repo ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    & py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { Fail "could not create .venv" }
}
& $Py -m pip install --upgrade pip --quiet
if ($LASTEXITCODE -ne 0) { Fail "pip upgrade failed (network?)" }

Step "Packages (pinned; torch is the CPU build, ~130 MB)"
& $Py -m pip install -r requirements-windows.txt
if ($LASTEXITCODE -ne 0) { Fail "pip install -r requirements-windows.txt failed; see the error above" }
& $Py -m pip install -e . --no-deps --quiet
if ($LASTEXITCODE -ne 0) { Fail "pip install -e . failed" }

Step "wav2vec2 emotion encoder (audEERING, Zenodo, ~610 MB, once)"
if ($SkipModel) {
    Write-Host "skipped (-SkipModel)"
} elseif (Test-Path "models\w2v2-msp-dim\model.onnx") {
    Write-Host "already present"
} else {
    & $Py -m air.emote.fetch model
    if ($LASTEXITCODE -ne 0) { Fail "model download failed; re-run setup to resume" }
}

Step "EMOTE bundles"
New-Item -ItemType Directory -Force -Path "models\emote" | Out-Null
$names = @("emote_w2v2.joblib", "emote_egemaps.joblib")
$sources = @()
if ($Bundles) { $sources += $Bundles }
$sources += (Join-Path $env:USERPROFILE "Downloads")
foreach ($n in $names) {
    foreach ($s in $sources) {
        $f = Join-Path $s $n
        if (Test-Path $f) {
            $dst = Join-Path "models\emote" $n
            if (-not (Test-Path $dst) -or ((Get-Item $f).LastWriteTime -gt (Get-Item $dst).LastWriteTime)) {
                Copy-Item $f $dst -Force
                Write-Host "copied $f"
            }
            break
        }
    }
    if (-not (Test-Path (Join-Path "models\emote" $n))) {
        Fail "models\emote\$n is missing. Download emote_w2v2.joblib and emote_egemaps.joblib into your Downloads folder (or pass -Bundles <folder>) and run setup again."
    }
}
Write-Host "bundles in models\emote"

Step "Self-test"
& $Py -m air.dashboard.selftest
if ($LASTEXITCODE -ne 0) { Fail "self-test failed; see above" }

Step "Collector voice agent: Piper voice (~63 MB) and pre-rendered lines"
& $Py -m air.voiceagent fetch
if ($LASTEXITCODE -ne 0) { Write-Host "Piper voice download failed; the agent falls back to the Windows voice." -ForegroundColor Yellow }
& $Py -m air.voiceagent prerender

Step "Microphones"
& $Py -m air.dashboard.miccheck --list

Step "Local LLM for HAMILTON's agents (Ollama + Qwen3 1.7B, ~1.4 GB)"
if ($SkipLLM) {
    Write-Host "skipped (-SkipLLM); run setup_llm.bat later. The demo runs without it on the ranker and templates."
} else {
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "setup_llm.ps1")
    if ($LASTEXITCODE -ne 0) { Write-Host "LLM setup failed; the demo still runs without it. Re-run setup_llm.bat." -ForegroundColor Yellow }
}

Write-Host ""
Write-Host "Setup done. Next:" -ForegroundColor Green
Write-Host "  mic check:   .venv\Scripts\python -m air.dashboard.miccheck   (speak for 5 s)"
Write-Host "  live screen: double-click run_demo.bat   (or .venv\Scripts\python -m air.dashboard)"
Write-Host "  benchmark:   double-click stagebench.bat (EMOTE + Qwen3 agents + supervisor on this machine)"
