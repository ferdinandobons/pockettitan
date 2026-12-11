# PocketTitan installer for Windows + NVIDIA. Run from the repository folder:
#   powershell -ExecutionPolicy Bypass -File scripts\install.ps1
# It checks the machine, creates .venv, installs the CUDA build of torch and the package, then runs the doctor.
# Nothing is downloaded besides Python packages; no model is downloaded.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Fail($msg) { Write-Host "STOP: $msg" -ForegroundColor Red; exit 1 }
function Ok($msg) { Write-Host "ok   $msg" -ForegroundColor Green }

# 1. NVIDIA GPU and driver
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi) { Fail "no NVIDIA driver found (nvidia-smi). PocketTitan needs an NVIDIA GPU on Windows." }
$gpu = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | Select-Object -First 1)
Ok "GPU: $gpu"

# 2. Python 3.12 or newer
$py = $null; $v = $null
foreach ($c in @(@("py", "-3.13"), @("py", "-3.12"), @("python"), @("python3"))) {
    if (-not (Get-Command $c[0] -ErrorAction SilentlyContinue)) { continue }
    $args_ = @($c | Select-Object -Skip 1) + @("-c", "import sys; print(*sys.version_info[:2], sep='.')")  # no %: pyenv's .bat shims eat it
    try { $out = (& $c[0] @args_ 2>$null | Select-Object -Last 1) } catch { $out = $null }
    if ($out -match '^\d+\.\d+$' -and [version]$out -ge [version]"3.12") { $py = $c; $v = $out; break }
}
if (-not $py) { Fail "Python 3.12 or newer not found. Install it from https://www.python.org/downloads/ (tick 'Add to PATH')." }
Ok "Python: $($py -join ' ') ($v)"

# 3. C++ compiler (a small CPU kernel is compiled on first use)
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vc = $false
if (Test-Path $vswhere) { $vc = [bool](& $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath) }
if (-not $vc) { Write-Host "WARN Visual Studio Build Tools (C++ workload) not found: install them from https://visualstudio.microsoft.com/visual-cpp-build-tools/ before the first run." -ForegroundColor Yellow }
else { Ok "C++ build tools found" }

# 4. Virtual environment and packages
if (-not (Test-Path ".venv\Scripts\python.exe")) { $pa = @($py | Select-Object -Skip 1) + @("-m", "venv", ".venv"); & $py[0] @pa }
$vpy = ".venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip --quiet
& $vpy -m pip install "torch==2.9.1" --index-url https://download.pytorch.org/whl/cu130
if ($LASTEXITCODE -ne 0) { Fail "the CUDA build of torch did not install (see above); check the internet connection and the NVIDIA driver" }
& $vpy -m pip install ".[cuda]"
if ($LASTEXITCODE -ne 0) { Fail "pip install failed (see above)" }
Ok "installed"

# 5. The doctor: machine check and disk speed (no model needed)
& ".venv\Scripts\pockettitan.exe" doctor --disk-test
Write-Host ""
Write-Host "Next: download a model (see README, 'Pick a model'), then:" -ForegroundColor Cyan
Write-Host "  .venv\Scripts\activate"
Write-Host "  pockettitan pack --model models\MODEL"
Write-Host "  pockettitan chat --model models\MODEL"
