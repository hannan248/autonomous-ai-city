param([switch]$UsePython312)
$ErrorActionPreference = 'Stop'
$Version = if ($UsePython312) { '-3.12' } else { '-3.11' }
py $Version -m venv .venv
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.venv/Scripts/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.venv/Scripts/python -m pip install -e . pytest==8.4.1 ruff==0.12.0 notebook==7.4.3 opencv-python-headless==4.11.0.86
exit $LASTEXITCODE
