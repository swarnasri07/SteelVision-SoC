param([int]$Port = 8501)
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    & .\.venv\Scripts\python.exe -m app.server --port $Port
    if ($LASTEXITCODE -ne 0) { throw "Dashboard exited with code $LASTEXITCODE." }
} finally {
    Pop-Location
}
