param([string]$Python = 'python', [switch]$Train, [switch]$Synthesis, [switch]$RealData)
$ErrorActionPreference = 'Stop'

function Invoke-Checked {
    param([string]$Command, [string[]]$Arguments)
    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Command exited with code $LASTEXITCODE." }
}

Push-Location (Join-Path $PSScriptRoot '..')
try {
    if (-not (Test-Path .venv/Scripts/python.exe)) {
        Invoke-Checked $Python @('-m', 'venv', '.venv')
    }
    $projectPython = '.\.venv\Scripts\python.exe'
    Invoke-Checked $projectPython @('-m', 'pip', 'install', '-r', 'requirements.txt')
    Invoke-Checked $projectPython @('-m', 'pip', 'install', 'torch==2.8.0',
        '--index-url', 'https://download.pytorch.org/whl/cpu')

    $localSuite = '.tools/oss-cad-suite/bin'
    $hasSuite = (Test-Path "$localSuite/iverilog.exe") -and (Test-Path "$localSuite/vvp.exe")
    $hasPathSim = (Get-Command iverilog -ErrorAction SilentlyContinue) -and (Get-Command vvp -ErrorAction SilentlyContinue)
    $needsYosys = $Synthesis -and -not ((Test-Path "$localSuite/yosys.exe") -or
        (Get-Command yosys -ErrorAction SilentlyContinue))
    if ((-not ($hasSuite -or $hasPathSim)) -or $needsYosys) {
        New-Item -ItemType Directory -Force .tools | Out-Null
        $tag = '2026-12-20'
        $archiveName = 'oss-cad-suite-windows-x64-20261220.tgz'
        $archive = ".tools/$archiveName"
        $release = Invoke-RestMethod "https://api.github.com/repos/YosysHQ/oss-cad-suite-build/releases/tags/$tag"
        $asset = $release.assets | Where-Object name -EQ $archiveName | Select-Object -First 1
        if (-not $asset -or $asset.digest -notmatch '^sha256:[0-9a-f]{64}$') {
            throw 'Could not obtain the published OSS CAD Suite SHA-256 digest.'
        }
        $expected = $asset.digest.Substring(7)
        if (-not (Test-Path $archive) -or (Get-FileHash $archive).Hash -ne $expected) {
            Invoke-Checked 'curl.exe' @('-fL', '--retry', '2', $asset.browser_download_url, '-o', $archive)
        }
        if ((Get-FileHash $archive).Hash -ne $expected) { throw 'OSS CAD Suite digest mismatch.' }
        Invoke-Checked 'tar.exe' @('-xf', $archive, '-C', '.tools')
    }
    New-Item -ItemType Directory -Force results | Out-Null
    if ($Train -or -not ((Test-Path data/sheets.npz) -and (Test-Path models/tinycnn.pt) -and
        (Test-Path models/int8.json) -and (Test-Path models/params.hex) -and (Test-Path results/metrics.json))) {
        Invoke-Checked $projectPython @('-m', 'ml.train') | Tee-Object -FilePath results/training.log
    }
    Invoke-Checked $projectPython @('-m', 'verification.check')
    Invoke-Checked $projectPython @('-m', 'pytest', '-q') | Tee-Object -FilePath results/pytest.log
    if ($Synthesis) { Invoke-Checked $projectPython @('-m', 'synthesis.run') }
    if ($RealData) {
        Invoke-Checked $projectPython @('-m', 'ml.real_audit') | Tee-Object -FilePath results/real-audit.log
        Invoke-Checked $projectPython @('-m', 'ml.real_train') | Tee-Object -FilePath results/real-training.log
    }
} finally {
    Pop-Location
}
