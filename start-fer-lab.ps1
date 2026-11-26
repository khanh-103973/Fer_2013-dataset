$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

if (Test-Path (Join-Path $RepoRoot "reports")) {
    Write-Host "[FER Lab] Dang dong bo bao cao tu reports/..." -ForegroundColor Cyan
    Push-Location (Join-Path $RepoRoot "frontend")
    npm run sync-reports
    Pop-Location
}

$VenvPython = Join-Path $RepoRoot "venv\Scripts\python.exe"
if (Test-Path $VenvPython) {
    Write-Host "[FER Lab] Dang bat API suy luan Python tai http://127.0.0.1:8000 ..." -ForegroundColor Cyan
    $ApiProcess = Start-Process -FilePath $VenvPython `
        -ArgumentList "-m", "src.api_server", "--host", "127.0.0.1", "--port", "8000" `
        -WorkingDirectory $RepoRoot `
        -PassThru
} else {
    Write-Warning "Khong tim thay venv\Scripts\python.exe. Chi khoi dong giao dien frontend."
    $ApiProcess = $null
}

try {
    Write-Host "[FER Lab] Dang bat giao dien tai http://localhost:5173 ..." -ForegroundColor Green
    Set-Location (Join-Path $RepoRoot "frontend")
    npm run dev
} finally {
    if ($ApiProcess -and -not $ApiProcess.HasExited) {
        Stop-Process -Id $ApiProcess.Id -Force -ErrorAction SilentlyContinue
    }
}
