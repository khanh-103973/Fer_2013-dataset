$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

$ApiHost = if ($env:FER_API_HOST) { $env:FER_API_HOST } else { "127.0.0.1" }
$ApiPort = if ($env:FER_API_PORT) { $env:FER_API_PORT } else { "8000" }
$ApiBaseUrl = "http://${ApiHost}:${ApiPort}"

if (Test-Path (Join-Path $RepoRoot "reports")) {
    Write-Host "[FER Lab] Dang dong bo bao cao tu reports/..." -ForegroundColor Cyan
    Push-Location (Join-Path $RepoRoot "frontend")
    npm run sync-reports
    Pop-Location
}

$VenvPython = Join-Path $RepoRoot "venv\Scripts\python.exe"
if (-not $env:VITE_API_BASE_URL -and -not (Test-Path "frontend/.env")) {
    $env:VITE_API_BASE_URL = $ApiBaseUrl
}
if (Test-Path $VenvPython) {
    Write-Host "[FER Lab] Dang bat API suy luan Python tai $ApiBaseUrl ..." -ForegroundColor Cyan
    $ApiProcess = Start-Process -FilePath $VenvPython `
        -ArgumentList "-m", "src.api_server", "--host", $ApiHost, "--port", $ApiPort `
        -WorkingDirectory $RepoRoot `
        -WindowStyle Hidden `
        -PassThru
} else {
    Write-Warning "Khong tim thay venv\Scripts\python.exe. Chi khoi dong giao dien frontend."
    $ApiProcess = $null
}

try {
    if ($ApiProcess) {
        $deadline = [DateTime]::UtcNow.AddSeconds(30)
        $health = $null
        do {
            try {
                $health = Invoke-RestMethod -Uri "$ApiBaseUrl/api/health" -TimeoutSec 2
                if ($health.status -eq "ok") { break }
            } catch {
                Start-Sleep -Milliseconds 300
            }
        } while (-not $ApiProcess.HasExited -and [DateTime]::UtcNow -lt $deadline)
        if (-not $health -or $health.status -ne "ok") {
            Write-Warning "API Python chua san sang. Giao dien van co the mo de xem bao cao."
        }
    }
    Write-Host "[FER Lab] Dang bat giao dien tai http://localhost:5173 ..." -ForegroundColor Green
    Set-Location (Join-Path $RepoRoot "frontend")
    npm run dev
} finally {
    if ($ApiProcess -and -not $ApiProcess.HasExited) {
        Stop-Process -Id $ApiProcess.Id -Force -ErrorAction SilentlyContinue
    }
}
