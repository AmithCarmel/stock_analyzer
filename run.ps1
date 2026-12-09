# Launches the dashboard with Ollama running inside WSL.
# WSL shuts itself down a few seconds after its last process exits, which also
# stops the Ollama service. This keeps WSL alive while the app runs.
#
# Usage:  .\run.ps1                      (default model: llama3.2)
#         .\run.ps1 -Model qwen2.5:7b

param(
    [string]$Distro = "Ubuntu-22.04",
    [string]$Model  = "llama3.2"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "Starting WSL ($Distro) and keeping it alive..."
$keepAlive = Start-Process wsl.exe -ArgumentList "-d", $Distro, "--", "sleep", "infinity" -WindowStyle Hidden -PassThru

try {
    Write-Host -NoNewline "Waiting for Ollama"
    $ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        try { Invoke-RestMethod "http://[::1]:11434/api/tags" -TimeoutSec 2 | Out-Null; $ready = $true; break }
        catch { Write-Host -NoNewline "."; Start-Sleep -Seconds 1 }
    }
    Write-Host ""
    if (-not $ready) { throw "Ollama did not respond. In WSL run: sudo systemctl start ollama" }
    Write-Host "Ollama is up. Model: $Model"

    $env:OLLAMA_URL   = "http://[::1]:11434"
    $env:OLLAMA_MODEL = $Model
    & .\.venv\Scripts\streamlit.exe run app.py
}
finally {
    if ($keepAlive -and -not $keepAlive.HasExited) { Stop-Process -Id $keepAlive.Id -Force }
}
