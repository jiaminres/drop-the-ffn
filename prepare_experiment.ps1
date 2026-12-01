[CmdletBinding()]
param([string]$PythonPath)

$ErrorActionPreference = "Stop"
Push-Location -LiteralPath $PSScriptRoot
try {
    if (-not $PythonPath) {
        $PythonPath = @(
            (Join-Path $PSScriptRoot ".venv/Scripts/python.exe")
            (Join-Path $PSScriptRoot ".venv/bin/python")
            (Get-Command python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source)
        ) | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) } | Select-Object -First 1
    }
    if (-not $PythonPath) {
        throw "Specify the training environment with -PythonPath."
    }

    & $PythonPath (Join-Path $PSScriptRoot "download_assets.py")
    if ($LASTEXITCODE -ne 0) { throw "TinyStories download failed. Rerun this command to resume." }
    & $PythonPath (Join-Path $PSScriptRoot "prepare_data.py")
    if ($LASTEXITCODE -ne 0) { throw "Data preprocessing failed." }
    Write-Host "Ready: assets/processed/train.bin and valid.bin"
} finally {
    Pop-Location
}
