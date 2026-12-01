[CmdletBinding()]
param(
    [string]$PythonPath,
    [string]$ModelDir = "assets/model",
    [string]$DataDir = "assets/processed",
    [string]$OutputRoot = "runs",
    [ValidateSet("pretrained","original","dynamic","narrow")]
    [string[]]$Variants = @("pretrained","dynamic"),
    [ValidateRange(1,2147483647)][int]$Tokens = 20000000,
    [ValidateRange(1,2147483647)][int]$EvalTokens = 131072,
    [ValidateRange(1,4096)][int]$MicroBatch = 4,
    [ValidateRange(1,4096)][int]$BatchSequences = 32,
    [int]$Seed = 42
)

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
    if (-not $PythonPath) { throw "Specify the GPU environment with -PythonPath." }
    $train = Get-Item -LiteralPath (Join-Path $DataDir "train.bin")
    $valid = Get-Item -LiteralPath (Join-Path $DataDir "valid.bin")
    $configHash = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $ModelDir "config.json")).Hash
    $availableEval = [math]::Floor(($valid.Length / 2 - 1) / 512) * 512
    $expectedEval = [math]::Min([long]$EvalTokens, [long]$availableEval)
    $counts = @{ original = 51987968; pretrained = 51987968; dynamic = 37287424; narrow = 37293568 }
    foreach ($variant in $Variants) {
        $outDir = Join-Path $OutputRoot $variant
        $summary = Join-Path $outDir "summary.json"
        if (Test-Path -LiteralPath $summary) {
            $score = Get-Content -Raw -LiteralPath $summary | ConvertFrom-Json
            $run = Get-Content -Raw -LiteralPath (Join-Path $outDir "run.json") | ConvertFrom-Json
            $expectedTokens = if ($variant -eq "pretrained") { 0 } else { $Tokens }
            $matches = ($run.variant -eq $variant -and $run.seed -eq $Seed -and $run.tokens -eq $Tokens -and
                $run.effective_batch -eq $BatchSequences -and $run.seq_len -eq 512 -and $run.eval_tokens -eq $EvalTokens -and
                $run.config_sha256 -eq $configHash -and $run.validation.path -eq $valid.FullName -and
                $run.validation.bytes -eq $valid.Length -and $run.device -eq "cuda" -and $run.bf16 -eq $true -and
                $score.parameters -eq $counts[$variant] -and $score.tokens -eq $expectedTokens -and
                $score.eval_tokens -eq $expectedEval -and $score.val_nll -gt 0 -and [double]$score.val_nll -lt [double]::PositiveInfinity)
            if ($variant -ne "pretrained") {
                $matches = $matches -and $run.training.path -eq $train.FullName -and $run.training.bytes -eq $train.Length
            }
            if (-not $matches) { throw "Existing $variant result differs from this experiment. Choose another -OutputRoot." }
            Write-Host "Completed $variant; validation NLL $($score.val_nll)."
            continue
        }
        $parameters = @("train_experiment.py","--variant",$variant,"--out",$outDir,"--model-dir",$ModelDir,
            "--train-data",$train.FullName,"--val-data",$valid.FullName,"--tokens",$Tokens,"--eval-tokens",$EvalTokens,
            "--batch-sequences",$BatchSequences,"--micro-batch",$MicroBatch,"--seed",$Seed)
        if (Test-Path -LiteralPath (Join-Path $outDir "checkpoint.pt")) { $parameters += "--resume" }
        Write-Host "Running $variant"
        & $PythonPath @parameters
        if ($LASTEXITCODE -ne 0) { throw "$variant failed (exit $LASTEXITCODE)." }
        if (-not (Test-Path -LiteralPath $summary)) { throw "$variant produced no summary." }
    }
} finally {
    Pop-Location
}
