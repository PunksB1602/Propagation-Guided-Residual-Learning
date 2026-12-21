# Final pre-experiment preflight for ICASSP Task 1 seed 11 (WallPath-PI).
# Verifies repo cleanliness, environment, tests, data, readiness, and leakage
# before the long final training run. Does NOT train unless -RunTraining.
[CmdletBinding()]
param(
    [switch]$AllowDirty,
    [switch]$ConvertIfMissing,
    [switch]$RunTraining,

    # Deliberately invokes a failing native command to verify fail-closed
    # behaviour. This mode performs no project work.
    [switch]$TestFailClosed
)

$ErrorActionPreference = "Stop"

$config = "configs/config_icassp2025_task1_final_sparse_seed11.yaml"
$rawRoot = "data\icassp2025_indoor_raw"
$convRoot = "data\icassp2025_indoor_converted_task1_full"
$auditDir = "results\leakage_audit\pre_final_seed11"
$py = "python"

function Step {
    param([Parameter(Mandatory = $true)][string]$Message)

    Write-Host "==== $Message ====" -ForegroundColor Cyan
}

function Invoke-Native {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$Arguments = @()
    )

    & $FilePath @Arguments
    $exitCode = $LASTEXITCODE

    if ($exitCode -ne 0) {
        $displayCommand = "$FilePath $($Arguments -join ' ')".Trim()
        throw (
            "Native command failed with exit code ${exitCode}: " +
            $displayCommand
        )
    }
}

if ($TestFailClosed) {
    Step "Fail-closed self-test"

    Invoke-Native `
        -FilePath $py `
        -Arguments @(
            "-c",
            "import sys; sys.exit(23)"
        )

    throw "Fail-closed self-test unexpectedly continued."
}

# 1. Clean working tree unless explicitly allowed.
if (-not $AllowDirty) {
    $dirtyLines = @(
        Invoke-Native `
            -FilePath "git" `
            -Arguments @(
                "status",
                "--short"
            )
    )

    if ($dirtyLines.Count -gt 0) {
        $dirtyText = $dirtyLines -join [Environment]::NewLine

        throw (
            "Working tree is dirty. Commit/stash changes or pass " +
            "-AllowDirty.`n$dirtyText"
        )
    }
}

# 2. Required raw data and configuration.
if (-not (Test-Path -LiteralPath $rawRoot -PathType Container)) {
    throw "Missing raw data: $rawRoot"
}

if (-not (Test-Path -LiteralPath $config -PathType Leaf)) {
    throw "Missing config: $config"
}

Step "Python version"
Invoke-Native `
    -FilePath $py `
    -Arguments @("--version")

Step "Byte-compile"
Invoke-Native `
    -FilePath $py `
    -Arguments @(
        "-m",
        "compileall",
        "-q",
        "src",
        "scripts",
        "tests"
    )

Step "Unit tests"
Invoke-Native `
    -FilePath $py `
    -Arguments @(
        "-m",
        "pytest",
        "-q"
    )

# 3. Converted Task 1 data.
if (-not (Test-Path -LiteralPath $convRoot -PathType Container)) {
    Write-Host "Converted Task 1 data missing. Convert with:" `
        -ForegroundColor Yellow

    Write-Host (
        "  $py scripts/converters/convert_icassp2025_indoor.py " +
        "--raw-root $rawRoot --task 1 --out-root $convRoot --overwrite"
    )

    if ($ConvertIfMissing) {
        Step "Converting Task 1"

        Invoke-Native `
            -FilePath $py `
            -Arguments @(
                "scripts/converters/convert_icassp2025_indoor.py",
                "--raw-root",
                $rawRoot,
                "--task",
                "1",
                "--out-root",
                $convRoot,
                "--overwrite"
            )
    }
    else {
        throw "Pass -ConvertIfMissing to convert, or convert manually."
    }
}

# 4. Canonical B1-B20 / B21-B25 split inside the converted root.
# The split is always refreshed.
Step "Refreshing canonical split"

Invoke-Native `
    -FilePath $py `
    -Arguments @(
        "scripts/make_internal_split.py",
        "--config",
        $config
    )

Write-Host "Canonical B1-B20 / B21-B25 split refreshed." `
    -ForegroundColor Green

Step "Readiness"

Invoke-Native `
    -FilePath $py `
    -Arguments @(
        "scripts/verify_repo_ready.py",
        "--config",
        $config,
        "--max-files",
        "5"
    )

Step "Leakage audit"

Invoke-Native `
    -FilePath $py `
    -Arguments @(
        "scripts/analysis/audit_leakage.py",
        "--config",
        $config,
        "--out-dir",
        $auditDir,
        "--max-samples",
        "50",
        "--max-feature-pixels",
        "2000"
    )

$auditTxt = Join-Path $auditDir "leakage_audit.txt"

if (-not (Test-Path -LiteralPath $auditTxt -PathType Leaf)) {
    throw "Leakage audit did not create the expected report: $auditTxt"
}

Get-Content -LiteralPath $auditTxt

$overallPass = Select-String `
    -LiteralPath $auditTxt `
    -Pattern '^\s*OVERALL:\s*PASS\s*$' `
    -Quiet

if (-not $overallPass) {
    throw (
        "Leakage audit report does not contain an exact " +
        "OVERALL: PASS result."
    )
}

Write-Host "`nPreflight PASS. Final seed11 training command:" `
    -ForegroundColor Green

Write-Host "  $py scripts/train.py --config $config"

if ($RunTraining) {
    Step "Training seed11"

    Invoke-Native `
        -FilePath $py `
        -Arguments @(
            "scripts/train.py",
            "--config",
            $config
        )
}
else {
    Write-Host (
        "(Pass -RunTraining to start training. " +
        "Run seed11 first; then seed22/seed33.)"
    ) -ForegroundColor Yellow
}
