<#
.SYNOPSIS
  Stage runner for the retrospective log-distance controls.

.DESCRIPTION
  Run one stage at a time, in this order, and check the output of each stage before
  starting the next. No stage overwrites anything: each refuses to start when its
  output already exists, and each later stage refuses to start until the earlier
  checks have passed. Temporary files go to data\smoke_r3 (git-ignored) and logs to
  logs\phycom_r3 (git-ignored).

    rebuild-data    unpack the raw archive (-Unpack) or check an unpacked copy against it,
                    convert with the documented commands (docs\RUN_COMMANDS.md) and
                    recreate the B1-B20 / B21-B25 splits
    verify-data     compare the rebuilt maps with the archived records
    extract-models  extract three archived models and their run summaries from the 7z archives
    verify-rows     rebuild the Task 1 training rows, check archived models, write fingerprints
    replay          replay the archived seed-11 log-distance model on rebuilt maps
    smoke-inputs    create smoke subsets, smoke configs and a smoke plan
    status          list the planned runs and their state
    run             run planned runs, each as its own process (-Run <id>[,<id> ...] or -Run all)
    check           post-run checks of all runs of the plan that exist
    summarize       write results\phycom_logdistance_controls_summary

.EXAMPLE
  .\scripts\run_phycom_r3_logdistance_controls.ps1 -Stage status
  .\scripts\run_phycom_r3_logdistance_controls.ps1 -Stage run -Run direct_seed11_train
  .\scripts\run_phycom_r3_logdistance_controls.ps1 -Stage run -Plan data\smoke_r3\smoke\smoke_plan.json -Run all
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('rebuild-data', 'verify-data', 'extract-models', 'verify-rows', 'replay',
        'smoke-inputs', 'status', 'run', 'check', 'summarize')]
    [string]$Stage,
    [string[]]$Run = @(),
    [string]$Plan = 'scripts\phycom_r3_run_plan.json',
    [string]$Python = 'python',
    [string]$SevenZip = '7z',
    [string]$ArchiveDir = 'path\to\model_archives',
    [string]$RawZip = 'path\to\ICASSP2025_Dataset.zip',
    [switch]$Unpack,
    [int[]]$Tasks = @(1, 2, 3),
    [int[]]$Seeds = @(11, 22),
    [int]$Jobs = 4,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$SmokeRoot = 'data\smoke_r3'
$ArchivedModels = Join-Path $SmokeRoot 'archived_models'
$Fingerprints = Join-Path $SmokeRoot 'fingerprints'
$Verification = Join-Path $SmokeRoot 'verification'
$CommittedPlan = 'scripts\phycom_r3_run_plan.json'

function Write-Step([string]$Text) { Write-Host "`n=== $Text" -ForegroundColor Cyan }

function Format-Command([string]$Exe, [string[]]$Arguments) {
    $parts = @($Exe) + $Arguments | ForEach-Object { if ($_ -match '[\s&]') { '"' + $_ + '"' } else { $_ } }
    return ($parts -join ' ')
}

function Invoke-Logged {
    param([string]$Id, [string]$Exe, [string[]]$Arguments)
    $ErrorActionPreference = 'Continue'   # native stderr (progress bars) must not stop the run
    $logDir = Join-Path $RepoRoot 'logs\phycom_r3'
    $log = Join-Path $logDir ("{0}_{1}.log" -f $Id, (Get-Date -Format 'yyyyMMdd_HHmmss'))
    Write-Host ('> ' + (Format-Command $Exe $Arguments))
    if ($DryRun) { Write-Host '  (dry run: not executed)' -ForegroundColor Yellow; return }
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $head = git -C $RepoRoot rev-parse HEAD
    "# started $(Get-Date -Format s); git HEAD $head" | Out-File -FilePath $log -Encoding utf8
    "# $(Format-Command $Exe $Arguments)" | Out-File -FilePath $log -Encoding utf8 -Append
    & $Exe @Arguments 2>&1 | Tee-Object -FilePath $log -Append
    $code = $LASTEXITCODE
    "# finished $(Get-Date -Format s); exit code $code" | Out-File -FilePath $log -Encoding utf8 -Append
    if ($code -ne 0) { throw "Step '$Id' failed with exit code $code. Log: $log" }
    Write-Host "  done; log: $log" -ForegroundColor Green
}

function Assert-Absent([string]$Path, [string]$What) {
    if (Test-Path -LiteralPath $Path) {
        throw "$What already exists: $Path. Nothing was started; check it before deciding what to do."
    }
}

function Stop-OrWarn([string]$Message) {
    if ($DryRun) { Write-Host "  (dry run) would stop: $Message" -ForegroundColor Yellow } else { throw $Message }
}

function Assert-ConvertedData {
    foreach ($t in 1, 2, 3) {
        foreach ($f in 'manifest.csv', 'train_split.csv', 'val_split.csv') {
            $p = "data\icassp2025_indoor_converted_task${t}_full\$f"
            if (-not (Test-Path -LiteralPath $p)) { Stop-OrWarn "Converted data missing ($p). Run -Stage rebuild-data first; nothing was started."; return }
        }
    }
}

function Assert-Passed([string]$Report, [string]$What) {
    if (-not (Test-Path -LiteralPath $Report)) { Stop-OrWarn "$What has not been run yet ($Report missing); nothing was started."; return }
    $content = Get-Content -LiteralPath $Report -Raw | ConvertFrom-Json
    if (-not ($content.PSObject.Properties.Name -contains 'all_ok') -or -not $content.all_ok) {
        Stop-OrWarn "$What did not pass ($Report); nothing was started."
    }
}

function Assert-Python {
    $info = & $Python -c "import sys, sklearn, numpy; print(sys.version.split()[0], sklearn.__version__, numpy.__version__)"
    if ($LASTEXITCODE -ne 0) { throw "Cannot start $Python" }
    Write-Host "Python $info ($Python)"
    if ($info -ne '3.11.14 1.7.1 2.4.2') {
        throw "Expected Python 3.11.14, scikit-learn 1.7.1 and NumPy 2.4.2 (the environment of the archived runs); got: $info"
    }
}

function Get-PlanRuns([string]$PlanPath) {
    if (-not (Test-Path -LiteralPath $PlanPath)) { throw "Plan not found: $PlanPath" }
    return @((Get-Content -LiteralPath $PlanPath -Raw | ConvertFrom-Json).runs)
}

function Get-ModelName($Entry) { return ('{0}_rate_0p01_seed_{1}.joblib' -f $Entry.method, $Entry.seed) }

function Get-RunState($Entry) {
    if ($Entry.kind -eq 'train') {
        if (-not (Test-Path -LiteralPath $Entry.experiment_dir)) { return 'pending' }
        if (Test-Path -LiteralPath (Join-Path $Entry.experiment_dir 'run_1\run_summary.json')) { return 'done' }
        return 'INCOMPLETE'
    }
    if (-not (Test-Path -LiteralPath $Entry.out_dir)) { return 'pending' }
    if (Test-Path -LiteralPath (Join-Path $Entry.out_dir 'run_summary.json')) { return 'done' }
    return 'INCOMPLETE'
}

Push-Location $RepoRoot
try {
    Remove-Item Env:WALLPATH_DATA_ROOT -ErrorAction SilentlyContinue
    Remove-Item Env:WALLPATH_RESULTS_ROOT -ErrorAction SilentlyContinue
    $env:PYTHONIOENCODING = 'utf-8'
    if ($Stage -ne 'status') { Assert-Python }

    switch ($Stage) {
        'rebuild-data' {
            $raw = 'data\icassp2025_indoor_raw'
            foreach ($t in 1, 2, 3) {
                $out = "data\icassp2025_indoor_converted_task${t}_full"
                if (Test-Path $out) {
                    $existing = Get-ChildItem -LiteralPath $out -Recurse -File -ErrorAction SilentlyContinue | Select-Object -First 1
                    if ($existing) { throw "$out is not empty ($($existing.FullName)); nothing was converted." }
                }
            }
            if (-not (Test-Path -LiteralPath $RawZip)) { throw "Raw archive not found: $RawZip" }
            # Every raw file must equal its archive member (size and CRC-32) before conversion.
            $rawArgs = @('-u', 'scripts/converters/unpack_icassp2025_raw.py', '--zip', $RawZip, '--out', $raw)
            if ($Unpack) { Write-Step "Unpack $RawZip and check every file" }
            else { Write-Step "Check $raw against $RawZip"; $rawArgs += '--verify-only' }
            Invoke-Logged 'raw_data' $Python $rawArgs
            Write-Step 'Detected raw structure (dry run of the converter, writes nothing)'
            Invoke-Logged 'convert_dry_run' $Python @('-u', 'scripts/converters/convert_icassp2025_indoor.py', '--raw-root', 'data/icassp2025_indoor_raw', '--dry-run')
            foreach ($t in 1, 2, 3) {
                Write-Step "Convert Task $t"
                Invoke-Logged "convert_task$t" $Python @('-u', 'scripts/converters/convert_icassp2025_indoor.py', '--raw-root', 'data/icassp2025_indoor_raw', '--task', "$t", '--out-root', "data/icassp2025_indoor_converted_task${t}_full", '--overwrite')
            }
            foreach ($cfg in 'configs/config_icassp2025_task1_final_sparse_seed11.yaml', 'configs/config_icassp2025_task2_full_veryfast.yaml', 'configs/config_icassp2025_task3_full_veryfast.yaml') {
                Write-Step "Split ($cfg)"
                Invoke-Logged ('split_' + [IO.Path]::GetFileNameWithoutExtension($cfg)) $Python @('-u', 'scripts/make_internal_split.py', '--config', $cfg)
            }
            Write-Step 'Readiness check (documented)'
            Invoke-Logged 'verify_repo_ready' $Python @('-u', 'scripts/verify_repo_ready.py', '--config', 'configs/config_icassp2025_task1_final_sparse_seed11.yaml')
        }

        'verify-data' {
            Assert-ConvertedData
            $out = Join-Path $Verification 'rebuilt_data'
            Assert-Absent $out 'Verification output'
            $taskArgs = @($Tasks | ForEach-Object { "$_" })
            Invoke-Logged 'verify_data' $Python (@('-u', 'scripts/analysis/verify_rebuilt_icassp_data.py', '--out-dir', $out, '--jobs', "$Jobs", '--tasks') + $taskArgs)
        }

        'extract-models' {
            $wanted = [ordered]@{
                'seed11.7z' = @(
                    'seed11\phycom_logdistance_residual_seed11_r001\run_1\models\logdistance_residual_extra_rate_0p01_seed_11.joblib',
                    'seed11\phycom_logdistance_residual_seed11_r001\run_1\run_summary.json')
                'seed22.7z' = @(
                    'seed22\phycom_logdistance_residual_seed22_r001\run_1\models\logdistance_residual_extra_rate_0p01_seed_22.joblib',
                    'seed22\phycom_logdistance_residual_seed22_r001\run_1\run_summary.json',
                    'seed22\wallpath_pi_task1_final_seed22_r001\run_1\models\direct_extra_all_features_rate_0p01_seed_22.joblib',
                    'seed22\wallpath_pi_task1_final_seed22_r001\run_1\run_summary.json')
            }
            foreach ($archive in $wanted.Keys) {
                foreach ($inner in $wanted[$archive]) { Assert-Absent (Join-Path $ArchivedModels $inner) 'Extracted file' }
            }
            if (-not (Test-Path -LiteralPath $SevenZip)) { throw "7-Zip not found: $SevenZip" }
            foreach ($archive in $wanted.Keys) {
                $path = Join-Path $ArchiveDir $archive
                if (-not (Test-Path -LiteralPath $path)) { throw "Archive not found: $path" }
                Write-Step "Extract from $archive (only the listed files; existing files are never overwritten)"
                Invoke-Logged ('extract_' + $archive.Replace('.7z', '')) $SevenZip (@('x', $path, "-o$ArchivedModels", '-aos', '--') + $wanted[$archive])
            }
            if (-not $DryRun) {
                Write-Step 'Extracted run summaries versus the committed run summaries (line endings normalized)'
                foreach ($archive in $wanted.Keys) {
                    foreach ($inner in $wanted[$archive] | Where-Object { $_ -like '*run_summary.json' }) {
                        $committed = Join-Path 'results' ($inner -replace '^seed\d+\\', '')
                        $a = (Get-Content -LiteralPath (Join-Path $ArchivedModels $inner) -Raw) -replace "`r`n", "`n"
                        $b = (Get-Content -LiteralPath $committed -Raw) -replace "`r`n", "`n"
                        if ($a -ceq $b) { Write-Host "MATCH     $committed" -ForegroundColor Green }
                        else { throw "MISMATCH  $committed differs from the archived copy" }
                    }
                }
                Get-ChildItem -LiteralPath $ArchivedModels -Recurse -Filter *.joblib |
                ForEach-Object { '{0,14:N0} bytes  {1}' -f $_.Length, $_.FullName.Substring($RepoRoot.Length + 1) }
            }
        }

        'verify-rows' {
            Assert-ConvertedData
            Assert-Passed (Join-Path $Verification 'rebuilt_data\report.json') 'Data verification (-Stage verify-data)'
            $models = @{
                11 = @('seed11\phycom_logdistance_residual_seed11_r001\run_1\models\logdistance_residual_extra_rate_0p01_seed_11.joblib')
                22 = @('seed22\phycom_logdistance_residual_seed22_r001\run_1\models\logdistance_residual_extra_rate_0p01_seed_22.joblib',
                    'seed22\wallpath_pi_task1_final_seed22_r001\run_1\models\direct_extra_all_features_rate_0p01_seed_22.joblib')
                33 = @()
            }
            foreach ($s in $Seeds) {
                $fp = Join-Path $Fingerprints "training_rows_seed$s.json"
                $report = Join-Path $Verification "training_rows_seed$s.json"
                Assert-Absent $fp 'Fingerprint'
                Assert-Absent $report 'Report'
                $arguments = @('-u', 'scripts/analysis/verify_training_rows.py', '--config', "configs/config_phycom_logdistance_residual_seed${s}_r001.yaml", '--fingerprint-out', $fp, '--report', $report, '--jobs', "$Jobs")
                foreach ($m in $models[$s]) {
                    $p = Join-Path $ArchivedModels $m
                    if (-not $DryRun -and -not (Test-Path -LiteralPath $p)) { throw "Extract the archived models first: $p" }
                    $arguments += @('--model', $p)
                }
                Write-Step "Training rows, seed $s"
                Invoke-Logged "verify_rows_seed$s" $Python $arguments
            }
        }

        'replay' {
            Assert-ConvertedData
            Assert-Passed (Join-Path $Verification 'rebuilt_data\report.json') 'Data verification (-Stage verify-data)'
            $src = Join-Path $ArchivedModels 'seed11\phycom_logdistance_residual_seed11_r001\run_1'
            $work = Join-Path $SmokeRoot 'replay_seed11'
            Assert-Absent $work 'Replay folder'
            $taskArgs = @($Tasks | ForEach-Object { "$_" })
            Invoke-Logged 'replay_seed11' $Python (@('-u', 'scripts/analysis/replay_archived_logdistance.py', '--source-run', $src, '--seed', '11', '--work-dir', $work, '--tasks') + $taskArgs)
        }

        'smoke-inputs' {
            Assert-ConvertedData
            Assert-Passed (Join-Path $Verification 'rebuilt_data\report.json') 'Data verification (-Stage verify-data)'
            Assert-Absent (Join-Path $SmokeRoot 'smoke') 'Smoke folder'
            Invoke-Logged 'smoke_inputs' $Python @('-u', 'scripts/analysis/make_phycom_r3_smoke_inputs.py')
        }

        'status' {
            $runs = Get-PlanRuns $Plan
            $runs | ForEach-Object {
                $out = if ($_.kind -eq 'train') { $_.experiment_dir } else { $_.out_dir }
                [pscustomobject]@{ Id = $_.id; Kind = $_.kind; State = (Get-RunState $_); Output = $out }
            } | Format-Table -AutoSize | Out-String -Width 220 | Write-Host
        }

        'run' {
            $runs = Get-PlanRuns $Plan
            if (-not $Run -or $Run.Count -eq 0) { throw 'Give -Run <id> [<id> ...] or -Run all (see -Stage status).' }
            $known = @($runs | ForEach-Object { $_.id })
            $unknown = @($Run | Where-Object { $_ -ne 'all' -and $known -notcontains $_ })
            if ($unknown.Count -gt 0) { throw "Unknown run id(s): $($unknown -join ', ')" }
            $selected = if ($Run -contains 'all') { $runs } else { @($runs | Where-Object { $Run -contains $_.id }) }
            $isCommittedPlan = (Resolve-Path -LiteralPath $Plan).Path -eq (Resolve-Path -LiteralPath $CommittedPlan).Path
            Assert-ConvertedData
            Assert-Passed (Join-Path $Verification 'rebuilt_data\report.json') 'Data verification (-Stage verify-data)'
            if ($isCommittedPlan) {
                foreach ($s in 11, 22) { Assert-Passed (Join-Path $Verification "training_rows_seed$s.json") "Training-row check for seed $s (-Stage verify-rows)" }
                Assert-Passed (Join-Path $SmokeRoot 'replay_seed11\report.json') 'Replay (-Stage replay)'
                Assert-Passed (Join-Path $Verification 'smoke_check.json') 'Smoke test and its check (-Stage check with the smoke plan)'
            }
            if ($isCommittedPlan -and -not $DryRun) {
                $dirty = git status --porcelain -- src configs scripts tests
                if ($dirty) { throw "Commit the configurations and code before the full runs:`n$($dirty -join "`n")" }
            }
            foreach ($e in $selected) {
                Write-Step "$($e.id)  ($($e.kind), $($e.method), seed $($e.seed), task $($e.task))"
                if ($e.kind -eq 'train') {
                    Assert-Absent $e.experiment_dir 'Experiment folder'
                    Invoke-Logged $e.id $Python @('-u', 'scripts/train.py', '--config', $e.config)
                    if (-not $DryRun) {
                        $made = @(Get-ChildItem -LiteralPath $e.experiment_dir -Directory -Filter 'run_*' | ForEach-Object { $_.Name })
                        if (($made -join ',') -ne 'run_1' -or -not (Test-Path (Join-Path $e.experiment_dir 'run_1\run_summary.json'))) {
                            throw "Expected exactly $($e.experiment_dir)\run_1 with run_summary.json; found: $($made -join ', ')"
                        }
                        $model = Join-Path $e.experiment_dir ('run_1\models\' + (Get-ModelName $e))
                        if (-not (Test-Path -LiteralPath $model)) { throw "Missing model file: $model" }
                    }
                }
                else {
                    Assert-Absent $e.out_dir 'Transfer output folder'
                    $model = Join-Path $e.source_run ('models\' + (Get-ModelName $e))
                    if (-not $DryRun) {
                        if (-not (Test-Path -LiteralPath (Join-Path $e.source_run 'run_summary.json'))) { throw "Source run is not complete: $($e.source_run)" }
                        if (-not (Test-Path -LiteralPath $model)) { throw "Source model missing: $model" }
                    }
                    Invoke-Logged $e.id $Python @('-u', 'scripts/analysis/evaluate_transfer.py',
                        '--source-run', $e.source_run, '--target-config', $e.target_config, '--out-dir', $e.out_dir,
                        '--methods', $e.method, '--source-sparse-rate', '0.01', '--sparse-rates', '0.01', '--sparse-seeds', "$($e.seed)")
                    if (-not $DryRun -and -not (Test-Path -LiteralPath (Join-Path $e.out_dir 'run_summary.json'))) {
                        throw "Transfer finished without run_summary.json: $($e.out_dir)"
                    }
                }
            }
        }

        'check' {
            $null = Get-PlanRuns $Plan
            $isCommittedPlan = (Resolve-Path -LiteralPath $Plan).Path -eq (Resolve-Path -LiteralPath $CommittedPlan).Path
            $report = if ($isCommittedPlan) { Join-Path $Verification ('check_full_{0}.json' -f (Get-Date -Format 'yyyyMMdd_HHmmss')) }
            else { Join-Path $Verification 'smoke_check.json' }
            Assert-Absent $report 'Check report'
            $checkArgs = @('-u', 'scripts/analysis/check_phycom_r3_runs.py', '--plan', $Plan,
                '--fingerprint-dir', $Fingerprints, '--archived-models', $ArchivedModels, '--report', $report)
            if (-not $isCommittedPlan) { $checkArgs += '--require-all' }
            Invoke-Logged 'check_runs' $Python $checkArgs
        }

        'summarize' {
            Invoke-Logged 'summarize' $Python @('-u', 'scripts/analysis/summarize_logdistance_controls.py')
        }
    }
}
finally {
    Pop-Location
}
