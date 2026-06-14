param(
    [int]$StageSize = 500,
    [int]$SleepSeconds = 30,
    [int]$MaxConsecutiveFailures = 3,
    [switch]$RetryFailed
)

$ErrorActionPreference = "Continue"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Runner = Join-Path $RepoRoot "run_chart_dataset_final_3b_fp16.py"
$LogDir = Join-Path $RepoRoot "runs\chart_dataset_qwen25vl_3b_fp16_final\logs"
$LogPath = Join-Path $LogDir ("continuous_train_s_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmmss"))
$ErrLogPath = Join-Path $LogDir ("continuous_train_s_{0}.stderr.log" -f (Get-Date -Format "yyyyMMdd_HHmmss"))

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Write-Log {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Write-Host $line
    Add-Content -Path $LogPath -Value $line
}

Set-Location $RepoRoot
Write-Log "Starting continuous train_s loop. StageSize=$StageSize"
Write-Log "Log file: $LogPath"
Write-Log "Python stderr log file: $ErrLogPath"
Write-Log "Stop with Ctrl+C. Re-run this same script to resume from state.sqlite."
Write-Log "Completed rows are written after each image and will not be restarted."

$consecutiveFailures = 0

while ($true) {
    Write-Log "Status before next batch:"
    & $Python $Runner --status 2>> $ErrLogPath | Tee-Object -FilePath $LogPath -Append

    Write-Log "Dry-run next train_s batch:"
    $baseArgs = @("--split", "train", "--family", "s", "--stage-size", "$StageSize", "--no-progress")
    if ($RetryFailed) {
        $baseArgs += "--retry-failed"
    }

    $dryRun = & $Python $Runner @baseArgs --dry-run 2>> $ErrLogPath
    $dryRun | Tee-Object -FilePath $LogPath -Append

    if ($dryRun -match "No pending rows match") {
        Write-Log "No train_s rows left. Continuous loop complete."
        break
    }

    Write-Log "Running next train_s batch..."
    & $Python $Runner @baseArgs 2>> $ErrLogPath | Tee-Object -FilePath $LogPath -Append
    $exitCode = $LASTEXITCODE

    if ($exitCode -ne 0) {
        $consecutiveFailures += 1
        Write-Log "Batch exited with code $exitCode. Consecutive failures: $consecutiveFailures/$MaxConsecutiveFailures."
        if ($consecutiveFailures -ge $MaxConsecutiveFailures) {
            Write-Log "Stopping after repeated failures. Re-run this script after fixing the error to resume."
            exit $exitCode
        }
        Write-Log "Sleeping $SleepSeconds seconds before retry. Already completed rows remain saved."
        Start-Sleep -Seconds $SleepSeconds
        continue
    }

    $consecutiveFailures = 0
    Write-Log "Batch completed. Sleeping $SleepSeconds seconds before next batch."
    Start-Sleep -Seconds $SleepSeconds
}

Write-Log "Final status:"
& $Python $Runner --status 2>> $ErrLogPath | Tee-Object -FilePath $LogPath -Append
