# Phase 25, end to end and unattended (RESULTS.md, "Phase 25 design"). Every step resumes from its files, so if the
# laptop sleeps, restarts or the run stops, just start it again.
#
#   powershell -ExecutionPolicy Bypass -File chains\run_phase25.ps1                              # the full run (~16 h)
#   $env:P25_PILOT = "2"; powershell -ExecutionPolicy Bypass -File chains\run_phase25.ps1        # pilot: 2 sources per store
#
# Progress: runs\phase25_chain.log (pilot: runs\phase25_pilot_chain.log). Keep the laptop on AC power.
$root = Split-Path $PSScriptRoot; $py = "$root\venv\Scripts\python.exe"
$sfx = if ($env:P25_PILOT) { "_pilot" } else { "" }
$log = "$root\runs\phase25${sfx}_chain.log"
$env:PYTHONIOENCODING = "utf-8"

function Note($m) { $line = "$(Get-Date -Format 'MM-dd HH:mm') $m"; $line | Out-File -Append -Encoding utf8 $log; Write-Host $line }
function Start-Step($name, $argv) {
  Start-Process $py -ArgumentList (@("-u") + $argv) -WorkingDirectory $root -RedirectStandardOutput "$root\runs\$name$sfx.log" `
    -RedirectStandardError "$root\runs\$name$sfx.err" -WindowStyle Hidden -PassThru
}
function Failed($name) { Select-String -Path "$root\runs\$name$sfx.err" -Pattern "Traceback" -Quiet }
function Run($name, $argv) {
  $p = Start-Step $name $argv; Note "$name pid $($p.Id)"; $p.WaitForExit()
  if (Failed $name) { Note "$name FAILED: see runs\$name$sfx.err"; exit 1 }
  Note "$name finished"
}
function Count($name, $pattern) { (Select-String -Path "$root\runs\$name$sfx.log" -Pattern $pattern | Measure-Object).Count }

Note "phase 25 chain started"
$awake = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'keep_awake' }
if (-not $awake) { Start-Process $py -ArgumentList "-u", "$root\keep_awake.py" -WorkingDirectory $root -WindowStyle Hidden `
    -RedirectStandardOutput "$root\runs\keep_awake.log" -RedirectStandardError "$root\runs\keep_awake.err"; Note "keep_awake started" }

# 1. Build (API). Re-run until every source is done; rate-limited sources are skipped and retried by the next pass.
$env:LLM_TIMEOUT = "600"; $env:LLM_MAX_RETRIES = "0"; $env:LLM_NO_TIMEOUT_RETRY = "1"; $env:LLM_HANG_AFTER = "300"; $env:BUILD_WORKERS = "6"
$built = $false
foreach ($pass in 1..8) {
  $n = "phase25_build_pass$pass"; Run $n @("build_fresh25.py")
  $skipped = Count $n "skipped \("; $stores = Count $n "two-hop questions from"
  Note "build pass $pass skipped $skipped, stores finished $stores"
  if ($skipped -eq 0 -and $stores -eq 3) { $built = $true; Note "build complete"; break }
}
if (-not $built) { Note "build not complete after 8 passes; run this script again to continue"; exit 1 }
foreach ($v in "LLM_TIMEOUT", "LLM_MAX_RETRIES", "LLM_NO_TIMEOUT_RETRY", "LLM_HANG_AFTER") { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }

# 2. Gemma 4B: off / gated / direct runs and scores, one store per process.
foreach ($t in "p3", "p4", "p13") { Run "phase25_gpu_$t" @("phase25.py", "gpu", $t) }

# 3. Kimi over the API with re-ask passes, alongside the 12B margins on the GPU (skipped in the pilot).
$env:LLM_TIMEOUT = "300"; $env:P19_WORKERS = "6"
if (-not $env:P25_PILOT) { $g = Start-Step "phase25_g12margins" @("phase22.py", "score"); Note "phase25_g12margins pid $($g.Id)" }
$asked = $false
foreach ($pass in 1..6) {
  $n = "phase25_kimi_pass$pass"; Run $n @("phase25.py", "kimi")
  $failed = Count $n "failed \("; Note "kimi pass $pass failed $failed"
  if ($failed -eq 0 -and (Count $n "step: done") -eq 1) { $asked = $true; break }
}
if ($g) { $g.WaitForExit(); if (Failed "phase25_g12margins") { Note "phase25_g12margins FAILED"; exit 1 }; Note "phase25_g12margins finished" }
if (-not $asked) { Note "Kimi still has failed calls after 6 passes; run this script again to continue"; exit 1 }

# 4. Gemma 4B step-header answers, then the 12B answers on the step items, then the analysis.
foreach ($t in "p3", "p4", "p13") { Run "phase25_step_$t" @("phase25.py", "step", $t) }
Run "phase25_g12" @("phase25.py", "g12")
Run "phase25_analyze" @("phase25.py", "analyze")
Note "phase 25 chain finished: runs\gemma3-4b-phase25$sfx\analysis.md"
