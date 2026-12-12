# Phase 28, end to end and unattended (RESULTS.md, "Phase 28 design"). Every step resumes from its files: if the run
# stops, start it again.   powershell -ExecutionPolicy Bypass -File chains\run_phase28.ps1     (log: runs\phase28_chain.log)
$root = Split-Path $PSScriptRoot; $py = "$root\venv\Scripts\python.exe"; $log = "$root\runs\phase28_chain.log"
$env:PYTHONIOENCODING = "utf-8"

function Note($m) { $line = "$(Get-Date -Format 'MM-dd HH:mm') $m"; $line | Out-File -Append -Encoding utf8 $log; Write-Host $line }
function Start-Step($name, $argv) {
  Start-Process $py -ArgumentList (@("-u") + $argv) -WorkingDirectory $root -RedirectStandardOutput "$root\runs\$name.log" `
    -RedirectStandardError "$root\runs\$name.err" -WindowStyle Hidden -PassThru
}
function Failed($name) { Select-String -Path "$root\runs\$name.err" -Pattern "Traceback" -Quiet }
function Count($name, $pattern) { (Select-String -Path "$root\runs\$name.log" -Pattern $pattern | Measure-Object).Count }

Note "phase 28 chain started"
$awake = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'keep_awake' }
if (-not $awake) { Start-Process $py -ArgumentList "-u", "$root\keep_awake.py" -WorkingDirectory $root -WindowStyle Hidden `
    -RedirectStandardOutput "$root\runs\keep_awake.log" -RedirectStandardError "$root\runs\keep_awake.err"; Note "keep_awake started" }

# 1. Both builders at once (API), re-run until every source is done.
$env:LLM_TIMEOUT = "600"; $env:LLM_MAX_RETRIES = "0"; $env:LLM_NO_TIMEOUT_RETRY = "1"; $env:LLM_HANG_AFTER = "300"; $env:BUILD_WORKERS = "6"
$env:FRESH_ROUND = "28"; $env:ND_ROUND = "5"; $env:ND4_VARIANTS = "1"
$doneF = $false; $doneN = $false
foreach ($pass in 1..8) {
  $f = "phase28_fresh_pass$pass"; $n = "phase28_nd_pass$pass"; $pf = $null; $pn = $null
  if (-not $doneF) { $pf = Start-Step $f @("build_fresh25.py"); Note "$f pid $($pf.Id)" }
  if (-not $doneN) { $pn = Start-Step $n @("build_neardup4.py"); Note "$n pid $($pn.Id)" }
  foreach ($p in @($pf, $pn)) { if ($p) { $p.WaitForExit() } }
  if ($pf) { if (Failed $f) { Note "$f FAILED"; exit 1 }; $doneF = ((Count $f "skipped \(") -eq 0 -and (Count $f "two-hop questions from") -eq 3) }
  if ($pn) { if (Failed $n) { Note "$n FAILED"; exit 1 }; $doneN = ((Count $n "skipped \(") -eq 0 -and (Count $n "near-duplicates from") -eq 3) }
  Note "build pass ${pass}: fresh done $doneF, near-dups done $doneN"
  if ($doneF -and $doneN) { break }
}
if (-not ($doneF -and $doneN)) { Note "build not complete after 8 passes; run this script again to continue"; exit 1 }
foreach ($v in "LLM_TIMEOUT", "LLM_MAX_RETRIES", "LLM_NO_TIMEOUT_RETRY", "LLM_HANG_AFTER") { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }

# 2. The local system, live, on each fresh file.
$stores = @{ p3 = "runs\gemma3-4b-twotrack"; p4 = "runs\gemma3-4b-phase4"; p13 = "runs\gemma3-4b-phase13" }
foreach ($k in @(@("para", "data/questions_para28_{0}.csv"), @("twohop", "data/questions_twohop28_{0}.csv"), @("neardup", "data/questions_neardup5_{0}.csv"))) {
  foreach ($t in "p3", "p4", "p13") {
    $name = "phase28_live_$($k[0])_$t"
    $p = Start-Step $name @("local_system.py", ($k[1] -f $t), $stores[$t], "runs\gemma3-4b-phase28\$($k[0])28_$t"); Note "$name pid $($p.Id)"
    $p.WaitForExit(); if (Failed $name) { Note "$name FAILED: see runs\$name.err"; exit 1 }; Note "$name finished"
  }
}
$p = Start-Step "phase28_analyze" @("phase28.py", "analyze"); $p.WaitForExit()
if (Failed "phase28_analyze") { Note "phase28_analyze FAILED"; exit 1 }
Note "phase 28 chain finished: runs\gemma3-4b-phase28\analysis.md"
