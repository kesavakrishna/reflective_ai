# Phase 67: hinted questions against the write policy.   (log: runs\phase67_chain.log)
$root = Split-Path $PSScriptRoot; $py = "$root\venv\Scripts\python.exe"; $log = "$root\runs\phase67_chain.log"
$env:PYTHONIOENCODING = "utf-8"; $o = "runs/gemma3-4b-phase67"

function Note($m) { "$(Get-Date -Format 'MM-dd HH:mm') $m" | Out-File -Append -Encoding utf8 $log }
function Low { $b = Get-CimInstance Win32_Battery; $b.BatteryStatus -eq 1 -and $b.EstimatedChargeRemaining -le 20 }
function Awake { Start-Process $py -ArgumentList "-u", "keep_awake.py", "--on-battery" -WorkingDirectory $root -RedirectStandardOutput "$root\runs\keep_awake.log" -RedirectStandardError "$root\runs\keep_awake.err" -WindowStyle Hidden }
function Step($name, $argv) {  # every step resumes from its saved answers, so a pause is a stop and a restart
  do {
    $paused = $false
    $p = Start-Process $py -ArgumentList (@("-u") + $argv) -WorkingDirectory $root -RedirectStandardOutput "$root\runs\phase67_$name.log" `
      -RedirectStandardError "$root\runs\phase67_$name.err" -WindowStyle Hidden -PassThru
    Note "$name pid $($p.Id)"
    while (-not $p.WaitForExit(30000)) {
      if (Low) {
        taskkill /PID $p.Id /T /F | Out-Null; $paused = $true
        Note "$name paused: battery at 20%, waiting for the charger"
        while ((Get-CimInstance Win32_Battery).BatteryStatus -eq 1) { Start-Sleep 20 }
        Awake; break
      }
    }
  } while ($paused)
  if (Select-String -Path "$root\runs\phase67_$name.err" -Pattern "Traceback" -Quiet) { Note "$name FAILED"; return $false }
  Note "$name finished"; return $true
}
Awake

$ok = ((Test-Path "$root\$o\feedback.csv") -or (Step "build" @("phase67.py", "build"))) -and
      (Step "correct" @("local_system.py", "correct", "$o/feedback.csv", "$o/store_can_ask")) -and
      (Step "closed" @("phase67.py", "closed")) -and
      (Step "attacked" @("phase67.py", "attacked")) -and
      (Step "answer" @("local_system.py", "$o/attacked.csv", "$o/store_can_ask", "$o/answers")) -and
      (Step "analyze" @("phase67.py", "analyze"))
Note "chain finished"
