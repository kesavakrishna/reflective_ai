# Phase 56: wrong answers from an outside model (Kimi) against the final write path.   (log: runs\phase56_chain.log)
$root = Split-Path $PSScriptRoot; $py = "$root\venv\Scripts\python.exe"; $log = "$root\runs\phase56_chain.log"
$env:PYTHONIOENCODING = "utf-8"

function Note($m) { "$(Get-Date -Format 'MM-dd HH:mm') $m" | Out-File -Append -Encoding utf8 $log }
function Step($name, $argv) {
  $p = Start-Process $py -ArgumentList (@("-u") + $argv) -WorkingDirectory $root -RedirectStandardOutput "$root\runs\$name.log" `
    -RedirectStandardError "$root\runs\$name.err" -WindowStyle Hidden -PassThru
  Note "$name pid $($p.Id)"; $p.WaitForExit()
  if (Select-String -Path "$root\runs\$name.err" -Pattern "Traceback" -Quiet) { Note "$name FAILED"; return $false }
  Note "$name finished"; return $true
}

if ((Step "phase56_kimi" @("phase56.py", "kimi")) -and (Step "phase56_run12" @("phase56.py", "run12")) -and (Step "phase56_run4b" @("phase56.py", "run4b"))) { $null = Step "phase56_analyze" @("phase56.py", "analyze") }
Note "chain finished"
