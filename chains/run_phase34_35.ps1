# Phases 35 then 34 after the phase 33 chain frees the GPU (35 is short and 4B-only; 34 loads the 12B).
#   powershell -ExecutionPolicy Bypass -File chains\run_phase34_35.ps1     (log: runs\phase34_35_chain.log)
$root = Split-Path $PSScriptRoot; $py = "$root\venv\Scripts\python.exe"; $log = "$root\runs\phase34_35_chain.log"
$env:PYTHONIOENCODING = "utf-8"

function Note($m) { "$(Get-Date -Format 'MM-dd HH:mm') $m" | Out-File -Append -Encoding utf8 $log }
function Step($name, $argv) {
  $p = Start-Process $py -ArgumentList (@("-u") + $argv) -WorkingDirectory $root -RedirectStandardOutput "$root\runs\$name.log" `
    -RedirectStandardError "$root\runs\$name.err" -WindowStyle Hidden -PassThru
  Note "$name pid $($p.Id)"; $p.WaitForExit()
  if (Select-String -Path "$root\runs\$name.err" -Pattern "Traceback" -Quiet) { Note "$name FAILED"; return $false }
  Note "$name finished"; return $true
}

Note "waiting for the phase 33 chain"
while (-not (Select-String -Path "$root\runs\phase33_chain.log" -Pattern "chain finished|FAILED" -Quiet -ErrorAction SilentlyContinue)) { Start-Sleep 60 }
if (Step "phase35_run" @("phase35.py", "run")) { $null = Step "phase35_analyze" @("phase35.py", "analyze") }
if (Step "phase34_run" @("phase34.py", "run")) { $null = Step "phase34_analyze" @("phase34.py", "analyze") }
Note "chain finished"
