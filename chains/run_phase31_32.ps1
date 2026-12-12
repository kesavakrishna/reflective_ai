# Finish Phase 31 (wait for its run, then analyze), then Phase 32 end to end. Every step resumes from its files.
#   powershell -ExecutionPolicy Bypass -File chains\run_phase31_32.ps1     (log: runs\phase31_32_chain.log)
$root = Split-Path $PSScriptRoot; $py = "$root\venv\Scripts\python.exe"; $log = "$root\runs\phase31_32_chain.log"
$env:PYTHONIOENCODING = "utf-8"

function Note($m) { "$(Get-Date -Format 'MM-dd HH:mm') $m" | Out-File -Append -Encoding utf8 $log }
function Step($name, $argv) {
  $p = Start-Process $py -ArgumentList (@("-u") + $argv) -WorkingDirectory $root -RedirectStandardOutput "$root\runs\$name.log" `
    -RedirectStandardError "$root\runs\$name.err" -WindowStyle Hidden -PassThru
  Note "$name pid $($p.Id)"; $p.WaitForExit()
  if (Select-String -Path "$root\runs\$name.err" -Pattern "Traceback" -Quiet) { Note "$name FAILED"; exit 1 }
  Note "$name finished"
}

Note "chain started"
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'phase31\.py run' }) { Start-Sleep 60 }
if (-not (Select-String -Path "$root\runs\phase31_run.log" -Pattern "^done" -Quiet)) { Step "phase31_run2" @("phase31.py", "run") }
Step "phase31_analyze" @("phase31.py", "analyze")
Step "phase32_fit" @("phase32.py", "fit")
Step "phase32_run" @("phase32.py", "run")
Step "phase32_analyze" @("phase32.py", "analyze")
Note "chain finished"
