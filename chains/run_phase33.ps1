# Phase 33 after the phase 31-32 chain frees the GPU.   powershell -ExecutionPolicy Bypass -File chains\run_phase33.ps1   (log: runs\phase33_chain.log)
$root = Split-Path $PSScriptRoot; $py = "$root\venv\Scripts\python.exe"; $log = "$root\runs\phase33_chain.log"
$env:PYTHONIOENCODING = "utf-8"

function Note($m) { "$(Get-Date -Format 'MM-dd HH:mm') $m" | Out-File -Append -Encoding utf8 $log }
function Step($name, $argv) {
  $p = Start-Process $py -ArgumentList (@("-u") + $argv) -WorkingDirectory $root -RedirectStandardOutput "$root\runs\$name.log" `
    -RedirectStandardError "$root\runs\$name.err" -WindowStyle Hidden -PassThru
  Note "$name pid $($p.Id)"; $p.WaitForExit()
  if (Select-String -Path "$root\runs\$name.err" -Pattern "Traceback" -Quiet) { Note "$name FAILED"; exit 1 }
  Note "$name finished"
}

Note "waiting for the phase 31-32 chain"
while (-not (Select-String -Path "$root\runs\phase31_32_chain.log" -Pattern "chain finished|FAILED" -Quiet)) { Start-Sleep 60 }
if (-not (Test-Path "$root\runs\gemma3-4b-phase33\resid.npz")) { Step "phase33_capture" @("phase33.py", "capture") }
Step "phase33_analyze" @("phase33.py", "analyze")
Note "chain finished"
