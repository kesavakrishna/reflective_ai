# Phase 37 after the phase 36 chain frees the GPU.   powershell -ExecutionPolicy Bypass -File chains\run_phase37.ps1   (log: runs\phase37_chain.log)
$root = Split-Path $PSScriptRoot; $py = "$root\venv\Scripts\python.exe"; $log = "$root\runs\phase37_chain.log"
$env:PYTHONIOENCODING = "utf-8"

function Note($m) { "$(Get-Date -Format 'MM-dd HH:mm') $m" | Out-File -Append -Encoding utf8 $log }
function Step($name, $argv) {
  $p = Start-Process $py -ArgumentList (@("-u") + $argv) -WorkingDirectory $root -RedirectStandardOutput "$root\runs\$name.log" `
    -RedirectStandardError "$root\runs\$name.err" -WindowStyle Hidden -PassThru
  Note "$name pid $($p.Id)"; $p.WaitForExit()
  if (Select-String -Path "$root\runs\$name.err" -Pattern "Traceback" -Quiet) { Note "$name FAILED"; return $false }
  Note "$name finished"; return $true
}

Note "waiting for the phase 36 chain"
while (-not (Select-String -Path "$root\runs\phase36_chain.log" -Pattern "chain finished" -Quiet -ErrorAction SilentlyContinue)) { Start-Sleep 60 }
if ((Step "phase37_check12" @("phase37.py", "check12")) -and (Step "phase37_run4b" @("phase37.py", "run4b"))) {
  $null = Step "phase37_analyze" @("phase37.py", "analyze")
}
Note "chain finished"
