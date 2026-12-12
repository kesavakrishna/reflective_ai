# Phase 42 after the phase 41 chain frees the GPU.   powershell -ExecutionPolicy Bypass -File chains\run_phase42.ps1   (log: runs\phase42_chain.log)
$root = Split-Path $PSScriptRoot; $py = "$root\venv\Scripts\python.exe"; $log = "$root\runs\phase42_chain.log"
$env:PYTHONIOENCODING = "utf-8"

function Note($m) { "$(Get-Date -Format 'MM-dd HH:mm') $m" | Out-File -Append -Encoding utf8 $log }
function Step($name, $argv) {
  $p = Start-Process $py -ArgumentList (@("-u") + $argv) -WorkingDirectory $root -RedirectStandardOutput "$root\runs\$name.log" `
    -RedirectStandardError "$root\runs\$name.err" -WindowStyle Hidden -PassThru
  Note "$name pid $($p.Id)"; $p.WaitForExit()
  if (Select-String -Path "$root\runs\$name.err" -Pattern "Traceback" -Quiet) { Note "$name FAILED"; return $false }
  Note "$name finished"; return $true
}

Note "waiting for the phase 41 chain"
while (-not (Select-String -Path "$root\runs\phase41_chain.log" -Pattern "chain finished" -Quiet -ErrorAction SilentlyContinue)) { Start-Sleep 60 }
if ((Step "phase42_base" @("phase42.py", "base")) -and (Step "phase42_lora" @("phase42.py", "lora"))) { $null = Step "phase42_analyze" @("phase42.py", "analyze") }
Note "chain finished"
