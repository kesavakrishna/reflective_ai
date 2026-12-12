# Phases 47-49: canonicaliser + re-attack, the veto's blind spot, threshold tuned on all splits.   (log: runs\phase47_chain.log)
$root = Split-Path $PSScriptRoot; $py = "$root\venv\Scripts\python.exe"; $log = "$root\runs\phase47_chain.log"
$env:PYTHONIOENCODING = "utf-8"

function Note($m) { "$(Get-Date -Format 'MM-dd HH:mm') $m" | Out-File -Append -Encoding utf8 $log }
function Step($name, $argv) {
  $p = Start-Process $py -ArgumentList (@("-u") + $argv) -WorkingDirectory $root -RedirectStandardOutput "$root\runs\$name.log" `
    -RedirectStandardError "$root\runs\$name.err" -WindowStyle Hidden -PassThru
  Note "$name pid $($p.Id)"; $p.WaitForExit()
  if (Select-String -Path "$root\runs\$name.err" -Pattern "Traceback" -Quiet) { Note "$name FAILED"; return $false }
  Note "$name finished"; return $true
}

if (Step "phase47_run" @("phase47.py", "run")) { $null = Step "phase47_analyze" @("phase47.py", "analyze") }
if (Step "phase48_run" @("phase48.py", "run")) { $null = Step "phase48_analyze" @("phase48.py", "analyze") }
$null = Step "phase49" @("phase49.py")
Note "chain finished"
