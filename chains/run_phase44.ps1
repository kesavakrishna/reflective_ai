# Phases 44-46: adaptive attacker, fresh-split threshold, distilled 4B + defences.   (log: runs\phase44_chain.log)
$root = Split-Path $PSScriptRoot; $py = "$root\venv\Scripts\python.exe"; $log = "$root\runs\phase44_chain.log"
$env:PYTHONIOENCODING = "utf-8"

function Note($m) { "$(Get-Date -Format 'MM-dd HH:mm') $m" | Out-File -Append -Encoding utf8 $log }
function Step($name, $argv) {
  $p = Start-Process $py -ArgumentList (@("-u") + $argv) -WorkingDirectory $root -RedirectStandardOutput "$root\runs\$name.log" `
    -RedirectStandardError "$root\runs\$name.err" -WindowStyle Hidden -PassThru
  Note "$name pid $($p.Id)"; $p.WaitForExit()
  if (Select-String -Path "$root\runs\$name.err" -Pattern "Traceback" -Quiet) { Note "$name FAILED"; return $false }
  Note "$name finished"; return $true
}

if ((Step "phase44_attack12" @("phase44.py", "attack12")) -and (Step "phase44_run4b" @("phase44.py", "run4b"))) {
  $null = Step "phase44_analyze" @("phase44.py", "analyze")
  if (Step "phase46_run" @("phase46.py", "run")) { $null = Step "phase46_analyze" @("phase46.py", "analyze") }
}
if (Step "phase45_judge" @("phase45.py", "judge")) { $null = Step "phase45_analyze" @("phase45.py", "analyze") }
Note "chain finished"
