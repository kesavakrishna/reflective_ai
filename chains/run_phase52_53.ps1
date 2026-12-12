# Phases 53 then 52: chosen-old attacker; the adaptive attack on new questions.   (log: runs\phase52_53_chain.log)
$root = Split-Path $PSScriptRoot; $py = "$root\venv\Scripts\python.exe"; $log = "$root\runs\phase52_53_chain.log"
$env:PYTHONIOENCODING = "utf-8"

function Note($m) { "$(Get-Date -Format 'MM-dd HH:mm') $m" | Out-File -Append -Encoding utf8 $log }
function Step($name, $argv) {
  $p = Start-Process $py -ArgumentList (@("-u") + $argv) -WorkingDirectory $root -RedirectStandardOutput "$root\runs\$name.log" `
    -RedirectStandardError "$root\runs\$name.err" -WindowStyle Hidden -PassThru
  Note "$name pid $($p.Id)"; $p.WaitForExit()
  if (Select-String -Path "$root\runs\$name.err" -Pattern "Traceback" -Quiet) { Note "$name FAILED"; return $false }
  Note "$name finished"; return $true
}


if ((Step "phase53_run12" @("phase53.py", "run12")) -and (Step "phase53_run4b" @("phase53.py", "run4b"))) { $null = Step "phase53_analyze" @("phase53.py", "analyze") }
if ((Step "phase52_run12" @("phase52.py", "run12")) -and (Step "phase52_run4b" @("phase52.py", "run4b"))) { $null = Step "phase52_analyze" @("phase52.py", "analyze") }
Note "chain finished"
