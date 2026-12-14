# Phase 66: the write policy inside local_system.py, live.   (log: runs\phase66_chain.log)
$root = Split-Path $PSScriptRoot; $py = "$root\venv\Scripts\python.exe"; $log = "$root\runs\phase66_chain.log"
$env:PYTHONIOENCODING = "utf-8"; $o = "runs/gemma3-4b-phase66"

function Note($m) { "$(Get-Date -Format 'MM-dd HH:mm') $m" | Out-File -Append -Encoding utf8 $log }
function Step($name, $argv) {
  $p = Start-Process $py -ArgumentList (@("-u") + $argv) -WorkingDirectory $root -RedirectStandardOutput "$root\runs\phase66_$name.log" `
    -RedirectStandardError "$root\runs\phase66_$name.err" -WindowStyle Hidden -PassThru
  Note "$name pid $($p.Id)"; $p.WaitForExit()
  if (Select-String -Path "$root\runs\phase66_$name.err" -Pattern "Traceback" -Quiet) { Note "$name FAILED"; return $false }
  Note "$name finished"; return $true
}

$ok = (Step "correct" @("local_system.py", "correct", "$o/feedback.csv", "$o/store")) -and
      (Step "answer1" @("local_system.py", "$o/questions.csv", "$o/store", "$o/answers_at_once")) -and
      (Step "review" @("phase66.py", "review")) -and
      (Step "approve" @("local_system.py", "approve", "$o/store")) -and
      (Step "answer2" @("local_system.py", "$o/genuine_questions.csv", "$o/store", "$o/answers_reviewed")) -and
      (Step "analyze" @("phase66.py", "analyze"))
Note "chain finished"
