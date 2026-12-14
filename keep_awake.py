"""Keep the laptop out of idle sleep while reflective_ai jobs run, on AC power only.

Holds ES_CONTINUOUS | ES_SYSTEM_REQUIRED (the same request the ecg-scg job's wrapper uses) only while
(a) a reflective_ai job (any script in JOBS) is alive and (b) the laptop is on AC.
On battery the request is released, so the normal sleep settings apply and the battery isn't drained
(--on-battery holds it there too; phase 67's chain pauses itself at 20% charge).
Exits after 30 minutes with no job alive, or after 4 days; the request ends with the process.
Nothing persistent is changed (no powercfg edits).
"""
import ctypes
import sys
import time

import psutil

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
JOBS = ("subject_edit.py", "build_neardup2.py", "fit_gate.py", "run_phase13.py", "build_paraphrases.py", "build_twohop.py", "phase14.py", "phase15.py", "phase16.py", "phase18.py", "phase18_pilot.py", "phase19.py", "phase20.py", "phase21.py", "phase22.py", "phase23.py", "build_neardup4.py", "dl12b.py", "build_twohop_use.py", "phase24.py", "phase25.py", "build_fresh25.py", "phase26.py", "phase27.py", "phase28.py", "local_system.py", "phase29.py", "phase30.py", "phase31.py", "build_rewordings.py", "phase32.py", "phase33.py", "phase34.py", "phase35.py", "phase36.py", "phase37.py", "phase38.py", "phase39.py", "phase40.py", "phase41.py", "phase42.py", "phase44.py", "phase45.py", "phase46.py", "phase47.py", "phase48.py", "phase49.py", "phase50.py", "phase51.py", "phase52.py", "phase53.py", "phase54.py", "phase56.py", "phase60.py", "phase62.py", "phase63.py", "phase65.py", "phase66.py", "phase67.py")


class SystemPowerStatus(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]


def on_ac():
    s = SystemPowerStatus()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
    return s.ACLineStatus == 1


def jobs_alive():
    for p in psutil.process_iter(["name", "cmdline"]):
        try:
            if (p.info["name"] or "").lower() == "python.exe" and any(
                    j in " ".join(p.info["cmdline"] or []) for j in JOBS):
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return False


def main():
    start, last_job, holding = time.time(), time.time(), None
    while time.time() - start < 4 * 86400:
        alive = jobs_alive()
        if alive:
            last_job = time.time()
        elif time.time() - last_job > 1800:
            break
        want = alive and (on_ac() or "--on-battery" in sys.argv)
        if want != holding:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if want else 0))
            print(time.strftime("%H:%M"), "holding no-sleep request" if want else
                  ("released (on battery)" if alive else "released (no job alive)"), flush=True)
            holding = want
        time.sleep(60)
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    print(time.strftime("%H:%M"), "exiting", flush=True)


if __name__ == "__main__":
    main()
