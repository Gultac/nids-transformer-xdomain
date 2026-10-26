"""Quota probe: holds a GPU T4 x2 session for a fixed time so the weekly quota drop can be measured
(kaggle quota before/after). Answers whether T4 x2 is charged as one or two GPU-hours per hour."""
import subprocess
import time

print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, flush=True)
t0 = time.time()
time.sleep(600)
print(f"held session for {time.time() - t0:.0f} s", flush=True)
