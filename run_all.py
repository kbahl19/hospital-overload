"""Run the whole pipeline, from the public files in data/raw/ to the results table and chart."""
import subprocess
import sys
import time
from pathlib import Path

STEPS = [
    "01_build_panel.py",
    "02_outside_signals.py",
    "03_growth_forecasts.py",
    "04_epidemic_model.py",
    "05_build_inputs.py",
    "06_patient_counts.py",
    "07_filling_up.py",
    "08_comparisons.py",
    "09_results.py",
    "10_new_york.py",
]

for step in STEPS:
    print(f"== {step}", flush=True)
    start = time.time()
    subprocess.run([sys.executable, str(Path(__file__).parent / "scripts" / step)], check=True)
    print(f"   done in {time.time() - start:.0f}s", flush=True)
