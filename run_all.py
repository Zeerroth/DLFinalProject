"""Run the full pipeline (notebooks 01-08) in order as plain scripts.

Usage:
    python run_all.py
"""
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    "01_data_eda.py",
    "02_baselines.py",
    "03_core_models.py",
    "04_cost_threshold_analysis.py",
    "05_calibration_analysis.py",
    "06_interpretability.py",
    "07_tabnet_extension.py",
    "08_final_results_summary.py",
]

if __name__ == "__main__":
    for s in SCRIPTS:
        path = os.path.join(ROOT, "scripts", s)
        print("\n" + "=" * 70 + f"\nRUNNING {s}\n" + "=" * 70)
        runpy.run_path(path, run_name="__main__")
    print("\nAll notebooks complete.")
