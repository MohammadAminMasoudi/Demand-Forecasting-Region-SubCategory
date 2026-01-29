import os
import sys

# Make 'src' importable when running from repo root
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from demand_forecasting.pipeline import run_pipeline

if __name__ == "__main__":
    run_pipeline()
