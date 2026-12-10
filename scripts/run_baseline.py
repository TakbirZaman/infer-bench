#!/usr/bin/env python3
"""Run the FP32/eager baseline experiment. Usage: python scripts/run_baseline.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["baseline"] + sys.argv[1:]))
