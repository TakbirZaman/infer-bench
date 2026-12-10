#!/usr/bin/env python3
"""Run the controlled ablation study. Usage: python scripts/run_ablation.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["ablation"] + sys.argv[1:]))
