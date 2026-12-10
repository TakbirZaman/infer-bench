#!/usr/bin/env python3
"""Write results/report.md. Usage: python scripts/generate_report.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["report"] + sys.argv[1:]))
