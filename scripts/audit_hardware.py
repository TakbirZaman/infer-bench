#!/usr/bin/env python3
"""Hardware audit. Usage: python scripts/audit_hardware.py [--out audit.json]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["audit"] + sys.argv[1:]))
