"""Convenience entrypoint for running the SentinelPIN pipeline locally or in CI."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.runner import main

if __name__ == "__main__":
    main()
