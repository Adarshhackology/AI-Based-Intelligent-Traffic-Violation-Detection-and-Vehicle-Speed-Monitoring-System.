"""Local environment & model diagnostic CLI for Smart Traffic AI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.utils import collect_diagnostics


def main() -> int:
    config_path = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "config.yaml"
    diag = collect_diagnostics(config_path)
    print("=== Smart Traffic AI System Diagnostics ===")
    print(json.dumps(diag, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
