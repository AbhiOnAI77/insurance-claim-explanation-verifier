#!/usr/bin/env python3
"""CLI wrapper to run the Insurance Policy & EOB Faithfulness Evaluation Suite."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly as `python eval/run_eval.py` without editable install
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from claim_explanation_verifier.eval_runner import main

if __name__ == "__main__":
    raise SystemExit(main())
