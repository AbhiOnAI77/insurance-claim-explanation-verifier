"""End-to-end tests for the `verify-claims-batch` CLI."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from claim_explanation_verifier.cli import main as cli_main


class TestBatchCLI(unittest.TestCase):
    def test_cli_batch_jsonl_end_to_end(self) -> None:
        sample_records = [
            {
                "claim_id": "CLM-CLI-1",
                "policy_id": "AUT-100",
                "line_of_business": "auto",
                "policy_schedule": (
                    "Section 2.1 — Collision Coverage: Collision damage is covered subject to a $500 deductible.\n"
                    "Section 8.1 — Appeals: Written disputes may be filed within 60 days."
                ),
                "exclusions": "Exclusion 4.1 — Commercial Rideshare: Commercial rideshare losses are excluded.",
                "adjuster_notes": "Approved collision repair ($2,400) less $500 deductible.",
                "letter_text": (
                    "Your collision repair claim has been approved under Section 2.1 after applying your "
                    "$500 collision deductible. Written disputes may be filed within 60 days under Section 8.1."
                ),
            },
            {
                "claim_id": "CLM-CLI-2",
                "policy_id": "AUT-100",
                "line_of_business": "auto",
                "policy_schedule": (
                    "Section 2.1 — Collision Coverage: Collision damage is covered subject to a $500 deductible.\n"
                    "Section 8.1 — Appeals: Written disputes may be filed within 60 days."
                ),
                "exclusions": "Exclusion 4.1 — Commercial Rideshare: Commercial rideshare losses are excluded.",
                "adjuster_notes": "Approved collision repair ($2,400) less $500 deductible.",
                "letter_text": (
                    "Your collision repair claim is subject to a $1,250 deductible under Section 9.9."
                ),
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_jsonl = tmp_dir / "batch.jsonl"
            out_dir = tmp_dir / "outputs"
            in_jsonl.write_text(
                "\n".join(json.dumps(r) for r in sample_records) + "\n",
                encoding="utf-8",
            )

            rc = cli_main(
                [
                    "--input",
                    str(in_jsonl),
                    "--output-dir",
                    str(out_dir),
                    "--backend",
                    "cpu",
                    "--format",
                    "both",
                ]
            )
            self.assertEqual(rc, 0)

            summary = json.loads((out_dir / "batch_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["total_verifications"], 2)
            self.assertEqual(summary["counts"]["AUTO_SEND"], 1)
            self.assertEqual(summary["counts"]["BLOCK_REWRITE"], 1)

            with open(out_dir / "triaged_claims.csv", encoding="utf-8", newline="") as fh:
                csv_rows = list(csv.DictReader(fh))
            self.assertEqual(len(csv_rows), 2)
            self.assertEqual(csv_rows[0]["triage_bucket"], "AUTO_SEND")
            self.assertEqual(csv_rows[1]["triage_bucket"], "BLOCK_REWRITE")

            jsonl_lines = [
                json.loads(l)
                for l in (out_dir / "triaged_claims.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            self.assertEqual(len(jsonl_lines), 2)

            reports = list((out_dir / "appeal_defense_reports").glob("*.md"))
            self.assertEqual(len(reports), 2)


if __name__ == "__main__":
    unittest.main()
