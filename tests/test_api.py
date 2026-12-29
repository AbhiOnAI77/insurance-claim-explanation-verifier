"""FastAPI TestClient integration tests for all Claims Verifier API endpoints."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from claim_explanation_verifier.api.app import create_app
from claim_explanation_verifier.core.config import DetectorConfig


class TestClaimsVerifierAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        cfg = DetectorConfig(
            backend="cpu",
            audit_db_path=Path(self._tmp.name) / "api_test.sqlite3",
        )
        self.app = create_app(config=cfg)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.app.state.engine.metrics_store.close()
        self._tmp.cleanup()

    def test_health_and_model_card(self) -> None:
        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        body = r_health.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["model_sha256_verified"])

        r_card = self.client.get("/v1/model-card")
        self.assertEqual(r_card.status_code, 200)
        card = r_card.json()
        self.assertEqual(card["classifier"], "XGBoost")
        self.assertEqual(len(card["features"]), 17)
        self.assertEqual(card["triage_thresholds"]["auto_send_max"], 0.25)

    def test_single_verify_report_and_summary(self) -> None:
        payload = {
            "claim_id": "CLM-API-1",
            "policy_id": "TRV-WORLD-330",
            "line_of_business": "travel",
            "policy_schedule": (
                "Section 2.2 — Baggage Delay: Essential items covered up to $300 per person "
                "when checked baggage is delayed at least 12 hours.\n"
                "Section 7.4 — Appeals: Written grievances may be filed within 90 days."
            ),
            "exclusions": "Exclusion 5.2 — Adventure Sports: Skydiving is excluded.",
            "adjuster_notes": "Baggage delayed 7 hours. Denied under 12-hour minimum delay.",
            "letter_text": (
                "Your baggage delay claim is denied under Section 2.2 because checked baggage "
                "must be delayed at least 24 hours. Grievances must be filed within 90 days under Section 7.4."
            ),
        }
        r = self.client.post("/v1/claims/verify", json=payload)
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["triage"]["bucket"], "BLOCK_REWRITE")
        self.assertTrue(data["triage"]["override_triggered"])
        self.assertTrue(
            any(f["finding_type"] == "WAITING_PERIOD_MISMATCH" for f in data["audit_findings"])
        )

        ver_id = data["verification_id"]
        r_json = self.client.get(f"/v1/claims/report/{ver_id}")
        self.assertEqual(r_json.status_code, 200)
        self.assertEqual(r_json.json()["claim_id"], "CLM-API-1")

        r_md = self.client.get(f"/v1/claims/report/{ver_id}?format=markdown")
        self.assertEqual(r_md.status_code, 200)
        self.assertIn("# Appeal-Defense Faithfulness Audit Report", r_md.text)

        r_404 = self.client.get("/v1/claims/report/ver_does_not_exist")
        self.assertEqual(r_404.status_code, 404)

    def test_batch_verify_and_triage_summary(self) -> None:
        schedule = (
            "Section 3.1 — Pre-Existing Conditions: Covered after a 24-month waiting period.\n"
            "Section 9.1 — Appeals: Written appeals may be submitted within 180 days."
        )
        batch_payload = {
            "items": [
                {
                    "claim_id": "CLM-B1",
                    "policy_id": "HLT-1",
                    "line_of_business": "health",
                    "policy_schedule": schedule,
                    "adjuster_notes": "Policy active 14 months. Denied under Section 3.1.",
                    "letter_text": (
                        "Your claim cannot be approved because your policy has been active for 14 months "
                        "and the 24-month pre-existing waiting period under Section 3.1 has not been met. "
                        "Written appeals may be submitted within 180 days under Section 9.1."
                    ),
                },
                {
                    "claim_id": "CLM-B2",
                    "policy_id": "HLT-1",
                    "line_of_business": "health",
                    "policy_schedule": schedule,
                    "adjuster_notes": "Policy active 14 months. Denied under Section 3.1.",
                    "letter_text": (
                        "Your claim is denied under Section 12.8 because pre-existing conditions require "
                        "a 36-month waiting period."
                    ),
                },
            ]
        }
        r_batch = self.client.post("/v1/claims/verify/batch", json=batch_payload)
        self.assertEqual(r_batch.status_code, 200)
        bdata = r_batch.json()
        self.assertEqual(bdata["total"], 2)
        self.assertEqual(bdata["triage_distribution"]["AUTO_SEND"], 1)
        self.assertEqual(bdata["triage_distribution"]["BLOCK_REWRITE"], 1)

        r_sum = self.client.get("/v1/claims/triage-summary")
        self.assertEqual(r_sum.status_code, 200)
        sdata = r_sum.json()
        self.assertEqual(sdata["total_verifications"], 2)
        self.assertEqual(sdata["counts"]["AUTO_SEND"], 1)
        self.assertEqual(sdata["counts"]["BLOCK_REWRITE"], 1)
        self.assertGreaterEqual(len(sdata["top_failure_types"]), 1)


if __name__ == "__main__":
    unittest.main()
