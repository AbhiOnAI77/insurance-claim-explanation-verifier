"""FastAPI microservice for Insurance Claim-Decision & EOB Faithfulness Verification."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, PlainTextResponse

from claim_explanation_verifier import __version__
from claim_explanation_verifier.api.schemas import (
    AuditFindingOut,
    BatchVerifyRequest,
    BatchVerifyResponse,
    ClauseCheckOut,
    HealthResponse,
    SignalContributionOut,
    TriageDecisionOut,
    TriageSummaryResponse,
    VerifyClaimRequest,
    VerifyClaimResponse,
)
from claim_explanation_verifier.core.config import DetectorConfig
from claim_explanation_verifier.domain.engine import (
    ClaimVerificationEngine,
    ClaimVerificationRequest,
    ClaimVerificationResult,
)
from claim_explanation_verifier.domain.triage_router import TriageBucket


def _result_to_response(res: ClaimVerificationResult) -> VerifyClaimResponse:
    return VerifyClaimResponse(
        verification_id=res.verification_id,
        claim_id=res.claim_id,
        policy_id=res.policy_id,
        line_of_business=res.line_of_business,
        triage=TriageDecisionOut(**res.triage.to_dict()),
        calibrated_probability=round(res.calibrated_probability, 4),
        clause_verifications=[
            ClauseCheckOut(**c.to_dict()) for c in res.audit_report.clause_checks
        ],
        audit_findings=[
            AuditFindingOut(**f.to_dict()) for f in res.audit_report.findings
        ],
        atomic_claims=res.claims,
        top_signal_contributions=[
            SignalContributionOut(**c) for c in res.contributions[:8]
        ],
        backend_mode=res.backend_mode,
        classifier_engine=res.classifier_engine,
        latency_seconds=round(res.latency_seconds, 4),
        warnings=res.warnings,
        report_url=f"/v1/claims/report/{res.verification_id}",
    )


def create_app(
    config: Optional[DetectorConfig] = None,
    engine: Optional[ClaimVerificationEngine] = None,
) -> FastAPI:
    """Create a configured FastAPI application instance."""
    if engine is None:
        cfg = config or DetectorConfig(
            backend=os.environ.get("CLAIM_VERIFIER_BACKEND", "cpu"),
            mode=os.environ.get("CLAIM_VERIFIER_MODE", "full"),
            device=os.environ.get("CLAIM_VERIFIER_DEVICE", "cuda:0"),
            audit_db_path=(
                Path(os.environ["CLAIM_VERIFIER_DB"])
                if os.environ.get("CLAIM_VERIFIER_DB")
                else None
            ),
        )
        engine = ClaimVerificationEngine(config=cfg)

    application = FastAPI(
        title="Insurance Claim-Decision & EOB Faithfulness Verifier API",
        version=__version__,
        description=(
            "Pre-dispatch QA service verifying LLM-drafted Explanations of Benefits (EOBs) "
            "and claim denial letters against indexed insurance policy schedules, exclusions, "
            "and adjuster notes with 3-way calibration-driven triage and Appeal-Defense reports."
        ),
    )
    application.state.engine = engine

    @application.get("/health", response_model=HealthResponse, tags=["Operations"])
    def health() -> HealthResponse:
        eng: ClaimVerificationEngine = application.state.engine
        verified = (
            not eng.classifier.expected_sha256
            or eng.classifier.actual_sha256 == eng.classifier.expected_sha256
        )
        return HealthResponse(
            status="ok",
            version=__version__,
            backend_mode=eng.extractor.backend_name,
            classifier_engine=eng.classifier.runtime_engine,
            model_sha256_verified=verified,
            model_sha256=eng.classifier.actual_sha256,
        )

    @application.get("/v1/model-card", tags=["Model Governance"])
    def get_model_card() -> JSONResponse:
        eng: ClaimVerificationEngine = application.state.engine
        payload = dict(eng.classifier.card)
        payload["runtime_backend"] = eng.extractor.backend_name
        payload["classifier_engine"] = eng.classifier.runtime_engine
        payload["triage_thresholds"] = {
            "auto_send_max": eng.config.triage_thresholds.auto_send_max,
            "adjuster_review_max": eng.config.triage_thresholds.adjuster_review_max,
        }
        return JSONResponse(content=payload)

    @application.post(
        "/v1/claims/verify",
        response_model=VerifyClaimResponse,
        tags=["Claims Verification"],
    )
    def verify_claim(body: VerifyClaimRequest) -> VerifyClaimResponse:
        eng: ClaimVerificationEngine = application.state.engine
        try:
            res = eng.verify(
                ClaimVerificationRequest(
                    letter_text=body.letter_text,
                    policy_schedule=body.policy_schedule,
                    exclusions=body.exclusions,
                    adjuster_notes=body.adjuster_notes,
                    claim_id=body.claim_id,
                    policy_id=body.policy_id,
                    line_of_business=body.line_of_business,
                    claimant_question=body.claimant_question,
                    correspondence_history=body.correspondence_history,
                    task=body.task,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _result_to_response(res)

    @application.post(
        "/v1/claims/verify/batch",
        response_model=BatchVerifyResponse,
        tags=["Claims Verification"],
    )
    def verify_claims_batch(body: BatchVerifyRequest) -> BatchVerifyResponse:
        eng: ClaimVerificationEngine = application.state.engine
        reqs = [
            ClaimVerificationRequest(
                letter_text=item.letter_text,
                policy_schedule=item.policy_schedule,
                exclusions=item.exclusions,
                adjuster_notes=item.adjuster_notes,
                claim_id=item.claim_id,
                policy_id=item.policy_id,
                line_of_business=item.line_of_business,
                claimant_question=item.claimant_question,
                correspondence_history=item.correspondence_history,
                task=item.task,
            )
            for item in body.items
        ]
        results = eng.verify_batch(reqs)
        dist = {b.value: 0 for b in TriageBucket}
        override_count = 0
        prob_sum = 0.0
        for r in results:
            dist[r.triage.bucket.value] += 1
            override_count += int(r.triage.override_triggered)
            prob_sum += r.calibrated_probability
        total = len(results)
        rates = {k: round(v / total, 4) if total else 0.0 for k, v in dist.items()}
        return BatchVerifyResponse(
            total=total,
            triage_distribution=dist,
            triage_rates=rates,
            override_count=override_count,
            mean_probability=round(prob_sum / total, 4) if total else 0.0,
            results=[_result_to_response(r) for r in results],
        )

    @application.get(
        "/v1/claims/triage-summary",
        response_model=TriageSummaryResponse,
        tags=["Analytics & Governance"],
    )
    def triage_summary() -> TriageSummaryResponse:
        eng: ClaimVerificationEngine = application.state.engine
        summary: Dict[str, Any] = eng.metrics_store.get_summary()
        return TriageSummaryResponse(**summary)

    @application.get(
        "/v1/claims/report/{verification_id}",
        tags=["Appeal-Defense Reports"],
        response_model=None,
    )
    def get_report(
        verification_id: str,
        format: str = Query(default="json", pattern="^(json|markdown)$"),
    ) -> Any:
        eng: ClaimVerificationEngine = application.state.engine
        stored = eng.metrics_store.get_report(verification_id)
        if stored is None:
            raise HTTPException(
                status_code=404,
                detail=f"Verification report '{verification_id}' not found.",
            )
        if format == "markdown":
            return PlainTextResponse(content=stored["markdown"], media_type="text/markdown")
        return JSONResponse(content=stored["json"])

    return application


app = create_app()


def run_server() -> None:
    """Console entry point (`claim-verifier-api`)."""
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the Claims Faithfulness Verifier FastAPI server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default=os.environ.get("CLAIM_VERIFIER_BACKEND", "cpu"))
    parser.add_argument("--mode", choices=("full", "fast"), default=os.environ.get("CLAIM_VERIFIER_MODE", "full"))
    parser.add_argument("--db", default=os.environ.get("CLAIM_VERIFIER_DB", ""))
    args = parser.parse_args()

    os.environ["CLAIM_VERIFIER_BACKEND"] = args.backend
    os.environ["CLAIM_VERIFIER_MODE"] = args.mode
    if args.db:
        os.environ["CLAIM_VERIFIER_DB"] = args.db

    configured_app = create_app()
    uvicorn.run(configured_app, host=args.host, port=args.port)


if __name__ == "__main__":
    run_server()
