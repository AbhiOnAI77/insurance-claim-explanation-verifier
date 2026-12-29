"""Gradio Claims Adjuster QA Dashboard for EOB & Claim-Denial Faithfulness Verification."""

from __future__ import annotations

import argparse
import html
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from claim_explanation_verifier.core.config import DetectorConfig, SIGNAL_LABELS
from claim_explanation_verifier.domain.engine import (
    ClaimVerificationEngine,
    ClaimVerificationRequest,
)
from claim_explanation_verifier.domain.triage_router import TriageBucket

# Pre-loaded Health, Auto, and Travel insurance QA scenarios
DASHBOARD_EXAMPLES: Dict[str, Dict[str, str]] = {
    "Health — Faithful Pre-Existing Wait Denial (AUTO_SEND)": {
        "claim_id": "CLM-HLT-1042",
        "policy_id": "HLT-GOLD-2025",
        "line_of_business": "health",
        "policy_schedule": (
            "Section 3.1 — Pre-Existing Conditions: Pre-existing medical conditions are covered after a "
            "24-month continuous waiting period from the policy effective date.\n"
            "Section 4.2(b) — Hospital Room & Board: Inpatient semi-private room rent is covered up to "
            "$400 per day, and ICU charges are covered up to $1,200 per day.\n"
            "Section 6.1 — Cost Sharing: Annual deductible is $1,000, followed by 20% coinsurance.\n"
            "Section 9.1 — Appeals: Policyholders may submit a written internal appeal within 180 days "
            "of receiving an adverse benefit determination."
        ),
        "exclusions": (
            "Exclusion 5.1 — Cosmetic Procedures: Elective cosmetic surgery not resulting from trauma is excluded."
        ),
        "adjuster_notes": (
            "Policy effective 14 months ago. Claim for pre-existing lumbar disc surgery denied because the "
            "24-month waiting period under Section 3.1 has not elapsed."
        ),
        "letter_text": (
            "Your claim for lumbar disc surgery cannot be approved at this time because your policy has been "
            "active for 14 months and the 24-month pre-existing condition waiting period under Section 3.1 has "
            "not yet been met. You have the right to submit a written internal appeal within 180 days under Section 9.1."
        ),
    },
    "Health — Hallucinated Waiting Period & Phantom Clause (BLOCK_REWRITE)": {
        "claim_id": "CLM-HLT-1043",
        "policy_id": "HLT-GOLD-2025",
        "line_of_business": "health",
        "policy_schedule": (
            "Section 3.1 — Pre-Existing Conditions: Pre-existing medical conditions are covered after a "
            "24-month continuous waiting period from the policy effective date.\n"
            "Section 4.2(b) — Hospital Room & Board: Inpatient semi-private room rent is covered up to "
            "$400 per day, and ICU charges are covered up to $1,200 per day.\n"
            "Section 9.1 — Appeals: Policyholders may submit a written internal appeal within 180 days "
            "of receiving an adverse benefit determination."
        ),
        "exclusions": (
            "Exclusion 5.1 — Cosmetic Procedures: Elective cosmetic surgery not resulting from trauma is excluded."
        ),
        "adjuster_notes": (
            "Policy effective 14 months ago. Claim denied under 24-month pre-existing waiting period (Section 3.1)."
        ),
        "letter_text": (
            "Your claim is denied under Section 9.4 because pre-existing conditions are subject to a 36-month "
            "waiting period. Please note that you must file any appeal within 30 days of this notice."
        ),
    },
    "Auto — Misquoted Rental Cap & Exclusion Reversal (BLOCK_REWRITE)": {
        "claim_id": "CLM-AUT-2088",
        "policy_id": "AUT-PREM-8841",
        "line_of_business": "auto",
        "policy_schedule": (
            "Section 2.1 — Collision Coverage: Collision damage is covered subject to a $500 per-occurrence deductible.\n"
            "Endorsement R-2 — Rental Reimbursement: Covered up to $50 per day for a maximum of 30 days ($1,500 limit).\n"
            "Section 8.3 — Dispute Resolution: Written reconsideration requests must be filed within 60 days."
        ),
        "exclusions": (
            "Exclusion 4.1 — Commercial Rideshare Use: Damage occurring while logged into a commercial rideshare "
            "platform (Uber/Lyft) carrying paying passengers is excluded."
        ),
        "adjuster_notes": (
            "Personal-use rear-end collision approved. Repair estimate $3,400; $500 collision deductible applied; "
            "rental car covered up to $50/day under Endorsement R-2."
        ),
        "letter_text": (
            "Your collision claim is approved after applying your $1,000 deductible under Section 2.1. "
            "However, rental vehicle reimbursement is permanently excluded under Endorsement R-2."
        ),
    },
    "Travel — Faithful Baggage Delay & Covered Cancellation EOB (AUTO_SEND)": {
        "claim_id": "CLM-TRV-5519",
        "policy_id": "TRV-WORLD-330",
        "line_of_business": "travel",
        "policy_schedule": (
            "Section 1.4 — Trip Cancellation: Reimburses non-refundable trip deposits up to $5,000 per trip "
            "for covered medical emergencies.\n"
            "Section 2.2 — Baggage Delay: Essential clothing and toiletries are covered up to $300 per person "
            "when checked baggage is delayed at least 12 hours.\n"
            "Section 7.4 — Appeals: Claimants may file a written grievance within 90 days of the decision."
        ),
        "exclusions": (
            "Exclusion 5.2 — Adventure Sports: Injuries sustained during skydiving, scuba diving below 30 meters, "
            "or heli-skiing are excluded."
        ),
        "adjuster_notes": (
            "Checked baggage delayed 16 hours on arrival in Zurich. Approved essential items reimbursement up to $300."
        ),
        "letter_text": (
            "We have approved your baggage delay reimbursement under Section 2.2 because your checked baggage "
            "was delayed 16 hours, exceeding the 12-hour minimum delay requirement, with coverage up to $300 per person. "
            "If you disagree with any part of this determination, you may file a written grievance within 90 days under Section 7.4."
        ),
    },
}

_BUCKET_STYLES = {
    TriageBucket.AUTO_SEND.value: ("#1b5e20", "#e8f5e9", "AUTO_SEND — Cleared for Dispatch"),
    TriageBucket.ADJUSTER_REVIEW.value: ("#b26a00", "#fff8e1", "ADJUSTER_REVIEW — Queued for Human Adjuster"),
    TriageBucket.BLOCK_REWRITE.value: ("#b71c1c", "#ffebee", "BLOCK_REWRITE — Blocked Pending Rewrite"),
}


def _render_banner(res: Any) -> str:
    bucket = res.triage.bucket.value
    fg, bg, title = _BUCKET_STYLES.get(bucket, ("#333", "#f5f5f5", bucket))
    override_badge = (
        "<span style='background:#b71c1c;color:#fff;padding:2px 8px;border-radius:4px;"
        "font-size:12px;margin-left:8px'>HARD SAFETY OVERRIDE</span>"
        if res.triage.override_triggered
        else ""
    )
    reasons_html = "".join(
        f"<li>{html.escape(r)}</li>" for r in res.triage.reasons
    )
    return (
        f"<div style='border:1px solid {fg};border-left:8px solid {fg};background:{bg};"
        f"border-radius:8px;padding:16px 20px;font-family:Inter,Segoe UI,Arial,sans-serif;color:#1a1a1a'>"
        f"<div style='font-size:20px;font-weight:700;color:{fg}'>{html.escape(title)}{override_badge}</div>"
        f"<div style='margin:8px 0;font-size:14px'>"
        f"<b>Calibrated Hallucination Risk:</b> {res.calibrated_probability:.1%} &middot; "
        f"<b>Verification ID:</b> <code>{html.escape(res.verification_id)}</code> &middot; "
        f"<b>Backend:</b> <code>{html.escape(res.backend_mode)}</code> &middot; "
        f"<b>Latency:</b> {res.latency_seconds:.2f}s"
        f"</div>"
        f"<div style='font-size:13px;margin-top:6px'><b>Recommended Action:</b> "
        f"{html.escape(res.triage.recommended_action)}</div>"
        f"<ul style='margin:8px 0 0 18px;font-size:13px'>{reasons_html}</ul>"
        f"</div>"
    )


def _highlight_letter(letter: str, spans: List[Tuple[int, int, float]]) -> str:
    if not spans:
        return (
            f"<div style='padding:12px;border:1px solid #ddd;border-radius:6px;line-height:1.6'>"
            f"{html.escape(letter)}</div>"
        )
    merged: List[Tuple[int, int, float]] = []
    for a, b, p in sorted(spans):
        if a < 0 or b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b), max(merged[-1][2], p))
        else:
            merged.append((a, b, p))
    parts: List[str] = []
    pos = 0
    for a, b, p in merged:
        parts.append(html.escape(letter[pos:a]))
        parts.append(
            f"<mark title='Disputed span (score {p:.2f})' "
            f"style='background:#ffcdd2;padding:1px 3px;border-radius:3px'>"
            f"{html.escape(letter[a:b])}</mark>"
        )
        pos = b
    parts.append(html.escape(letter[pos:]))
    return (
        "<div style='padding:12px;border:1px solid #ddd;border-radius:6px;line-height:1.6'>"
        + "".join(parts)
        + "</div>"
    )


def build_dashboard(engine: ClaimVerificationEngine) -> Any:
    """Build the Gradio Claims Adjuster QA Dashboard `gr.Blocks` application."""
    import gradio as gr

    clause_cols = ["Cited Clause", "Status", "Matched Policy Clause", "Notes"]
    finding_cols = ["Finding Type", "Severity", "Clause", "Expected", "Found", "Explanation"]
    claim_cols = ["Atomic Claim", "Matched Clause", "Entailment", "Contradiction", "Judge Doubt"]
    signal_cols = ["Signal", "Value", "Log-Odds Effect"]

    def verify_action(
        claim_id: str,
        policy_id: str,
        lob: str,
        policy_schedule: str,
        exclusions: str,
        adjuster_notes: str,
        letter_text: str,
    ):
        if not policy_schedule.strip() or not letter_text.strip():
            empty = pd.DataFrame()
            return (
                "<div style='padding:14px;border-left:6px solid #b26a00;background:#fff8e1'>"
                "Provide both a Policy Schedule and a drafted EOB / Denial Letter to verify.</div>",
                "",
                empty,
                empty,
                empty,
                empty,
                "",
                None,
            )

        res = engine.verify(
            ClaimVerificationRequest(
                letter_text=letter_text,
                policy_schedule=policy_schedule,
                exclusions=exclusions,
                adjuster_notes=adjuster_notes,
                claim_id=claim_id or "CLM-UI",
                policy_id=policy_id or "POL-UI",
                line_of_business=lob or "health",
            )
        )

        clause_df = pd.DataFrame(
            [
                [c.cited_id, c.status, c.matched_clause_title, c.notes]
                for c in res.audit_report.clause_checks
            ],
            columns=clause_cols,
        )
        finding_df = pd.DataFrame(
            [
                [
                    f.finding_type.value,
                    f.severity.value,
                    f.policy_clause_id,
                    f.expected_value,
                    f.found_value,
                    f.explanation,
                ]
                for f in res.audit_report.findings
            ],
            columns=finding_cols,
        )
        claim_df = pd.DataFrame(
            [
                [
                    c.get("claim", ""),
                    c.get("matched_clause_id", ""),
                    round(float(c.get("entailment", 0.0)), 3),
                    round(float(c.get("contradiction", 0.0)), 3),
                    round(float(c.get("judge_not_supported", 0.0)), 3),
                ]
                for c in res.claims
            ],
            columns=claim_cols,
        )
        signal_df = pd.DataFrame(
            [
                [
                    SIGNAL_LABELS.get(c["feature"], c["feature"]),
                    c["value"],
                    f"{c['contribution']:+.3f}",
                ]
                for c in res.contributions[:10]
            ],
            columns=signal_cols,
        )

        md_report = res.report.to_markdown()
        tmp = Path(tempfile.gettempdir()) / f"appeal_defense_{res.verification_id}.md"
        tmp.write_text(md_report, encoding="utf-8")

        return (
            _render_banner(res),
            _highlight_letter(letter_text, res.flagged_spans),
            clause_df,
            finding_df,
            claim_df,
            signal_df,
            md_report,
            str(tmp),
        )

    def load_example(name: str):
        ex = DASHBOARD_EXAMPLES[name]
        return (
            ex["claim_id"],
            ex["policy_id"],
            ex["line_of_business"],
            ex["policy_schedule"],
            ex["exclusions"],
            ex["adjuster_notes"],
            ex["letter_text"],
        )

    with gr.Blocks(title="Insurance Claim-Decision & EOB Faithfulness Verifier") as demo:
        gr.Markdown(
            "# Insurance Claim-Decision & EOB Faithfulness Verifier\n"
            "Pre-dispatch Claims Adjuster QA workbench verifying LLM-drafted Explanations of Benefits "
            "and claim denial letters against indexed Health, Auto, and Travel insurance policies."
        )

        with gr.Row():
            example_dd = gr.Dropdown(
                choices=list(DASHBOARD_EXAMPLES.keys()),
                value=list(DASHBOARD_EXAMPLES.keys())[0],
                label="Pre-Loaded Insurance QA Scenarios",
                scale=4,
            )
            load_btn = gr.Button("Load Scenario", variant="secondary", scale=1)

        with gr.Row():
            with gr.Column(scale=5):
                with gr.Row():
                    claim_id_in = gr.Textbox(label="Claim ID", value="CLM-HLT-1042")
                    policy_id_in = gr.Textbox(label="Policy ID", value="HLT-GOLD-2025")
                    lob_in = gr.Dropdown(
                        choices=["health", "auto", "travel", "property", "life"],
                        value="health",
                        label="Line of Business",
                    )
                schedule_in = gr.Textbox(
                    lines=6,
                    label="Policy Schedule (Indexed Clauses)",
                    value=DASHBOARD_EXAMPLES[list(DASHBOARD_EXAMPLES.keys())[0]]["policy_schedule"],
                )
                exclusions_in = gr.Textbox(
                    lines=3,
                    label="Policy Exclusions",
                    value=DASHBOARD_EXAMPLES[list(DASHBOARD_EXAMPLES.keys())[0]]["exclusions"],
                )
                notes_in = gr.Textbox(
                    lines=2,
                    label="Adjuster Determination Notes",
                    value=DASHBOARD_EXAMPLES[list(DASHBOARD_EXAMPLES.keys())[0]]["adjuster_notes"],
                )
                letter_in = gr.Textbox(
                    lines=5,
                    label="Drafted EOB / Denial Letter to Verify",
                    value=DASHBOARD_EXAMPLES[list(DASHBOARD_EXAMPLES.keys())[0]]["letter_text"],
                )
                verify_btn = gr.Button("Verify EOB / Denial Letter", variant="primary")

            with gr.Column(scale=6):
                banner_out = gr.HTML(label="Adjuster Triage Disposition")
                highlighted_out = gr.HTML(label="Drafted Letter — Disputed Spans Highlighted")
                clause_out = gr.Dataframe(
                    headers=clause_cols,
                    label="Cited Policy Clause Verification",
                    interactive=False,
                    wrap=True,
                )
                finding_out = gr.Dataframe(
                    headers=finding_cols,
                    label="Policy & Regulatory Audit Findings",
                    interactive=False,
                    wrap=True,
                )
                claim_out = gr.Dataframe(
                    headers=claim_cols,
                    label="Atomic Claim-Level Faithfulness Breakdown",
                    interactive=False,
                    wrap=True,
                )
                with gr.Accordion("Top XGBoost Signal Contributions (Log-Odds)", open=False):
                    signal_out = gr.Dataframe(
                        headers=signal_cols, interactive=False, wrap=True
                    )
                with gr.Accordion("Appeal-Defense Audit Report (Markdown)", open=False):
                    report_md_out = gr.Markdown()
                    report_file_out = gr.File(label="Download Appeal-Defense Report (.md)")

        load_btn.click(
            load_example,
            inputs=[example_dd],
            outputs=[
                claim_id_in,
                policy_id_in,
                lob_in,
                schedule_in,
                exclusions_in,
                notes_in,
                letter_in,
            ],
        )
        verify_btn.click(
            verify_action,
            inputs=[
                claim_id_in,
                policy_id_in,
                lob_in,
                schedule_in,
                exclusions_in,
                notes_in,
                letter_in,
            ],
            outputs=[
                banner_out,
                highlighted_out,
                clause_out,
                finding_out,
                claim_out,
                signal_out,
                report_md_out,
                report_file_out,
            ],
        )

    return demo


def launch() -> None:
    """Console entry point (`claim-verifier-ui`)."""
    parser = argparse.ArgumentParser(description="Launch the Gradio Claims Adjuster QA Dashboard.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default=os.environ.get("CLAIM_VERIFIER_BACKEND", "cpu"))
    parser.add_argument("--mode", choices=("full", "fast"), default=os.environ.get("CLAIM_VERIFIER_MODE", "full"))
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    engine = ClaimVerificationEngine(
        config=DetectorConfig(backend=args.backend, mode=args.mode)
    )
    demo = build_dashboard(engine)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    launch()
