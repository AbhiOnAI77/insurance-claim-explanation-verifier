"""Abbreviation-aware sentence splitting, text normalization, and input formatting."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Set

from claim_explanation_verifier.core.config import TASKS

# Insurance, legal, medical, and general abbreviations that must not trigger a sentence break.
_ABBREV_LOOKBEHINDS = (
    r"(?<!\bMr\.)"
    r"(?<!\bMrs\.)"
    r"(?<!\bMs\.)"
    r"(?<!\bDr\.)"
    r"(?<!\bProf\.)"
    r"(?<!\bJr\.)"
    r"(?<!\bSr\.)"
    r"(?<!\bSt\.)"
    r"(?<!\bvs\.)"
    r"(?<!\bInc\.)"
    r"(?<!\bLtd\.)"
    r"(?<!\bCorp\.)"
    r"(?<!\bCo\.)"
    r"(?<!\bDept\.)"
    r"(?<!\bIns\.)"
    r"(?<!\bSec\.)"
    r"(?<!\bCl\.)"
    r"(?<!\bArt\.)"
    r"(?<!\bNo\.)"
    r"(?<!\bExcl\.)"
    r"(?<!\bEnd\.)"
    r"(?<!\bPar\.)"
    r"(?<!\bSub\.)"
    r"(?<!\bCh\.)"
    r"(?<!\bFig\.)"
    r"(?<!\be\.g\.)"
    r"(?<!\bi\.e\.)"
    r"(?<!\bU\.S\.)"
    r"(?<!\bU\.K\.)"
    r"(?<!\bE\.O\.B\.)"
)

_SENT_SPLIT = re.compile(
    _ABBREV_LOOKBEHINDS + r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])"
)

# Fixes missing spaces after periods (e.g., "covered.Section 4") while avoiding decimal/clause numbers (4.2)
_GLUED = re.compile(r"(?<=[a-z\)])\.(?=[A-Z])")

_STOPWORDS: Set[str] = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "as",
    "that", "this", "these", "those", "it", "its", "and", "or", "but",
    "has", "have", "had", "do", "does", "did", "will", "would", "shall",
    "may", "can", "could", "should", "your", "our", "we", "you", "their",
    "please", "dear", "sincerely", "regards",
}

SUMMAC_MAX_RESP_SENTS = 20


def clean_text(text: Any) -> str:
    """Normalize whitespace and separate glued sentence boundaries."""
    raw = str(text or "")
    raw = _GLUED.sub(". ", raw)
    return re.sub(r"\s+", " ", raw).strip()


def split_sents(text: Any) -> List[str]:
    """Split text into sentences without breaking on insurance/legal/medical abbreviations."""
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    if not normalized:
        return []
    sents = [s.strip() for s in _SENT_SPLIT.split(normalized) if len(s.strip()) >= 3]
    return sents or [normalized]


def content_tokens(text: Any) -> Set[str]:
    """Extract lowercase alphanumeric content tokens excluding stopwords."""
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", str(text or "").lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    }


def whole_statement(ex: Dict[str, Any]) -> str:
    """Rewrite a short QA response as a self-contained statement for NLI/LLM judging."""
    return f'The answer to the question "{ex["question"]}" is: {ex["response"]}'


def user_query(ex: Dict[str, Any]) -> str:
    """Return the active user request from dialogue history or the question field."""
    if ex.get("task") == "dialogue":
        users = [
            line[6:]
            for line in str(ex.get("history", "")).split("\n")
            if line.startswith("User: ")
        ]
        return users[-1] if users else ""
    return str(ex.get("question") or "")


def response_sentences(ex: Dict[str, Any]) -> List[str]:
    """Return response sentences inspected by SummaC and Hybrid typed NLI."""
    sents = split_sents(ex["response"])
    if ex.get("task") == "qa" and len(sents) <= 1:
        return [whole_statement(ex)]
    return sents[:SUMMAC_MAX_RESP_SENTS]


def context_sentences(ex: Dict[str, Any], include_user_facts: bool = True) -> List[str]:
    """Return all sentences across reference passages."""
    out: List[str] = []
    for passage in ex.get("passages", []):
        if not include_user_facts and str(passage).startswith("User-stated facts:"):
            continue
        out.extend(split_sents(passage))
    return out


def pick_top_sentences(sentences: Sequence[str], response: str, k: int) -> List[str]:
    """Select the top-k context sentences by token overlap with the response, keeping original order."""
    if len(sentences) <= k:
        return list(sentences)
    resp_toks = content_tokens(response)
    scored = [(len(content_tokens(s) & resp_toks), -i) for i, s in enumerate(sentences)]
    keep = sorted(
        sorted(range(len(sentences)), key=lambda i: scored[i], reverse=True)[:k]
    )
    return [sentences[i] for i in keep]


def input_signals(ex: Dict[str, Any]) -> Dict[str, float]:
    """Compute the input-description feature (`has_history`)."""
    return {"has_history": float(bool(str(ex.get("history") or "").strip()))}


def infer_task(question: str, response: str, history: str) -> str:
    """Infer benchmark task type when caller passes task='auto'."""
    if history.strip():
        return "dialogue"
    if not question.strip():
        return "summary"
    if len(split_sents(response)) <= 1 and len(response.split()) <= 30:
        return "qa"
    return "open"


def claim_prompt(ex: Dict[str, Any], chunk: str, chunked: bool) -> str:
    """Construct the task-aware user prompt for atomic claim extraction."""
    if ex["task"] == "qa":
        return (
            f"Question: {ex['question']}\nAnswer: {ex['response']}\n\n"
            "Extract the atomic claims made by the answer. Write each claim as a complete "
            "sentence that also says what the question is about."
        )
    part = "Part of the " if chunked else ""
    if ex["task"] == "dialogue":
        return (
            f"Conversation so far:\n{str(ex['history'])[-1500:]}\n\n"
            f"{part}Assistant's reply: {chunk}\n\n"
            "Extract the atomic claims made by the assistant's reply. Write each claim as a "
            "complete sentence that can be understood without the conversation."
        )
    if ex["task"] == "summary":
        prefix = "Part of a" if chunked else "A"
        return (
            f"{prefix} summary of a source document: {chunk}\n\n"
            "Extract the atomic claims made by this text. Write each claim as a complete sentence."
        )
    label = "Part of the answer" if chunked else "Answer"
    return (
        f"Question: {str(ex['question'])[:600]}\n{label}: {chunk}\n\n"
        "Extract the atomic factual claims made by this text. Write each claim as a complete "
        "sentence that can be understood on its own."
    )


def make_example(
    response: str,
    reference: str | Sequence[str] | None = None,
    question: str = "",
    task: str = "auto",
    history: str = "",
) -> Dict[str, Any]:
    """Build the standardized input dictionary expected by all signal extractors."""
    resp = str(response or "").strip()
    q = str(question or "").strip()
    hist = str(history or "").strip()
    if not resp:
        raise ValueError("Response text cannot be empty.")

    refs = [reference] if isinstance(reference, str) else list(reference or [])
    passages = [clean_text(p) for p in refs if str(p or "").strip()]
    if not passages:
        raise ValueError(
            "Reference text is required: provide the policy schedule, exclusions, or adjuster notes."
        )

    resolved_task = infer_task(q, resp, hist) if task == "auto" else task
    if resolved_task not in TASKS:
        raise ValueError(f"task must be one of {TASKS} or 'auto', got {resolved_task!r}")

    user_facts = ""
    if resolved_task == "dialogue":
        users = [
            line.split(":", 1)[1].strip()
            for line in hist.split("\n")
            if line.lower().startswith(("user:", "human:", "claimant:"))
        ]
        lines = [
            (
                "User: "
                if line.lower().startswith(("user:", "human:", "claimant:"))
                else "Assistant: "
            )
            + line.split(":", 1)[1].strip()
            for line in hist.split("\n")
            if ":" in line and line.split(":", 1)[1].strip()
        ]
        hist = "\n".join(lines)
        user_facts = " ".join(users)[:600]
        q = hist
        if passages and user_facts:
            passages = passages + [f"User-stated facts: {user_facts}"]

    if resolved_task == "summary" and not q:
        q = "Verify whether this claim explanation is faithful to the policy reference."

    context = "\n".join(passages) if resolved_task == "dialogue" else "\n\n".join(passages)
    return {
        "task": resolved_task,
        "question": q,
        "history": hist,
        "user_facts": user_facts,
        "context": context,
        "passages": passages,
        "response": resp,
    }
