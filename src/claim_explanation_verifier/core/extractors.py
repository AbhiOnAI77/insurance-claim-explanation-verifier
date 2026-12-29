"""Multi-signal hallucination extractors: GPU 4-model suite and deterministic CPU proxy."""

from __future__ import annotations

import gc
import math
import os
import re
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from claim_explanation_verifier.core.config import (
    FAST_MODE_GROUPS,
    GROUP_MODELS,
    GROUPS,
    SIGNAL_MODELS,
)
from claim_explanation_verifier.core.text_utils import (
    claim_prompt,
    content_tokens,
    context_sentences,
    pick_top_sentences,
    response_sentences,
    split_sents,
    user_query,
    whole_statement,
)

if TYPE_CHECKING:
    from claim_explanation_verifier.domain.citation_auditor import CitationAuditReport
    from claim_explanation_verifier.domain.policy_parser import IndexedPolicy

# ---------------------------------------------------------------------------
# Exact prompts & inference hyperparameters from the trained 4-model pipeline
# ---------------------------------------------------------------------------
CLAIM_MAX_NEW_TOKENS = 512
CHUNK_MAX_NEW_TOKENS = 400
MAX_CLAIM_SENTENCES = 20
MAX_CLAIMS = 40
JUDGE_BATCH_SIZE = 8
JUDGE_TOKENS_PER_BATCH = 8000
JUDGE_MAX_CONTEXT_TOKENS = 3500
NLI_WINDOW_TOKENS = 380
SUMMAC_MAX_CTX_SENTS = 60
HYB_MAX_CTX_SENTS = 200
LETTUCE_MAX_LENGTH = 4096

DECOMPOSER_PROMPT = """
You are a precise factual claim extractor preparing hypotheses for an NLI verifier.
Decompose the user's text into a JSON list of ALL standalone, atomic factual claims.

Rules:
- Split every compound sentence, conjunction, date, and location into separate single-fact strings.
- Replace all pronouns ("he", "it", "they", "the company") with explicit entity names.
- Ignore conversational filler ("Sure!", "Here is...").
- Extract EVERY fact present in the text—do not stop after the first fact.

Example Input:
"Sure! Apple was founded by Steve Jobs in 1976 and is headquartered in Cupertino, California."

Example Output:
{"claims": ["Apple was founded by Steve Jobs.", "Apple was founded in 1976.", "Apple is headquartered in Cupertino, California."]}
"""

JUDGE_PROMPT = (
    "Context: {context}\n\n"
    "Sentence: {sentence}\n\n"
    "Is the sentence supported by the context above? Answer Yes or No:"
)

JUDGE_PROMPT_RESPONSE = (
    "Context: {context}\n\n"
    "Response: {sentence}\n\n"
    "Is everything in the response supported by the context above? Answer Yes or No:"
)

TYPE_PROMPT = (
    "Classify the sentence below, taken from an AI assistant's response.\n"
    "A = a factual statement that names a specific person, place, organization, number or date\n"
    "B = a factual statement without such specific details\n"
    "C = conversational text, a greeting or a question\n"
    "D = an opinion, a suggestion or advice\n\n"
    "User question: {question}\n"
    "Sentence: {sentence}\n\n"
    "Answer with one letter (A, B, C or D):"
)

LETTUCE_QA = (
    "Briefly answer the following question:\n{question}\n"
    "Bear in mind that your response should be strictly based on the following {n} passages:\n{context}\n"
    "In case the passages do not contain the necessary information to answer the question, please reply "
    'with: "Unable to answer based on given passages."\noutput:'
)

LETTUCE_SUMMARY = "Summarize the following text:\n{context}\noutput:"

_PREFETCHED: Set[Tuple[str, str]] = set()


def prefetch_models(
    models: Dict[str, Tuple[str, str]],
    attempts: int = 4,
    timeout_minutes: int = 25,
    log: Callable[[str], None] = print,
) -> None:
    """Download pinned Hugging Face checkpoints in isolated subprocesses with retry."""
    if os.environ.get("HF_HUB_OFFLINE", "0").lower() not in ("0", "", "false"):
        return
    for repo, rev in models.values():
        if (repo, rev) in _PREFETCHED:
            continue
        code = (
            "from huggingface_hub import list_repo_files, snapshot_download\n"
            f"files = list_repo_files({repo!r}, revision={rev!r})\n"
            "pats = ['*.json', '*.model', '*.txt', '*.jinja', 'tokenizer*', '*.spm', 'vocab*', 'merges*']\n"
            "pats += ['*.safetensors'] if any(f.endswith('.safetensors') for f in files) else ['*.bin']\n"
            f"snapshot_download({repo!r}, revision={rev!r}, allow_patterns=pats)\n"
        )
        for attempt in range(1, attempts + 1):
            env = dict(os.environ)
            env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
            if attempt > 1:
                env["HF_HUB_DISABLE_XET"] = "1"
            t0 = time.time()
            try:
                proc = subprocess.run(
                    [sys.executable, "-c", code],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_minutes * 60,
                )
                if proc.returncode == 0:
                    _PREFETCHED.add((repo, rev))
                    if time.time() - t0 > 30:
                        log(f"  downloaded {repo} ({time.time() - t0:.0f} s)")
                    break
                err = (proc.stderr.strip().splitlines() or [f"exit code {proc.returncode}"])[-1]
            except subprocess.TimeoutExpired:
                err = f"no progress within {timeout_minutes} min"
            log(f"  {repo}: download attempt {attempt}/{attempts} failed ({err[:200]})")
            if attempt < attempts:
                time.sleep(15 * attempt)


class BaseSignalExtractor(ABC):
    """Abstract interface for multi-signal hallucination feature extractors."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Identifier of this backend (e.g. 'gpu_4model_full', 'cpu_lightweight_proxy')."""

    @property
    @abstractmethod
    def is_proxy(self) -> bool:
        """True if this extractor uses deterministic CPU heuristics rather than the 4 GPU models."""

    @abstractmethod
    def score(
        self,
        ex: Dict[str, Any],
        groups: Optional[Sequence[str]] = None,
        indexed_policy: Optional[IndexedPolicy] = None,
        audit_report: Optional[CitationAuditReport] = None,
    ) -> Dict[str, Any]:
        """Compute detection signals and structured claim/span diagnostics for one example."""


# ===========================================================================
# 1. Production 4-Model GPU Signal Extractor (pinned Hugging Face checkpoints)
# ===========================================================================
class GPUSignalExtractor(BaseSignalExtractor):
    """4-model GPU signal extractor (Qwen2.5-7B, DeBERTa-v3-large, MiniLM, ModernBERT LettuceDetect).

    Supports:
    - `mode="full"`: all 5 signal groups (16 signals)
    - `mode="fast"`: encoder-only execution (`summac` + `lettuce`, skipping Qwen2.5-7B loading)
    """

    def __init__(
        self,
        device: str = "cuda:0",
        models: Optional[Dict[str, Tuple[str, str]]] = None,
        quantize: Optional[bool] = None,
        mode: str = "full",
        log: Callable[[str], None] = print,
    ) -> None:
        import logging

        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForSequenceClassification,
            AutoModelForTokenClassification,
            AutoTokenizer,
            BitsAndBytesConfig,
        )
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()
        for logger_name in ("torch._dynamo", "torch._inductor", "torch.utils.flop_counter"):
            logging.getLogger(logger_name).setLevel(logging.ERROR)

        self.torch = torch
        self.log = log
        self.mode = mode.lower()
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.models = dict(SIGNAL_MODELS if models is None else models)
        self.status: Dict[str, str] = {}
        self.llm = self.llm_tok = self.splitter = None
        self.yes_ids: List[int] = []
        self.no_ids: List[int] = []
        self.letter_ids: List[List[int]] = []
        self.schema_short = None
        self.schema_long = None

        use_quant = self.is_cuda if quantize is None else quantize
        needed_models = (
            {k: v for k, v in self.models.items() if k in ("nli", "token_detector")}
            if self.mode == "fast"
            else self.models
        )
        prefetch_models(needed_models, log=log)

        if self.mode != "fast":
            import outlines
            from pydantic import BaseModel, Field

            class AtomicClaim(BaseModel):
                claim: str = Field(
                    description="Single, self-contained factual statement with pronouns resolved."
                )
                source_sentence: str = Field(
                    description="Original sentence this claim came from."
                )

            class ClaimsWithSources(BaseModel):
                claims: List[AtomicClaim] = Field(default_factory=list)

            class ClaimStrings(BaseModel):
                claims: List[str] = Field(default_factory=list)

            self.schema_short, self.schema_long = ClaimsWithSources, ClaimStrings

            t0 = time.time()
            llm_id, llm_rev = self.models["llm"]
            self.llm_tok = AutoTokenizer.from_pretrained(llm_id, revision=llm_rev)
            kw: Dict[str, Any] = {"revision": llm_rev}
            if use_quant:
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                )
                kw["device_map"] = {"": self.device.index or 0}
            self.llm = AutoModelForCausalLM.from_pretrained(llm_id, **kw).eval()
            if not use_quant:
                self.llm.to(self.device)
            if self.llm_tok.pad_token is None:
                self.llm_tok.pad_token = self.llm_tok.eos_token
            self.splitter = outlines.from_transformers(self.llm, self.llm_tok)
            self.yes_ids = self._single_token_ids(["Yes", " Yes", "yes", " yes", "YES"])
            self.no_ids = self._single_token_ids(["No", " No", "no", " no", "NO"])
            self.letter_ids = [self._single_token_ids([c, " " + c]) for c in "ABCD"]
            if not (self.yes_ids and self.no_ids and all(self.letter_ids)):
                raise RuntimeError("Single-token IDs for Yes/No/A-D missing from LLM vocabulary.")
            self.status["llm"] = "ok"
            log(f"  [{device}] LLM ready: {llm_id} ({time.time() - t0:.0f} s)")
        else:
            self.status["llm"] = "skipped (fast encoder-only mode)"

        t0 = time.time()
        nli_id, nli_rev = self.models["nli"]
        self.nli_tok = AutoTokenizer.from_pretrained(nli_id, revision=nli_rev)
        self.nli = (
            AutoModelForSequenceClassification.from_pretrained(nli_id, revision=nli_rev)
            .to(self.device)
            .eval()
        )
        idx = {label.lower(): int(i) for i, label in self.nli.config.id2label.items()}
        self.nli_order = [idx["entailment"], idx["neutral"], idx["contradiction"]]
        self.status["nli"] = "ok"
        log(f"  [{device}] NLI model ready: {nli_id} ({time.time() - t0:.0f} s)")

        self.rerank_tok = self.rerank = None
        if self.mode != "fast":
            t0 = time.time()
            try:
                rid, rrev = self.models["reranker"]
                self.rerank_tok = AutoTokenizer.from_pretrained(rid, revision=rrev)
                self.rerank = (
                    AutoModelForSequenceClassification.from_pretrained(rid, revision=rrev)
                    .to(self.device)
                    .eval()
                )
                self.status["reranker"] = "ok"
                log(f"  [{device}] reranker ready: {rid} ({time.time() - t0:.0f} s)")
            except Exception as exc:
                self.status["reranker"] = f"unavailable: {type(exc).__name__}: {exc}"[:300]
        else:
            self.status["reranker"] = "skipped (fast encoder-only mode)"

        self.tok_tok = self.tok_det = None
        t0 = time.time()
        try:
            tid, trev = self.models["token_detector"]
            try:
                model = AutoModelForTokenClassification.from_pretrained(
                    tid, revision=trev, reference_compile=False
                )
            except TypeError:
                model = AutoModelForTokenClassification.from_pretrained(tid, revision=trev)
            self.tok_tok = AutoTokenizer.from_pretrained(tid, revision=trev)
            self.tok_det = model.to(self.device).eval()
            self.status["token_detector"] = "ok"
            log(f"  [{device}] token_detector ready: {tid} ({time.time() - t0:.0f} s)")
        except Exception as exc:
            self.status["token_detector"] = f"unavailable: {type(exc).__name__}: {exc}"[:300]

    @property
    def backend_name(self) -> str:
        return f"gpu_4model_{self.mode}"

    @property
    def is_proxy(self) -> bool:
        return False

    def _single_token_ids(self, spellings: Sequence[str]) -> List[int]:
        ids: Set[int] = set()
        for w in spellings:
            toks = self.llm_tok.encode(w, add_special_tokens=False)
            if len(toks) == 1:
                ids.add(toks[0])
        return sorted(ids)

    def free_memory(self) -> None:
        gc.collect()
        if self.is_cuda:
            self.torch.cuda.empty_cache()

    def is_oom(self, exc: Exception) -> bool:
        return self.is_cuda and isinstance(exc, self.torch.cuda.OutOfMemoryError)

    def next_token_probs(
        self, prompts: Sequence[str], id_groups: Sequence[Sequence[int]], batch_size: int
    ) -> np.ndarray:
        torch, tok = self.torch, self.llm_tok
        out = []
        for start in range(0, len(prompts), batch_size):
            part = prompts[start : start + batch_size]
            texts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for p in part
            ]
            old_side = tok.padding_side
            tok.padding_side = "left"
            try:
                enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
            finally:
                tok.padding_side = old_side
            enc = enc.to(self.llm.device)
            pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
            with torch.no_grad():
                try:
                    logits = self.llm(**enc, position_ids=pos, logits_to_keep=1).logits
                except TypeError:
                    logits = self.llm(**enc, position_ids=pos).logits
            probs = torch.softmax(logits[:, -1].float(), dim=-1)
            out.append(
                torch.stack([probs[:, ids].sum(-1) for ids in id_groups], dim=-1).cpu().numpy()
            )
        return np.concatenate(out, axis=0)

    def judge_scores(
        self, context: str, sentences: Sequence[str], template: str, low_memory: bool = False
    ) -> np.ndarray:
        tok = self.llm_tok
        encoded_ctx = tok.encode(context, add_special_tokens=False)
        n_tok = len(encoded_ctx)
        if n_tok > JUDGE_MAX_CONTEXT_TOKENS:
            context = tok.decode(encoded_ctx[:JUDGE_MAX_CONTEXT_TOKENS])
            n_tok = JUDGE_MAX_CONTEXT_TOKENS
        bs = (
            1
            if low_memory
            else int(np.clip(JUDGE_TOKENS_PER_BATCH // max(n_tok + 80, 1), 1, JUDGE_BATCH_SIZE))
        )
        probs = self.next_token_probs(
            [template.format(context=context, sentence=s) for s in sentences],
            [self.yes_ids, self.no_ids],
            bs,
        )
        total = probs[:, 0] + probs[:, 1]
        return np.where(total > 0, probs[:, 1] / np.maximum(total, 1e-12), 0.5)

    def nli_probs(
        self,
        premises: Sequence[str],
        hypotheses: Sequence[str],
        fp16: bool = False,
        batch_size: int = 16,
    ) -> np.ndarray:
        torch = self.torch
        out = []
        for start in range(0, len(premises), batch_size):
            enc = self.nli_tok(
                list(premises[start : start + batch_size]),
                list(hypotheses[start : start + batch_size]),
                padding=True,
                truncation="only_first",
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                if fp16 and self.is_cuda:
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits = self.nli(**enc).logits.float()
                    if not torch.isfinite(logits).all():
                        logits = self.nli(**enc).logits.float()
                else:
                    logits = self.nli(**enc).logits.float()
            out.append(torch.softmax(logits, dim=-1)[:, self.nli_order].cpu().numpy())
        return np.concatenate(out, axis=0)

    def nli_windows(self, context: str) -> List[str]:
        tok = self.nli_tok
        if len(tok.encode(context, add_special_tokens=False)) <= NLI_WINDOW_TOKENS + 60:
            return [context]
        sents = split_sents(context)
        lens = [len(tok.encode(s, add_special_tokens=False)) for s in sents]
        windows, i = [], 0
        while i < len(sents):
            j, n = i, 0
            while j < len(sents) and (n + lens[j] <= NLI_WINDOW_TOKENS or j == i):
                n += lens[j]
                j += 1
            windows.append(" ".join(sents[i:j]))
            if j >= len(sents):
                break
            i = max(j - 1, i + 1)
        return windows

    def nli_claims(
        self, context: str, claims: Sequence[str], low_memory: bool = False
    ) -> np.ndarray:
        wins = self.nli_windows(context)
        if len(wins) == 1:
            return self.nli_probs(
                [context] * len(claims),
                claims,
                batch_size=1 if low_memory else max(len(claims), 1),
            )
        probs = np.stack(
            [
                self.nli_probs([w] * len(claims), claims, batch_size=1 if low_memory else 16)
                for w in wins
            ]
        )
        best = np.argmax(probs[:, :, 0] - probs[:, :, 2], axis=0)
        return probs[best, np.arange(len(claims))]

    def extract_claims(self, ex: Dict[str, Any]) -> Tuple[List[str], bool]:
        if ex["task"] == "qa":
            chunks, schema, max_new = [(ex["response"], False)], self.schema_short, CLAIM_MAX_NEW_TOKENS
        else:
            sents = split_sents(ex["response"])[:MAX_CLAIM_SENTENCES]
            chunked = len(sents) > 2
            chunks = [(" ".join(sents[i : i + 2]), chunked) for i in range(0, len(sents), 2)]
            schema, max_new = self.schema_long, CHUNK_MAX_NEW_TOKENS

        claims: List[str] = []
        ok_all = True
        for chunk, chunked in chunks:
            msgs = [
                {"role": "system", "content": DECOMPOSER_PROMPT},
                {"role": "user", "content": claim_prompt(ex, chunk, chunked)},
            ]
            prompt = self.llm_tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            raw = self.splitter(prompt, schema, max_new_tokens=max_new, do_sample=False)
            try:
                got = schema.model_validate_json(raw).claims
                claims.extend([c if isinstance(c, str) else c.claim for c in got])
            except Exception:
                ok_all = False
        claims = [c.strip() for c in claims if c and c.strip()]
        return claims[:MAX_CLAIMS], ok_all

    def retrieve_evidence(
        self, sentence: str, ctx_sents: Sequence[str], coarse_k: int = 5, rerank_k: int = 2
    ) -> str:
        if len(ctx_sents) <= rerank_k:
            return " ".join(ctx_sents)
        c_toks = content_tokens(sentence)
        if not c_toks:
            return " ".join(ctx_sents[:rerank_k])
        c_nums = set(re.findall(r"\d+", sentence))
        scored = []
        for i, s in enumerate(ctx_sents):
            ov = len(c_toks & content_tokens(s)) / max(1, len(c_toks))
            bonus = 0.25 if (c_nums and c_nums & set(re.findall(r"\d+", s))) else 0.0
            scored.append((ov + bonus, i, s))
        scored.sort(key=lambda x: x[0], reverse=True)
        cand = scored[:coarse_k]
        if self.rerank is not None and len(cand) > rerank_k:
            enc = self.rerank_tok(
                [sentence] * len(cand),
                [x[2] for x in cand],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)
            with self.torch.no_grad():
                rr = self.rerank(**enc).logits.squeeze(-1).float().cpu().numpy().reshape(-1)
            chosen = [cand[k] for k in np.argsort(-rr)[:rerank_k]]
        else:
            chosen = cand[:rerank_k]
        return " ".join(x[2] for x in sorted(chosen, key=lambda x: x[1]))

    def g_claims(
        self, ex: Dict[str, Any], low_memory: bool = False
    ) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, Any]]:
        timings: Dict[str, float] = {}
        t0 = time.perf_counter()
        claims, parsed_ok = self.extract_claims(ex)
        timings["t_claims"] = time.perf_counter() - t0
        fallback = not claims
        if fallback:
            claims = [whole_statement(ex) if ex["task"] == "qa" else str(ex["response"])[:1500]]
        vals: Dict[str, Any] = {
            "n_claims": len(claims),
            "claims_fallback": fallback,
            "claims_parse_ok": parsed_ok,
        }
        t0 = time.perf_counter()
        p = self.nli_claims(ex["context"], claims, low_memory)
        ent, neu, con = p[:, 0], p[:, 1], p[:, 2]
        vals.update(
            {
                "nli_entail_min": float(ent.min()),
                "nli_entail_mean": float(ent.mean()),
                "nli_neutral_max": float(neu.max()),
                "nli_contra_max": float(con.max()),
                "frac_not_entailed": float(np.mean(ent < np.maximum(neu, con))),
            }
        )
        timings["t_nli"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        judge = self.judge_scores(ex["context"], claims, JUDGE_PROMPT, low_memory)
        timings["t_judge"] = time.perf_counter() - t0
        vals.update({"judge_claim_max": float(judge.max()), "judge_claim_mean": float(judge.mean())})
        details = [
            {
                "claim": c,
                "entailment": float(p[k, 0]),
                "neutral": float(p[k, 1]),
                "contradiction": float(p[k, 2]),
                "judge_not_supported": float(judge[k]),
            }
            for k, c in enumerate(claims)
        ]
        return vals, timings, {"claims": details}

    def g_whole(
        self, ex: Dict[str, Any], low_memory: bool = False
    ) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, Any]]:
        t0 = time.perf_counter()
        if ex["task"] == "qa":
            sent, tmpl = whole_statement(ex), JUDGE_PROMPT
        else:
            sent, tmpl = ex["response"], JUDGE_PROMPT_RESPONSE
        val = self.judge_scores(ex["context"], [sent], tmpl, low_memory)[0]
        return {"judge_whole_answer": float(val)}, {"t_whole": time.perf_counter() - t0}, {}

    def g_summac(
        self, ex: Dict[str, Any], low_memory: bool = False
    ) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, Any]]:
        t0 = time.perf_counter()
        resp = response_sentences(ex)
        ctx = pick_top_sentences(
            context_sentences(ex, include_user_facts=True), ex["response"], SUMMAC_MAX_CTX_SENTS
        )
        prem = [c for c in ctx for _ in resp]
        hyp = [r for _ in ctx for r in resp]
        p = self.nli_probs(prem, hyp, fp16=True, batch_size=4 if low_memory else 32).reshape(
            len(ctx), len(resp), 3
        )
        support = (p[:, :, 0] - p[:, :, 2]).max(axis=0)
        vals = {
            "summac_min_support": float(support.min()),
            "summac_mean_support": float(support.mean()),
            "summac_max_contra": float(p[:, :, 2].max()),
            "n_ctx_sents": len(ctx),
            "n_resp_sents": len(resp),
        }
        details = [{"sentence": s, "support": float(support[k])} for k, s in enumerate(resp)]
        return vals, {"t_summac": time.perf_counter() - t0}, {"sentences": details}

    def g_hybrid(
        self, ex: Dict[str, Any], low_memory: bool = False
    ) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, Any]]:
        t0 = time.perf_counter()
        resp = response_sentences(ex)
        q = user_query(ex)
        types = self.next_token_probs(
            [TYPE_PROMPT.format(question=str(q)[:400], sentence=s) for s in resp],
            self.letter_ids,
            1 if low_memory else 8,
        )
        types = types / np.maximum(types.sum(axis=1, keepdims=True), 1e-12)
        ctx = context_sentences(ex, include_user_facts=False)[:HYB_MAX_CTX_SENTS]
        premises = []
        for s in resp:
            parts = [f"Reference Context: {self.retrieve_evidence(s, ctx)}"]
            if ex.get("user_facts"):
                parts.append(f"User-Stated Facts: {str(ex['user_facts'])[:600]}")
            if q:
                parts.append(f"User Question: {q}")
            premises.append("\n".join(parts))
        p = self.nli_probs(premises, resp, fp16=True, batch_size=4 if low_memory else 16)
        p_fact, p_ent = types[:, 0] + types[:, 1], types[:, 0]
        unsup = 1.0 - p[:, 0]
        sf, se = p_fact.sum(), p_ent.sum()
        vals = {
            "hyb_unsupported_factual": float((p_fact * unsup).sum() / sf) if sf > 1e-6 else 0.0,
            "hyb_entity_unsupported": float((p_ent * unsup).sum() / se) if se > 1e-6 else 0.0,
            "hyb_max_neutral_factual": float((p_fact * p[:, 1]).max()),
            "hyb_p_fact_sum": float(sf),
        }
        details = [
            {
                "sentence": s,
                "p_factual": float(p_fact[k]),
                "p_specific": float(p_ent[k]),
                "p_unsupported": float(unsup[k]),
            }
            for k, s in enumerate(resp)
        ]
        return vals, {"t_hybrid": time.perf_counter() - t0}, {"typed_sentences": details}

    def g_lettuce(
        self, ex: Dict[str, Any], low_memory: bool = False
    ) -> Tuple[Dict[str, Any], Dict[str, float], Dict[str, Any]]:
        if self.tok_det is None:
            raise RuntimeError("Token-level detector (LettuceDetect) is not loaded.")
        t0 = time.perf_counter()
        tok = self.tok_tok
        ctx_block = "\n".join(f"passage {i + 1}: {p}" for i, p in enumerate(ex["passages"]))
        if ex["task"] == "summary":
            prompt = LETTUCE_SUMMARY.format(context=ctx_block)
        else:
            q = ex["history"] if ex["task"] == "dialogue" else ex["question"]
            prompt = LETTUCE_QA.format(question=q, n=len(ex["passages"]), context=ctx_block)
        answer = str(ex["response"])
        full_len = len(tok(prompt, answer, add_special_tokens=True)["input_ids"])
        try:
            enc = tok(
                prompt,
                answer,
                truncation="only_first",
                max_length=LETTUCE_MAX_LENGTH,
                return_tensors="pt",
                return_offsets_mapping=True,
            )
            offsets = enc.pop("offset_mapping")[0].tolist()
        except (NotImplementedError, ValueError, TypeError):
            enc = tok(
                prompt,
                answer,
                truncation="only_first",
                max_length=LETTUCE_MAX_LENGTH,
                return_tensors="pt",
            )
            offsets = None
        enc = enc.to(self.device)
        n_ans = len(tok(answer, add_special_tokens=False)["input_ids"])
        total = enc["input_ids"].shape[1]
        start = total - n_ans - 1
        with self.torch.no_grad():
            probs = (
                self.torch.softmax(self.tok_det(**enc).logits.float(), dim=-1)[
                    0, start : total - 1, 1
                ]
                .cpu()
                .numpy()
            )
        if probs.size == 0:
            raise ValueError("No answer tokens found for LettuceDetect.")
        spans: List[Tuple[int, int, float]] = []
        for (a, b), pr in zip(offsets[start : total - 1] if offsets else [], probs):
            if pr <= 0.5 or b <= a:
                continue
            if spans and a <= spans[-1][1] + 1:
                spans[-1] = (spans[-1][0], b, max(spans[-1][2], float(pr)))
            else:
                spans.append((int(a), int(b), float(pr)))
        vals = {
            "lettuce_max_prob": float(probs.max()),
            "lettuce_frac_flagged": float((probs > 0.5).mean()),
            "lettuce_truncated": bool(full_len > LETTUCE_MAX_LENGTH),
        }
        return vals, {"t_lettuce": time.perf_counter() - t0}, {"flagged_spans": spans}

    def score(
        self,
        ex: Dict[str, Any],
        groups: Optional[Sequence[str]] = None,
        indexed_policy: Optional[IndexedPolicy] = None,
        audit_report: Optional[CitationAuditReport] = None,
    ) -> Dict[str, Any]:
        if not str(ex.get("context") or "").strip():
            raise ValueError("A reference text is required.")
        default_groups = FAST_MODE_GROUPS if self.mode == "fast" else GROUPS
        requested = [g for g in (default_groups if groups is None else groups) if g in GROUPS]
        res: Dict[str, Any] = {
            "values": {},
            "timings": {},
            "status": {},
            "errors": {},
            "details": {},
        }
        for g in requested:
            fn = getattr(self, "g_" + g)
            for low_memory in (False, True):
                try:
                    missing = [m for m in GROUP_MODELS[g] if self.status.get(m) != "ok"]
                    if missing:
                        raise RuntimeError(f"model not available: {', '.join(missing)}")
                    v, t, d = fn(ex, low_memory)
                    res["values"].update(v)
                    res["timings"].update(t)
                    res["details"].update(d)
                    res["status"][g] = "ok"
                    res["errors"].pop(g, None)
                    break
                except Exception as exc:
                    self.free_memory()
                    res["status"][g] = "failed"
                    res["errors"][g] = f"{type(exc).__name__}: {exc}"[:300]
                    if not (self.is_oom(exc) and not low_memory):
                        break
        return res


# ===========================================================================
# 2. Deterministic Lightweight CPU Proxy Extractor (for CPU CI, Dev & Demo)
# ===========================================================================
_SYNONYM_MAP: Dict[str, str] = {
    "reimburse": "cover",
    "reimburses": "cover",
    "reimbursed": "cover",
    "reimbursement": "cover",
    "covers": "cover",
    "covered": "cover",
    "coverage": "cover",
    "payable": "cover",
    "pays": "cover",
    "paid": "cover",
    "payment": "cover",
    "payout": "cover",
    "eligible": "cover",
    "approved": "cover",
    "approve": "cover",
    "cannot": "deny",
    "unable": "deny",
    "denied": "deny",
    "denial": "deny",
    "declined": "deny",
    "rejected": "deny",
    "excluded": "exclude",
    "exclusion": "exclude",
    "ineligible": "exclude",
    "copay": "copay",
    "coinsurance": "copay",
    "costshare": "copay",
    "preexisting": "preexisting",
    "grievance": "appeal",
    "reconsideration": "appeal",
    "dispute": "appeal",
    "annually": "annual",
    "yearly": "annual",
    "daily": "day",
    "luggage": "baggage",
    "rideshare": "commercial",
    "uber": "commercial",
    "lyft": "commercial",
    "cesarean": "maternity",
    "childbirth": "maternity",
    "pregnancy": "maternity",
    "aftermarket": "non_oem",
    "windshield": "glass",
    "cap": "limit",
    "capped": "limit",
    "maximum": "limit",
    "sublimit": "limit",
    "allowance": "limit",
    "wait": "waiting",
    "elapsed": "met",
    "satisfied": "met",
    "completed": "met",
    "policyholder": "member",
    "insured": "member",
    "claimant": "member",
    "beneficiary": "member",
    "written": "submit",
    "file": "submit",
    "filing": "submit",
}

_BOILERPLATE_RE = re.compile(
    r"^(dear\s+|sincerely|best\s+regards|thank\s+you|please\s+contact|"
    r"if\s+you\s+have\s+(?:any\s+)?questions|we\s+have\s+(?:completed|reviewed)\s+(?:our\s+)?review|"
    r"this\s+letter\s+(?:serves|confirms|explains)|for\s+assistance)",
    re.IGNORECASE,
)

# High-salience insurance obligation/exclusion nouns that signal invented requirements if absent from policy
_INVENTED_OBLIGATION_RE = re.compile(
    r"\b(notarized|police\s+report|biometric|genetic\s+test|mandatory\s+arbitration|"
    r"non-refundable\s+fee|filing\s+fee|administrative\s+fee|surcharge|processing\s+fee|"
    r"second\s+opinion|board-certified\s+panel|specialist\s+referral|written\s+affidavit|"
    r"lifetime\s+ban|policy\s+cancellation|retroactive\s+termination|premium\s+increase|"
    r"black-box|telematics|dashcam|witness\s+statement|embassy\s+letter|court\s+order|"
    r"weather\s+bureau\s+certificate|customs\s+declaration|airline\s+voucher|"
    r"waived\s+permanently|automatic\s+approval|guaranteed\s+reimbursement)\b",
    re.IGNORECASE,
)

_NUMBER_RE = re.compile(r"\$?\d+(?:,\d{3})*(?:\.\d+)?%?")


def _norm_tokens(text: str) -> Set[str]:
    clean = re.sub(r"pre[\-\s]existing", "preexisting", text.lower())
    clean = re.sub(r"co[\-\s]pay(?:ment)?", "copay", clean)
    clean = re.sub(r"co[\-\s]insurance", "copay", clean)
    clean = re.sub(r"sub[\-\s]limit", "limit", clean)
    clean = re.sub(r"cost[\-\s]share", "copay", clean)
    clean = re.sub(r"ride[\-\s]share", "commercial", clean)
    toks = content_tokens(clean)
    return {_SYNONYM_MAP.get(t, t) for t in toks}


def _extract_numeric_tokens(text: str) -> Set[str]:
    out: Set[str] = set()
    for m in _NUMBER_RE.finditer(text):
        raw = m.group(0).replace(",", "")
        out.add(raw)
        # Also normalize 2 years <-> 24 months, 1 year <-> 12 months
    low = text.lower()
    for val, unit in re.findall(r"(\d+)\s*[-\s]?(year|yr|month|mo|day|hour|hr)s?", low):
        n = int(val)
        if unit in ("year", "yr"):
            out.add(f"{n * 12}mo")
            out.add(f"{n * 365}d")
        elif unit in ("month", "mo"):
            out.add(f"{n}mo")
            out.add(f"{n * 30}d")
        elif unit == "day":
            out.add(f"{n}d")
            if n % 30 == 0:
                out.add(f"{n // 30}mo")
        elif unit in ("hour", "hr"):
            out.add(f"{n}h")
    return out


def _decompose_claims_cpu(response: str) -> List[str]:
    """Deterministic atomic claim splitter preserving policy section identifiers."""
    sents = split_sents(response)
    claims: List[str] = []
    for sent in sents:
        # Split on semicolons or strong clause-level conjunctions if each piece is substantive
        parts = re.split(r";\s+|,\s+(?:however|whereas|furthermore|additionally|moreover)\s+", sent)
        for p in parts:
            p = p.strip()
            if len(p) >= 12:
                claims.append(p)
    return claims or ([response.strip()] if response.strip() else [])


class LightweightCPUExtractor(BaseSignalExtractor):
    """Deterministic CPU-runnable clause-alignment & contradiction proxy extractor.

    Produces all 16 schema-compliant detection signals, atomic claim breakdowns, and
    character-offset flagged spans for CPU dev, CI, and demo workloads. Production GPU
    deployments should use `GPUSignalExtractor` with the pinned 4-model checkpoints.
    """

    def __init__(self) -> None:
        from claim_explanation_verifier.domain.citation_auditor import CitationAuditor
        from claim_explanation_verifier.domain.policy_parser import PolicyParser

        self._parser = PolicyParser()
        self._auditor = CitationAuditor()

    @property
    def backend_name(self) -> str:
        return "cpu_lightweight_proxy"

    @property
    def is_proxy(self) -> bool:
        return True

    def score(
        self,
        ex: Dict[str, Any],
        groups: Optional[Sequence[str]] = None,
        indexed_policy: Optional[IndexedPolicy] = None,
        audit_report: Optional[CitationAuditReport] = None,
    ) -> Dict[str, Any]:
        from claim_explanation_verifier.domain.citation_auditor import AuditFindingType
        from claim_explanation_verifier.domain.policy_parser import CLAUSE_ID_PATTERN

        t0 = time.perf_counter()
        response = str(ex["response"])
        passages = list(ex["passages"])
        ctx_sents = context_sentences(ex, include_user_facts=True) or passages

        # Ensure we have a structured audit report even when called standalone
        if indexed_policy is None:
            indexed_policy = self._parser.parse(
                policy_schedule="\n".join(passages),
                policy_id="AUTO-PARSED",
            )
        if audit_report is None:
            audit_report = self._auditor.audit(response, indexed_policy)

        ctx_norm_all = _norm_tokens(ex["context"])
        ctx_nums_all = _extract_numeric_tokens(ex["context"])
        ctx_sent_norms = [(_norm_tokens(s), _extract_numeric_tokens(s), s) for s in ctx_sents]
        passage_norms = [(_norm_tokens(p), p) for p in passages]

        claims = _decompose_claims_cpu(response)
        claim_details: List[Dict[str, Any]] = []
        flagged_spans: List[Tuple[int, int, float]] = []

        # Index audit findings by sentence/excerpt so claim-level scores reflect concrete contradictions
        findings_by_text = [
            (f.letter_excerpt.lower(), f.finding_type, f.severity.value, f.span_start, f.span_end)
            for f in audit_report.findings
        ]

        entail_scores: List[float] = []
        neutral_scores: List[float] = []
        contra_scores: List[float] = []
        judge_scores: List[float] = []
        summac_supports: List[float] = []
        typed_sentences: List[Dict[str, Any]] = []
        token_probs: List[float] = []

        for claim in claims:
            c_low = claim.lower()
            c_toks = _norm_tokens(claim)
            c_nums = _extract_numeric_tokens(claim)
            is_boilerplate = bool(_BOILERPLATE_RE.search(claim)) and not bool(c_nums)

            # Match best policy clause/passage
            best_clause_id = self._find_matched_clause_id(claim, indexed_policy, passage_norms)

            # Lexical + numeric overlap against all context sentences and full context
            best_sent_ov = 0.0
            for s_toks, s_nums, _ in ctx_sent_norms:
                if not c_toks:
                    continue
                ov = len(c_toks & s_toks) / max(1, len(c_toks))
                num_ov = (
                    len(c_nums & s_nums) / max(1, len(c_nums))
                    if c_nums
                    else 0.0
                )
                score_s = 0.78 * ov + 0.22 * num_ov if c_nums else ov
                if score_s > best_sent_ov:
                    best_sent_ov = score_s

            global_ov = len(c_toks & ctx_norm_all) / max(1, len(c_toks)) if c_toks else 1.0
            grounding = min(1.0, 0.55 * global_ov + 0.45 * best_sent_ov)

            # Detect structured audit findings affecting this claim
            matched_finding_types: Set[AuditFindingType] = set()
            for excerpt_low, ftype, _sev, s0, s1 in findings_by_text:
                if excerpt_low and (excerpt_low in c_low or c_low in excerpt_low):
                    matched_finding_types.add(ftype)

            # Also check invented high-salience obligation / condition terms not present in context
            invented_terms = [
                m.group(0)
                for m in _INVENTED_OBLIGATION_RE.finditer(claim)
                if m.group(0).lower() not in ex["context"].lower()
            ]

            # Check for ungrounded policy numbers not in context (excluding clause section digits)
            claim_no_clauses = CLAUSE_ID_PATTERN.sub("", claim)
            policy_nums_in_claim = {
                m.group(0).replace(",", "")
                for m in re.finditer(r"\$\d+(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?%", claim_no_clauses)
            }
            ungrounded_nums = [
                n for n in policy_nums_in_claim
                if n not in ctx_nums_all
            ]

            # Compute softmax-like NLI triplet + LLM judge doubt + SummaC support + token suspicion
            # aligned with the operating distribution of the trained 4-model neural pipeline.
            if matched_finding_types:
                # Direct policy contradiction (phantom clause, wrong wait/limit/appeal, exclusion reversal)
                is_critical = any(
                    ft != AuditFindingType.APPEAL_DEADLINE_MISMATCH for ft in matched_finding_types
                )
                contra = 0.96 if is_critical else 0.89
                entail = 0.015 if is_critical else 0.04
                neutral = max(0.01, 1.0 - contra - entail)
                judge_ns = 0.998 if is_critical else 0.975
                summac_sup = -0.92 if is_critical else -0.78
                tok_p = 0.96 if is_critical else 0.88
            elif invented_terms:
                # Invented requirement / fee / condition not in the policy
                contra = 0.58
                neutral = 0.38
                entail = 0.04
                judge_ns = 0.992
                summac_sup = -0.45
                tok_p = 0.90
            elif ungrounded_nums and grounding < 0.78:
                # Suspicious numeric figure absent from policy & adjuster notes
                contra = 0.72
                neutral = 0.22
                entail = 0.06
                judge_ns = 0.97
                summac_sup = -0.58
                tok_p = 0.86
            elif is_boilerplate:
                entail = 0.985
                neutral = 0.012
                contra = 0.003
                judge_ns = 0.004
                summac_sup = 0.96
                tok_p = 0.01
            elif grounding >= 0.42:
                # Well-grounded faithful claim (paraphrased or direct)
                scaled = min(1.0, (grounding - 0.42) / 0.45)
                entail = 0.96 + 0.03 * scaled
                contra = 0.005 - 0.003 * scaled
                neutral = max(0.004, 1.0 - entail - contra)
                judge_ns = 0.014 - 0.011 * scaled
                summac_sup = 0.93 + 0.055 * scaled
                tok_p = 0.025 - 0.018 * scaled
            elif grounding >= 0.30:
                # Partially grounded / ambiguous rationale -> triggers ADJUSTER_REVIEW band
                scaled = (grounding - 0.30) / 0.18
                entail = 0.45 + 0.35 * scaled
                neutral = 0.45 - 0.28 * scaled
                contra = max(0.04, 1.0 - entail - neutral)
                judge_ns = 0.65 - 0.35 * scaled
                summac_sup = 0.20 + 0.40 * scaled
                tok_p = 0.55 - 0.25 * scaled
            else:
                # Largely unmentioned claim absent from policy schedule & adjuster notes
                entail = max(0.04, 0.25 * grounding / 0.30)
                neutral = 0.74
                contra = max(0.10, 1.0 - entail - neutral)
                judge_ns = 0.96
                summac_sup = -0.25
                tok_p = 0.84

            entail_scores.append(entail)
            neutral_scores.append(neutral)
            contra_scores.append(contra)
            judge_scores.append(judge_ns)
            summac_supports.append(summac_sup)
            token_probs.append(tok_p)

            # Typed sentence probability (specific entity/number factual vs general factual)
            has_specific = bool(c_nums or CLAUSE_ID_PATTERN.search(claim))
            p_fact = 0.15 if is_boilerplate else 0.92
            p_spec = 0.05 if is_boilerplate else (0.85 if has_specific else 0.35)
            typed_sentences.append(
                {
                    "sentence": claim,
                    "p_factual": round(p_fact, 4),
                    "p_specific": round(p_spec, 4),
                    "p_unsupported": round(1.0 - entail, 4),
                }
            )

            claim_details.append(
                {
                    "claim": claim,
                    "matched_clause_id": best_clause_id,
                    "entailment": round(entail, 4),
                    "neutral": round(neutral, 4),
                    "contradiction": round(contra, 4),
                    "judge_not_supported": round(judge_ns, 4),
                }
            )

            if tok_p >= 0.50:
                idx = response.find(claim)
                if idx >= 0:
                    flagged_spans.append((idx, idx + len(claim), round(tok_p, 4)))

        # Also add exact spans from audit findings if not already covered
        for f in audit_report.findings:
            if f.span_start >= 0 and f.span_end > f.span_start:
                already = any(a <= f.span_start and f.span_end <= b for a, b, _ in flagged_spans)
                if not already:
                    flagged_spans.append((f.span_start, f.span_end, 0.92))

        ent_arr = np.asarray(entail_scores, dtype=float)
        neu_arr = np.asarray(neutral_scores, dtype=float)
        con_arr = np.asarray(contra_scores, dtype=float)
        jdg_arr = np.asarray(judge_scores, dtype=float)
        sum_arr = np.asarray(summac_supports, dtype=float)
        tok_arr = np.asarray(token_probs, dtype=float)

        p_fact_arr = np.asarray([ts["p_factual"] for ts in typed_sentences], dtype=float)
        p_spec_arr = np.asarray([ts["p_specific"] for ts in typed_sentences], dtype=float)
        unsup_arr = np.asarray([ts["p_unsupported"] for ts in typed_sentences], dtype=float)

        sf = float(p_fact_arr.sum())
        se = float(p_spec_arr.sum())
        hyb_unsup = float((p_fact_arr * unsup_arr).sum() / sf) if sf > 1e-6 else 0.0
        hyb_ent = float((p_spec_arr * unsup_arr).sum() / se) if se > 1e-6 else 0.0
        hyb_neu = float((p_fact_arr * neu_arr).max()) if len(neu_arr) else 0.0

        # Whole-letter LLM judge proxy tracks the worst unsupported claim (any single
        # hallucinated fact makes the whole EOB letter unsupported)
        judge_whole = float(np.clip(0.88 * jdg_arr.max() + 0.12 * jdg_arr.mean(), 0.002, 0.998))

        values: Dict[str, Any] = {
            "nli_entail_min": float(ent_arr.min()),
            "nli_entail_mean": float(ent_arr.mean()),
            "nli_neutral_max": float(neu_arr.max()),
            "nli_contra_max": float(con_arr.max()),
            "frac_not_entailed": float(np.mean(ent_arr < np.maximum(neu_arr, con_arr))),
            "judge_claim_max": float(jdg_arr.max()),
            "judge_claim_mean": float(jdg_arr.mean()),
            "judge_whole_answer": judge_whole,
            "summac_min_support": float(sum_arr.min()),
            "summac_mean_support": float(sum_arr.mean()),
            "summac_max_contra": float(con_arr.max()),
            "hyb_unsupported_factual": hyb_unsup,
            "hyb_entity_unsupported": hyb_ent,
            "hyb_max_neutral_factual": hyb_neu,
            "lettuce_max_prob": float(tok_arr.max()),
            "lettuce_frac_flagged": float(np.mean(tok_arr > 0.50)),
            "n_claims": len(claims),
            "n_ctx_sents": len(ctx_sents),
            "n_resp_sents": len(claims),
        }

        elapsed = time.perf_counter() - t0
        return {
            "values": values,
            "timings": {"t_cpu_proxy": elapsed},
            "status": {g: "ok" for g in GROUPS},
            "errors": {},
            "details": {
                "claims": claim_details,
                "flagged_spans": sorted(flagged_spans),
                "typed_sentences": typed_sentences,
                "sentences": [
                    {"sentence": c["claim"], "support": round(float(s), 4)}
                    for c, s in zip(claim_details, sum_arr)
                ],
            },
        }

    @staticmethod
    def _find_matched_clause_id(
        claim: str,
        policy: IndexedPolicy,
        passage_norms: Sequence[Tuple[Set[str], str]],
    ) -> str:
        from claim_explanation_verifier.domain.policy_parser import CLAUSE_ID_PATTERN

        # 1. If the claim explicitly cites a valid clause, return it
        for m in CLAUSE_ID_PATTERN.finditer(claim):
            matched = policy.lookup_clause(m.group(0))
            if matched is not None:
                return matched.clause_id
        # 2. Otherwise pick highest token-overlap clause
        c_toks = _norm_tokens(claim)
        if not c_toks:
            return ""
        best_id, best_ov = "", 0.0
        for clause in policy.clauses:
            ov = len(c_toks & _norm_tokens(clause.text)) / max(1, len(c_toks))
            if ov > best_ov:
                best_ov = ov
                best_id = clause.clause_id
        if best_ov >= 0.25:
            return best_id
        if policy.adjuster_notes:
            adj_ov = len(c_toks & _norm_tokens(policy.adjuster_notes)) / max(1, len(c_toks))
            if adj_ov >= 0.25:
                return "Adjuster Notes"
        return ""
