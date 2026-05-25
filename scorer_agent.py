import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from dotenv import load_dotenv
from google import genai
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError, model_validator

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)


# SCHEMA

class EvidenceReference(BaseModel):
    evidence_id: str = Field(description="Exact evidence ID from the compiled evidence, e.g. E001.")
    source_url: str = Field(description="Exact source URL associated with the evidence ID.")
    quote: str = Field(
        description="A short verbatim or near-verbatim quote from the provided evidence supporting the score."
    )


class CategoryAssessment(BaseModel):
    score: int = Field(description="Integer score from 0 to 3.")
    rationale: str = Field(
        description="2-4 sentence justification grounded only in the supplied evidence. Must mention both what exists and what is missing."
    )
    evidence: List[EvidenceReference] = Field(
        description="Supporting evidence references. Must be empty if score is 0."
    )
    strengths: List[str] = Field(
        description="Short phrases describing positive evidence found. Empty if score is 0."
    )
    gaps: List[str] = Field(
        description="Short phrases describing missing elements, weak disclosures, or limitations in evidence."
    )
    contradictions_or_concerns: List[str] = Field(
        description="Any contradictions, ambiguity, boilerplate language, or possible overclaiming seen in the evidence. Can be empty."
    )
    confidence: str = Field(
        description="One of: low, medium, high. High only when evidence is specific, multi-source, and directly relevant."
    )

    @model_validator(mode="after")
    def validate_score_consistency(self):
        if not 0 <= self.score <= 3:
            raise ValueError("score must be between 0 and 3")
        if self.score == 0 and self.evidence:
            raise ValueError("score 0 must not contain evidence")
        if self.score > 0 and not self.evidence:
            raise ValueError("score > 0 must include evidence")
        if self.confidence not in {"low", "medium", "high"}:
            raise ValueError("confidence must be one of: low, medium, high")
        return self


class DisclosureScorecard(BaseModel):
    supplier_name: str

    human_rights: CategoryAssessment = Field(
        description="Category 1: Human rights policies, commitments, and due diligence processes covering labour rights, working conditions, and human rights impacts."
    )
    modern_slavery: CategoryAssessment = Field(
        description="Category 2: Modern slavery and forced labour — formal statements, Modern Slavery Act compliance, policies, and explicit risk management processes."
    )
    sustainability_reporting: CategoryAssessment = Field(
        description="Category 3: Sustainability or ESG reporting — structured sustainability reports, ESG disclosures, or formal reporting frameworks (e.g. GRI, TCFD)."
    )
    supplier_code_of_conduct: CategoryAssessment = Field(
        description="Category 4: Supplier code of conduct or sourcing policies — formal codes, supplier standards, or contractual sustainability requirements."
    )

    executive_summary: str = Field(
        description="A 3-5 sentence supplier-level summary based only on the provided evidence."
    )
    key_red_flags: List[str] = Field(
        description="Major disclosure weaknesses, lack of specificity, or auditability concerns."
    )
    scoring_notes: str = Field(
        description="Brief note describing how the score was determined and any important caveats about evidence quality."
    )


# GEMINI CLIENT

def get_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in .env")
    return genai.Client(api_key=api_key)


def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set in .env")
    return OpenAI(api_key=api_key)


def safe_gemini_call(client, **kwargs):
    max_retries = 5
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(**kwargs)
        except Exception as e:
            error_text = str(e).lower()
            if (
                ("429" in error_text or "rate limit" in error_text or "resource_exhausted" in error_text)
                and attempt < max_retries - 1
            ):
                wait_time = 30 * (attempt + 1)
                print(f"Rate limit hit (attempt {attempt + 1}/{max_retries}). Waiting {wait_time}s...")
                time.sleep(wait_time)
            else:
                raise
    raise RuntimeError("Max retries exceeded for Gemini call.")


# TEXT / EVIDENCE HELPERS

def clean_text(text: Optional[str]) -> str:
    text = str(text or "").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def truncate_quote(text: str, max_len: int = 450) -> str:
    text = clean_text(text)
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def build_evidence_bundle(group: pd.DataFrame) -> Tuple[str, Dict[str, Dict[str, str]]]:
    """
    Convert row-wise extracted evidence into a stable evidence bundle with IDs.
    Returns:
      compiled_evidence_text: string passed to the model
      evidence_map: dict keyed by evidence_id for validation and export
    """
    compiled_parts = []
    evidence_map: Dict[str, Dict[str, str]] = {}

    group = group.reset_index(drop=True)

    for idx, (_, row) in enumerate(group.iterrows(), start=1):
        evidence_id = f"E{idx:03d}"
        source_url = clean_text(row.get("source_url", "Unknown Source"))
        topic = clean_text(row.get("topic", "General"))
        passage = clean_text(row.get("supporting_passage", ""))

        if not passage:
            continue

        evidence_map[evidence_id] = {
            "source_url": source_url,
            "topic": topic,
            "passage": passage,
        }

        compiled_parts.append(
            f"[{evidence_id}]\n"
            f"Source URL: {source_url}\n"
            f"Topic: {topic}\n"
            f"Passage: {passage}\n"
        )

    compiled_evidence = "\n\n".join(compiled_parts)
    return compiled_evidence[:500000], evidence_map


# PROMPT

def build_scoring_prompt(supplier_name: str, compiled_evidence: str) -> str:
    return f"""
You are a supplier due diligence analyst assessing supplier disclosures for CSDDD-relevant due diligence signals.

Your job is to score the supplier ONLY on the basis of the compiled evidence below.
Do not use outside knowledge. Do not infer facts that are not reasonably supported by the evidence.
Be conservative: generic ESG language should score low unless it is linked to concrete process evidence.

Supplier Name: {supplier_name}

Disclosure categories to assess:

1) human_rights
Assess whether the supplier has formal human rights policies, commitments, or due diligence processes
covering labour rights, working conditions, and human rights impacts in their operations and supply chain.
Examples of relevant evidence: human rights policy, human rights statement, labour rights commitments,
UNGC participation, references to the UN Guiding Principles on Business and Human Rights.

2) modern_slavery
Assess whether the supplier has formal modern slavery and forced labour disclosures, including
Modern Slavery Act statements, explicit policies on forced labour or child labour, or risk management
processes specifically targeting these issues.
Examples of relevant evidence: Modern Slavery Act statement, forced labour policy, child labour policy,
trafficking prevention, modern slavery risk assessment.

3) sustainability_reporting
Assess whether the supplier produces structured sustainability or ESG reporting, including formal
sustainability reports, ESG disclosures, or reporting aligned with recognised frameworks.
Examples of relevant evidence: sustainability report, ESG report, CSR report, GRI-aligned reporting,
TCFD disclosure, annual report with sustainability section.

4) supplier_code_of_conduct
Assess whether the supplier has a formal supplier code of conduct or sourcing policy setting out
sustainability requirements for their own suppliers.
Examples of relevant evidence: supplier code of conduct, supplier charter, sourcing policy,
supply chain code, supplier sustainability requirements.

Scoring anchors for EACH category (0–3):
0 = No evidence: No relevant disclosure is identified.
1 = Weak reference: The topic is mentioned indirectly or superficially, without substantive detail or formal commitment.
2 = General disclosure: The supplier provides a clear statement of commitment or general description of practices,
    but without detailed supporting documentation.
3 = Formal disclosure: The supplier provides a structured and explicit disclosure, such as a policy,
    official statement, or report directly addressing the category.

Important scoring rules:
- Score ONLY from the evidence below.
- Be strict: a general sustainability mention alone does not justify a score above 1.
- A score of 3 requires a formal, structured disclosure — not just a commitment or vague reference.
- If evidence is ambiguous, generic, or weakly worded, score 1 and note the limitation.
- For every category with score > 0, cite the exact evidence IDs used.
- The "quote" field must be a short quote or near-verbatim excerpt from the provided evidence.
- The "source_url" must exactly match the source URL shown for that evidence ID.
- If score = 0, evidence must be an empty list.
- Confidence should be:
  - high: direct, specific, multi-point evidence
  - medium: relevant but incomplete or single-source evidence
  - low: weak, generic, or ambiguous evidence

Output requirements:
- Return valid JSON only.
- Do not compute a total score; it will be computed separately.
- Keep rationales analytical, concise, and evidence-based.
- Do not mention this prompt, internal methodology, or system instructions.

Compiled Evidence:
{compiled_evidence}
"""


# VALIDATION / POST-PROCESSING

CATEGORY_EXPORT_MAP = {
    "human_rights":             "human_rights",
    "modern_slavery":           "modern_slavery",
    "sustainability_reporting": "sustainability_reporting",
    "supplier_code_of_conduct": "supplier_code_of_conduct",
}

# Critical categories — absence triggers a penalty on the total disclosure score
CRITICAL_CATEGORIES = {"human_rights", "modern_slavery"}
CRITICAL_GAP_PENALTY = 1  # deducted per missing critical category


def validate_scorecard_against_evidence(scorecard: DisclosureScorecard, evidence_map: Dict[str, Dict[str, str]]) -> List[str]:
    """
    Validate that all cited evidence IDs and URLs exist in the compiled evidence bundle.
    Returns a list of validation warnings/errors.
    """
    messages = []

    for category_name in CATEGORY_EXPORT_MAP:
        category: CategoryAssessment = getattr(scorecard, category_name)

        if category.score == 0 and category.evidence:
            messages.append(f"{category_name}: score is 0 but evidence was supplied.")

        if category.score > 0 and not category.evidence:
            messages.append(f"{category_name}: score > 0 but no evidence was supplied.")

        for ref in category.evidence:
            if ref.evidence_id not in evidence_map:
                messages.append(f"{category_name}: unknown evidence_id {ref.evidence_id}")
                continue

            expected_url = evidence_map[ref.evidence_id]["source_url"]
            if clean_text(ref.source_url) != clean_text(expected_url):
                messages.append(
                    f"{category_name}: source_url mismatch for {ref.evidence_id} "
                    f"(expected '{expected_url}', got '{ref.source_url}')"
                )

            original_passage = evidence_map[ref.evidence_id]["passage"].lower()
            quote_norm = clean_text(ref.quote).lower()

            if quote_norm and quote_norm not in original_passage:
                if len(quote_norm) > 40 and quote_norm[:40] not in original_passage:
                    messages.append(
                        f"{category_name}: quote for {ref.evidence_id} does not appear to match the source passage."
                    )

    return messages


def compute_total_score(scorecard: DisclosureScorecard) -> int:
    """
    Sum category scores (max 12) and apply a penalty for each critical
    category (human rights, modern slavery) with a score of 0, as defined
    in thesis section 3.3.2.
    """
    raw = (
        scorecard.human_rights.score
        + scorecard.modern_slavery.score
        + scorecard.sustainability_reporting.score
        + scorecard.supplier_code_of_conduct.score
    )
    penalty = sum(
        CRITICAL_GAP_PENALTY
        for cat in CRITICAL_CATEGORIES
        if getattr(scorecard, cat).score == 0
    )
    return max(0, raw - penalty)


def critical_gap_flag(scorecard: DisclosureScorecard) -> str:
    """Return a comma-separated list of critical categories with score 0, or empty string."""
    missing = [cat for cat in CRITICAL_CATEGORIES if getattr(scorecard, cat).score == 0]
    return ", ".join(missing) if missing else ""


def flatten_evidence(refs: List[EvidenceReference]) -> str:
    if not refs:
        return ""
    return " | ".join(
        [
            f"{r.evidence_id} :: {r.source_url} :: {truncate_quote(r.quote, 180)}"
            for r in refs
        ]
    )


def join_list(values: Optional[List[str]]) -> str:
    values = values or []
    return "; ".join([clean_text(v) for v in values if clean_text(v)])


# AGENT

class EvaluationAgent:
    """
    Evaluation agent for supplier sustainability disclosure assessment.

    Supports both OpenAI (gpt-* models) and Google Gemini (gemini-* models).
    API is selected automatically based on the model_name prefix.
    """

    def __init__(self, model_name: str = "gemini-2.5-flash"):
        self.model_name = model_name
        self.is_openai = model_name.lower().startswith("gpt-")

        if self.is_openai:
            self.openai_client = get_openai_client()
            self.gemini_client = None
        else:
            self.gemini_client = get_client()
            self.openai_client = None

    def score_supplier(self, supplier_name: str, compiled_evidence: str) -> DisclosureScorecard:
        if self.is_openai:
            return self._score_openai(supplier_name, compiled_evidence)
        else:
            return self._score_gemini(supplier_name, compiled_evidence)

    def _score_gemini(self, supplier_name: str, compiled_evidence: str) -> DisclosureScorecard:
        prompt = build_scoring_prompt(supplier_name, compiled_evidence)

        response = safe_gemini_call(
            self.gemini_client,
            model=self.model_name,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": DisclosureScorecard,
                "temperature": 0.1,
            },
        )

        parsed = response.parsed
        if parsed is None:
            raise ValueError("Gemini did not return structured output.")
        return parsed

    def _score_openai(self, supplier_name: str, compiled_evidence: str) -> DisclosureScorecard:
        prompt = build_scoring_prompt(supplier_name, compiled_evidence)

        max_retries = 5
        for attempt in range(max_retries):
            try:
                response = self.openai_client.beta.chat.completions.parse(
                    model=self.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a supplier due diligence analyst. "
                                "Return valid JSON only matching the requested schema."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    response_format=DisclosureScorecard,
                    temperature=0.1,
                )
                parsed = response.choices[0].message.parsed
                if parsed is None:
                    raise ValueError("OpenAI did not return structured output.")
                return parsed

            except Exception as e:
                error_text = str(e).lower()
                if (
                    ("429" in error_text or "rate_limit" in error_text)
                    and attempt < max_retries - 1
                ):
                    wait_time = 30 * (attempt + 1)
                    print(f"Rate limit hit (attempt {attempt + 1}/{max_retries}). Waiting {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    raise

        raise RuntimeError("Max retries exceeded for OpenAI call.")


# IO

def load_reader_output(file_path: str) -> pd.DataFrame:
    raw = file_path.strip().strip('"').strip("'")
    path = Path(raw)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    else:
        raise ValueError("Unsupported file type. Use CSV or Excel.")

    required = {"supplier_name", "supporting_passage"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}. "
            "Feed this the processing-agent output containing supplier_name and supporting_passage."
        )

    for col in ["source_url", "topic"]:
        if col not in df.columns:
            df[col] = ""

    return df


# BATCH RUNNER

def _empty_row(supplier_name: str, note: str, is_error: bool = False) -> dict:
    """Build a zero-score output row for no-evidence or error cases."""
    return {
        "supplier_name":            supplier_name,
        "disclosure_score_out_of_12": 0,
        "critical_gap_flag":        "human_rights, modern_slavery",
        "executive_summary":        note,
        "key_red_flags":            note if is_error else "No usable evidence",
        "scoring_notes":            note,
        "validation_notes":         note,
        "agent_role":               "evaluation_agent",

        "human_rights_score":             0,
        "human_rights_rationale":         "",
        "human_rights_strengths":         "",
        "human_rights_gaps":              "",
        "human_rights_concerns":          "",
        "human_rights_confidence":        "",
        "human_rights_audit_trail":       "",

        "modern_slavery_score":           0,
        "modern_slavery_rationale":       "",
        "modern_slavery_strengths":       "",
        "modern_slavery_gaps":            "",
        "modern_slavery_concerns":        "",
        "modern_slavery_confidence":      "",
        "modern_slavery_audit_trail":     "",

        "sustainability_reporting_score":      0,
        "sustainability_reporting_rationale":  "",
        "sustainability_reporting_strengths":  "",
        "sustainability_reporting_gaps":       "",
        "sustainability_reporting_concerns":   "",
        "sustainability_reporting_confidence": "",
        "sustainability_reporting_audit_trail":"",

        "supplier_code_of_conduct_score":      0,
        "supplier_code_of_conduct_rationale":  "",
        "supplier_code_of_conduct_strengths":  "",
        "supplier_code_of_conduct_gaps":       "",
        "supplier_code_of_conduct_concerns":   "",
        "supplier_code_of_conduct_confidence": "",
        "supplier_code_of_conduct_audit_trail":"",
    }


def _scorecard_to_row(parsed: DisclosureScorecard, total_score: int,
                       gap_flag: str, validation_messages: list) -> dict:
    """Flatten a DisclosureScorecard into an output dict."""
    def cat(name):
        return getattr(parsed, name)

    return {
        "supplier_name":              parsed.supplier_name,
        "disclosure_score_out_of_12": total_score,
        "critical_gap_flag":          gap_flag,
        "executive_summary":          parsed.executive_summary,
        "key_red_flags":              join_list(parsed.key_red_flags),
        "scoring_notes":              parsed.scoring_notes,
        "validation_notes":           " | ".join(validation_messages) if validation_messages else "OK",
        "agent_role":                 "evaluation_agent",

        "human_rights_score":             cat("human_rights").score,
        "human_rights_rationale":         cat("human_rights").rationale,
        "human_rights_strengths":         join_list(cat("human_rights").strengths),
        "human_rights_gaps":              join_list(cat("human_rights").gaps),
        "human_rights_concerns":          join_list(cat("human_rights").contradictions_or_concerns),
        "human_rights_confidence":        cat("human_rights").confidence,
        "human_rights_audit_trail":       flatten_evidence(cat("human_rights").evidence),

        "modern_slavery_score":           cat("modern_slavery").score,
        "modern_slavery_rationale":       cat("modern_slavery").rationale,
        "modern_slavery_strengths":       join_list(cat("modern_slavery").strengths),
        "modern_slavery_gaps":            join_list(cat("modern_slavery").gaps),
        "modern_slavery_concerns":        join_list(cat("modern_slavery").contradictions_or_concerns),
        "modern_slavery_confidence":      cat("modern_slavery").confidence,
        "modern_slavery_audit_trail":     flatten_evidence(cat("modern_slavery").evidence),

        "sustainability_reporting_score":      cat("sustainability_reporting").score,
        "sustainability_reporting_rationale":  cat("sustainability_reporting").rationale,
        "sustainability_reporting_strengths":  join_list(cat("sustainability_reporting").strengths),
        "sustainability_reporting_gaps":       join_list(cat("sustainability_reporting").gaps),
        "sustainability_reporting_concerns":   join_list(cat("sustainability_reporting").contradictions_or_concerns),
        "sustainability_reporting_confidence": cat("sustainability_reporting").confidence,
        "sustainability_reporting_audit_trail":flatten_evidence(cat("sustainability_reporting").evidence),

        "supplier_code_of_conduct_score":      cat("supplier_code_of_conduct").score,
        "supplier_code_of_conduct_rationale":  cat("supplier_code_of_conduct").rationale,
        "supplier_code_of_conduct_strengths":  join_list(cat("supplier_code_of_conduct").strengths),
        "supplier_code_of_conduct_gaps":       join_list(cat("supplier_code_of_conduct").gaps),
        "supplier_code_of_conduct_concerns":   join_list(cat("supplier_code_of_conduct").contradictions_or_concerns),
        "supplier_code_of_conduct_confidence": cat("supplier_code_of_conduct").confidence,
        "supplier_code_of_conduct_audit_trail":flatten_evidence(cat("supplier_code_of_conduct").evidence),
    }


def run_scorer_batch(input_file: str, model_name: str = "gemini-2.5-flash"):
    df = load_reader_output(input_file)
    evaluation_agent = EvaluationAgent(model_name=model_name)

    # Track all supplier names before filtering — for zero-evidence fallback
    all_input_suppliers = set(df["supplier_name"].dropna().astype(str).str.strip().unique())

    valid_df = df[
        df["supporting_passage"].notna()
        & (df["supporting_passage"].astype(str).str.strip() != "")
    ].copy()

    grouped = valid_df.groupby("supplier_name", dropna=True)
    print(f"Loaded {len(grouped)} unique suppliers to score.")

    all_scores = []

    for supplier_name, group in grouped:
        print(f"\nEvaluation agent scoring supplier: {supplier_name} ({len(group)} pieces of evidence)")

        compiled_evidence, evidence_map = build_evidence_bundle(group)

        if not compiled_evidence.strip():
            print("  [!] No valid evidence after cleaning.")
            all_scores.append(_empty_row(supplier_name, "No usable evidence after cleaning."))
            continue

        try:
            parsed = evaluation_agent.score_supplier(supplier_name, compiled_evidence)
            validation_messages = validate_scorecard_against_evidence(parsed, evidence_map)
            total_score = compute_total_score(parsed)
            gap_flag = critical_gap_flag(parsed)

            all_scores.append(_scorecard_to_row(parsed, total_score, gap_flag, validation_messages))

            print(f"  -> Disclosure score: {total_score}/12"
                  + (f" | Critical gaps: {gap_flag}" if gap_flag else ""))
            if validation_messages:
                print(f"  -> Validation warnings: {len(validation_messages)}")

        except (ValidationError, ValueError) as e:
            print(f"  [!] Structured scoring failed for {supplier_name}: {e}")
            all_scores.append(_empty_row(supplier_name, f"Scoring Error: {e}", is_error=True))

        except Exception as e:
            print(f"  [!] Failed to score {supplier_name}: {e}")
            all_scores.append(_empty_row(supplier_name, f"Scoring Error: {e}", is_error=True))

    # ── Zero-evidence fallback ────────────────────────────────────────────────
    # Add zero-score rows for any supplier that was in the input but never scored
    # (i.e. had no supporting_passage after the reader stage).
    scored_suppliers = {row["supplier_name"] for row in all_scores}
    for supplier_name in sorted(all_input_suppliers - scored_suppliers):
        print(f"\n  [!] No evidence found for {supplier_name} — applying zero-score fallback.")
        all_scores.append(_empty_row(supplier_name, "No public evidence found for this supplier."))

    out_df = pd.DataFrame(all_scores)

    if "disclosure_score_out_of_12" in out_df.columns:
        out_df = out_df.sort_values("disclosure_score_out_of_12", ascending=False)

    input_stem = Path(input_file).stem
    clean_stem = input_stem.replace("_processing_agent_extracted", "")
    clean_stem = clean_stem.replace("_read_extracted", "")
    output_file = Path(input_file).parent / f"{clean_stem}_evaluation_agent_scores.xlsx"

    out_df.to_excel(output_file, index=False)
    print(f"\nDone! Saved evaluation-agent scorecards to: {output_file}")


if __name__ == "__main__":
    print("Evaluation Agent for Supplier Sustainability Disclosure Assessment")
    print("Supported input: .csv, .xlsx")
    print("Required: The output file from the processing/reader agent\n")

    input_file = input("Enter input file path: ").strip()
    run_scorer_batch(input_file=input_file)