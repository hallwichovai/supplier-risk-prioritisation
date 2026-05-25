import json
import os
import re
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd
import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from crawler import crawl_supplier


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

# Gemini configuration

GEMINI_API_KEY = (
    os.getenv("GEMINI_API_KEY")
    or os.getenv("GOOGLE_API_KEY")
    or ""
).strip().strip('"').strip("'")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
# Active OpenAI configuration

OPENAI_API_KEY = (os.getenv("OPENAI_API_KEY") or "").strip().strip('"').strip("'")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Tavily configuration

TAVILY_API_KEY = (os.getenv("TAVILY_API_KEY") or "").strip().strip('"').strip("'")
TAVILY_SEARCH_URL = "https://api.tavily.com/search"


# Pydantic schemas

class RelevantSource(BaseModel):
    source_url: str
    relevance: str = Field(description="Very short explanation of why this URL is relevant.")
    primary_category: str = Field(description="One main category only.")
    secondary_categories: List[str] = Field(default_factory=list)
    document_type: str = Field(
        description="webpage, pdf, sustainability report, annual report, policy, "
                    "code of conduct, statement, initiative membership page"
    )
    confidence: str = Field(description="high, medium, or low")

    ungc_reference_found: Optional[bool] = None
    ungc_reference_type: Optional[str] = None

    iso_14001_found: Optional[bool] = None
    iso_45001_found: Optional[bool] = None
    iso_9001_found: Optional[bool] = None
    iso_26000_found: Optional[bool] = None
    iso_37001_found: Optional[bool] = None
    iso_20400_found: Optional[bool] = None
    iso_50001_found: Optional[bool] = None

    ecovadis_found: Optional[bool] = None
    ecovadis_status: Optional[str] = None
    ecovadis_source_url: Optional[str] = None

    key_evidence: Optional[str] = Field(
        default=None,
        description="Short grounded evidence snippet or explanation taken from the candidate data."
    )


class SupplierReview(BaseModel):
    supplier_name: str
    supplier_url: str
    summary: str
    relevant_sources: List[RelevantSource] = Field(default_factory=list)
    excluded_urls: List[str] = Field(default_factory=list)
    retrieval_issues: List[str] = Field(default_factory=list)
    retrieval_reasoning_mode: str = Field(
        default="iterative link inspection + second-level crawl + tavily fallback + grounded LLM filtering"
    )


# Retrieval Agent

class RetrievalAgent:
    """Retrieval agent for the thesis multi-agent system.

    Supports OpenAI and Gemini for the LLM-based candidate review step.
    The crawling itself is still handled by crawler.py; this class only controls
    which LLM reviews the candidate URLs after crawling.
    """

    def __init__(self, model_name: str = OPENAI_MODEL):
        self.model_name = str(model_name or OPENAI_MODEL).strip()

    def review_candidates(
        self,
        supplier_name: str,
        supplier_url: str,
        candidates_df: pd.DataFrame,
    ) -> SupplierReview:
        model_lower = self.model_name.lower()

        if model_lower.startswith("gpt-"):
            return review_with_openai(
                supplier_name=supplier_name,
                supplier_url=supplier_url,
                candidates_df=candidates_df,
                model_name=self.model_name,
            )

        if model_lower.startswith("gemini"):
            return review_with_gemini(
                supplier_name=supplier_name,
                supplier_url=supplier_url,
                candidates_df=candidates_df,
                model_name=self.model_name,
            )

        raise ValueError(f"Unsupported retrieval model: {self.model_name}")
# OpenAI helpers

def sanitize_df_for_excel(df: pd.DataFrame) -> pd.DataFrame:
    """Strip illegal characters from all string columns before writing to Excel."""
    df = df.copy()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].apply(
            lambda x: x.encode("utf-8", errors="ignore").decode("utf-8")[:5000]
            if isinstance(x, str) else x
        )
    return df


def get_openai_headers() -> dict:
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is not set in .env")
    return {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }


def extract_text_from_responses_api(data: dict) -> str:
    output_text = data.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    output = data.get("output", [])
    parts = []
    for item in output:
        if item.get("type") == "message":
            for content_item in item.get("content", []):
                if content_item.get("type") == "output_text":
                    text = content_item.get("text", "")
                    if text:
                        parts.append(text)

    text = "\n".join(parts).strip()
    if text:
        return text

    raise ValueError(f"No text content returned by OpenAI. Response: {data}")


# File loading

SPEND_BINS = [0, 1_000_000, 10_000_000, 100_000_000, float("inf")]
SPEND_LABELS = ["Tier 1", "Tier 2", "Tier 3", "Tier 4"]
SPEND_MULTIPLIERS = {
    "Tier 1": 0.5,
    "Tier 2": 1.0,
    "Tier 3": 1.5,
    "Tier 4": 2.0,
}

INDUSTRY_RISK_SCORES = {
    "manufacturer": 3,
    "wholesaler": 1,
    "other": 2,
}


def load_supplier_file(file_path: str) -> pd.DataFrame:
    raw = file_path.strip().strip('"').strip("'")
    path = Path(raw)

    candidates = [path]
    if not path.is_absolute():
        candidates.append(BASE_DIR / path)
    candidates.append(Path.cwd() / path.name)

    resolved = None
    for p in candidates:
        if p.exists():
            resolved = p.resolve()
            break

    if resolved is None:
        raise FileNotFoundError(f"File not found: {file_path}")

    if "retrieval_agent_results" in resolved.name.lower():
        raise ValueError("You selected an output file instead of the original input file.")

    if resolved.suffix.lower() == ".csv":
        df = pd.read_csv(resolved)
    elif resolved.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(resolved)
    else:
        raise ValueError("Unsupported file type. Use CSV or Excel.")

    required_cols = ["supplier_name", "supplier_url"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # ── Spend tier (optional column) ─────────────────────────────────────────
    has_spend_raw  = "Spend_2025" in df.columns
    has_spend_tier = "spend_tier" in df.columns

    if has_spend_raw:
        df["Spend_2025"] = pd.to_numeric(df["Spend_2025"], errors="coerce")
        df["spend_tier"] = pd.cut(
            df["Spend_2025"],
            bins=SPEND_BINS,
            labels=SPEND_LABELS,
        ).astype(str)
        missing_spend = df["Spend_2025"].isna()
        df.loc[missing_spend, "spend_tier"] = "Tier 1"
        df["spend_missing"] = missing_spend
        df["spend_multiplier"] = df["spend_tier"].map(SPEND_MULTIPLIERS)
        n_missing = missing_spend.sum()
        if n_missing:
            print(f"  Warning: {n_missing} suppliers have missing Spend_2025 — defaulted to Tier 1 (×0.5)")
        print(f"  Spend tier distribution:\n{df['spend_tier'].value_counts().to_string()}")
    elif has_spend_tier:
        # Input already has pre-binned spend_tier (e.g. Spend_Tier_2025 renamed to spend_tier)
        df["spend_tier"] = df["spend_tier"].astype(str).str.strip()
        # Normalise values like "Tier1" or "1" to "Tier 1"
        df["spend_tier"] = df["spend_tier"].apply(
            lambda x: f"Tier {x}" if x.isdigit() else x
        )
        invalid_tiers = ~df["spend_tier"].isin(SPEND_MULTIPLIERS.keys())
        if invalid_tiers.any():
            print(f"  Warning: {invalid_tiers.sum()} unrecognised spend_tier values — defaulted to Tier 1")
            df.loc[invalid_tiers, "spend_tier"] = "Tier 1"
        df["Spend_2025"] = None
        df["spend_missing"] = False
        df["spend_multiplier"] = df["spend_tier"].map(SPEND_MULTIPLIERS)
        print(f"  Spend tier distribution (from pre-binned input):\n{df['spend_tier'].value_counts().to_string()}")
    else:
        print("  Note: No 'Spend_2025' or 'spend_tier' column found — spend tier will not be applied.")
        df["Spend_2025"] = None
        df["spend_tier"] = None
        df["spend_missing"] = False
        df["spend_multiplier"] = 1.0

    # ── Industry risk (optional column) ─────────────────────────────────────
    has_industry = "industry" in df.columns
    if has_industry:
        df["industry"] = (
            df["industry"]
            .fillna("other")
            .astype(str)
            .str.strip()
            .str.lower()
        )
        invalid_industry = ~df["industry"].isin(INDUSTRY_RISK_SCORES.keys())
        n_invalid = int(invalid_industry.sum())
        if n_invalid:
            print(
                "  Warning: "
                f"{n_invalid} suppliers have invalid industry values — defaulted to 'other'"
            )
            df.loc[invalid_industry, "industry"] = "other"
        df["industry_risk_score"] = df["industry"].map(INDUSTRY_RISK_SCORES).fillna(0).astype(int)
        print(f"  Industry distribution:\n{df['industry'].value_counts().to_string()}")
    else:
        print("  Note: No 'industry' column found — industry risk will default to 'other' (0).")
        df["industry"] = "other"
        df["industry_risk_score"] = 0

    keep_cols = [
        "supplier_name", "supplier_url",
        "Spend_2025", "spend_tier", "spend_missing", "spend_multiplier",
        "industry", "industry_risk_score",
    ]
    df = df[[c for c in keep_cols if c in df.columns]].copy()

    df["supplier_name"] = df["supplier_name"].astype(str).str.strip()
    df["supplier_url"] = df["supplier_url"].astype(str).str.strip()

    df = df[
        (df["supplier_name"] != "")
        & (df["supplier_name"].str.lower() != "nan")
        & (df["supplier_url"] != "")
        & (df["supplier_url"].str.lower() != "nan")
    ].reset_index(drop=True)

    print(f"Loaded input file: {resolved}")
    print(f"Rows to process: {len(df)}")
    return df


# LLM prompt preparation

def prepare_candidates_for_llm(df: pd.DataFrame) -> str:
    keep_cols = [
        "supplier_name", "base_url", "source_url", "anchor_text", "page_title",
        "discovery_score", "content_score", "score", "category", "matched_keywords",
        "is_pdf", "inspection_status", "inspection_error_detail", "status",
        "error_detail", "final_url", "status_code", "content_type", "content_excerpt",
        "ungc_participant_status", "ungc_proof", "ungc_source_url",
        "iso_14001_status", "iso_14001_proof",
        "iso_45001_status", "iso_45001_proof",
        "iso_9001_status", "iso_9001_proof",
        "iso_26000_status", "iso_26000_proof",
        "iso_37001_status", "iso_37001_proof",
        "iso_20400_status", "iso_20400_proof",
        "iso_50001_status", "iso_50001_proof",
        "ecovadis_status", "ecovadis_proof", "ecovadis_source_url",
        "llm_relevance_note",
        "crawl_depth",  # include crawl depth so LLM can see second-level results
    ]
    existing_cols = [c for c in keep_cols if c in df.columns]
    clean_df = df[existing_cols].copy()

    if "inspection_status" in clean_df.columns:
        keep_ungc = (
            clean_df["ungc_participant_status"]
            .fillna("").astype(str).str.startswith("yes")
        )
        keep_ecovadis = (
            clean_df["ecovadis_status"]
            .fillna("").astype(str).str.startswith("yes")
        )
        clean_df = clean_df[
            (
                ~clean_df["inspection_status"].isin(
                    ["blocked_403", "not_found_404", "inspection_error"]
                )
            )
            | keep_ungc
            | keep_ecovadis
        ].copy()

    sort_cols = [c for c in ["score", "content_score", "discovery_score"] if c in clean_df.columns]
    if sort_cols:
        clean_df = clean_df.sort_values(
            sort_cols,
            ascending=[False] * len(sort_cols),
            na_position="last",
        )

    return clean_df.to_json(orient="records", force_ascii=False)


def build_react_prompt(supplier_name: str, supplier_url: str, candidates_json: str) -> str:
    return f"""
You are a sustainability analyst assessing a supplier's public disclosures and how well the supplier appears to
perform against CSDDD-related expectations.

You are responsible for identifying the most relevant public sources that indicate the supplier's approach to:
- due diligence
- human rights
- labour rights
- responsible sourcing
- governance
- environmental management
- health and safety
- formal sustainability disclosures
- initiative participation
- ISO-related evidence
- EcoVadis evidence

Your task:
1. Keep URLs that are genuinely relevant to CSDDD-related supplier disclosure assessment.
2. Exclude irrelevant URLs such as product pages, generic marketing pages, shopping pages,
   careers pages, or unrelated corporate content.
3. Prefer formal disclosures such as reports, policies, statements, codes of conduct,
   supplier standards, and initiative membership references.
4. Use only the candidate evidence provided.
5. Be conservative and grounded.
6. Return structured JSON only.

Primary category options:
- Human_Rights_Modern_Slavery
- Sustainability_Report
- Annual_Report
- Policies
- Supplier_Code_of_Conduct
- General_Sustainability
- UN_Global_Compact
- ISO_Related
- Other_Relevant_CSDDD

Important rules:
- Use only the candidate data provided below.
- Do not invent URLs.
- Do not interpret missing evidence as negative evidence unless the candidate explicitly supports that.
- If a candidate has explicit ISO proof or UNGC proof, use that signal.
- Treat ungc_participant_status carefully:
  - yes or yes_active = positive UNGC participation signal
  - yes_delisted, yes_non_communicating, or other yes_* statuses = UNGC-related evidence is present,
    but participation may not currently be active
  - no = no UNGC match found
  - lookup_failed = retrieval issue, not evidence of non-participation
- If ungc_participant_status starts with "yes", then ungc_reference_found should usually be true.
- Use ungc_reference_type to describe the status, e.g.: "active", "delisted", "non_communicating".
- Treat ecovadis_status carefully:
  - yes_platinum, yes_gold, yes_silver, yes_bronze, yes_committed, yes_rated, yes_unspecified =
    EcoVadis-related evidence is present
  - no = page inspected and no EcoVadis evidence found
  - unknown = no reliable EcoVadis conclusion can be drawn from that candidate alone
- If ecovadis_status starts with "yes", then ecovadis_found should usually be true.
- Do not interpret ecovadis_status = unknown as negative evidence.
- ecovadis_status should preserve the candidate status: "yes_gold", "yes_silver", "yes_bronze",
  "yes_platinum", "yes_committed", "yes_rated", or "yes_unspecified".
- ecovadis_source_url should match the candidate source_url or final_url where EcoVadis evidence was found.
- If a candidate has low_text or pdf_no_extractable_text, mention this as a retrieval limitation if relevant.
- Note: candidates with crawl_depth=2 were found by following links from promising first-level pages.
  These may include sustainability sections not linked directly from the homepage — treat them as valid.
- Return valid JSON only. No markdown fences. No explanation outside JSON.

Output must match exactly this schema:

{{
  "supplier_name": "string",
  "supplier_url": "string",
  "summary": "string",
  "relevant_sources": [
    {{
      "source_url": "string",
      "relevance": "string",
      "primary_category": "string",
      "secondary_categories": ["string"],
      "document_type": "string",
      "confidence": "high|medium|low",
      "ungc_reference_found": true,
      "ungc_reference_type": "string or null",
      "iso_14001_found": true,
      "iso_45001_found": true,
      "iso_9001_found": true,
      "iso_26000_found": true,
      "iso_37001_found": true,
      "iso_20400_found": true,
      "iso_50001_found": true,
      "ecovadis_found": true,
      "ecovadis_status": "string or null",
      "ecovadis_source_url": "string or null",
      "key_evidence": "string or null"
    }}
  ],
  "excluded_urls": ["string"],
  "retrieval_issues": ["string"],
  "retrieval_reasoning_mode": "string"
}}

Supplier name: {supplier_name}
Supplier URL: {supplier_url}

Candidate URLs:
{candidates_json}
""".strip()


# JSON extraction and OpenAI call

def extract_json_from_text(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Could not locate valid JSON object in LLM response.")

    json_text = text[start:end + 1]
    return json.loads(json_text)


def review_with_openai(
    supplier_name: str,
    supplier_url: str,
    candidates_df: pd.DataFrame,
    model_name: str = OPENAI_MODEL,
    max_retries: int = 5,
) -> SupplierReview:
    candidates_json = prepare_candidates_for_llm(candidates_df)
    prompt = build_react_prompt(supplier_name, supplier_url, candidates_json)

    headers = get_openai_headers()
    url = "https://api.openai.com/v1/responses"

    payload = {
        "model": model_name,
        "input": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "You are a precise sustainability analyst. "
                            "Return only valid JSON matching the requested schema."
                        ),
                    }
                ],
            },
            {
                "role": "user",
                "content": [{"type": "input_text", "text": prompt}],
            },
        ],
        "text": {"format": {"type": "json_object"}},
    }

    last_error = None
    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=120)
            response.raise_for_status()
            data = response.json()
            content = extract_text_from_responses_api(data)
            parsed_json = extract_json_from_text(content)
            parsed = SupplierReview.model_validate(parsed_json)
            return parsed

        except Exception as e:
            last_error = e
            msg = str(e).lower()
            if ("429" in msg or "rate limit" in msg) and attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"  Rate limit hit for {supplier_name}. Waiting {wait_time}s...")
                time.sleep(wait_time)
            else:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    print(f"  Retrying {supplier_name} after error: {e}")
                    time.sleep(wait_time)
                else:
                    raise last_error

    raise last_error

def review_with_gemini(
    supplier_name: str,
    supplier_url: str,
    candidates_df: pd.DataFrame,
    model_name: str = GEMINI_MODEL,
    max_retries: int = 5,
) -> SupplierReview:
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY is not set in .env")

    try:
        from google import genai
        from google.genai import types as genai_types
    except ImportError as e:
        raise ImportError(
            "google-genai is not installed. "
            "Run: python -m pip install google-genai"
        ) from e

    candidates_json = prepare_candidates_for_llm(candidates_df)
    prompt = build_react_prompt(supplier_name, supplier_url, candidates_json)

    client = genai.Client(api_key=GEMINI_API_KEY)

    full_prompt = (
        "You are a precise sustainability analyst. "
        "Return only valid JSON matching the requested schema. "
        "Do not include markdown fences or explanatory text outside the JSON.\n\n"
        + prompt
    )

    last_error = None

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=full_prompt,
                config=genai_types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )

            content = response.text or ""
            parsed_json = extract_json_from_text(content)
            parsed = SupplierReview.model_validate(parsed_json)
            return parsed

        except Exception as e:
            last_error = e
            msg = str(e).lower()

            if ("429" in msg or "rate limit" in msg) and attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"  Gemini rate limit hit for {supplier_name}. Waiting {wait_time}s...")
                time.sleep(wait_time)
            elif attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"  Retrying {supplier_name} after Gemini error: {e}")
                time.sleep(wait_time)
            else:
                raise last_error

    raise last_error

# Output flattening

def flatten_supplier_review(review: SupplierReview) -> pd.DataFrame:
    rows = []

    if review.relevant_sources:
        for item in review.relevant_sources:
            rows.append({
                "supplier_name": review.supplier_name,
                "supplier_url": review.supplier_url,
                "source_url": item.source_url,
                "relevance": item.relevance,
                "primary_category": item.primary_category,
                "secondary_categories": "; ".join(item.secondary_categories) if item.secondary_categories else None,
                "document_type": item.document_type,
                "confidence": item.confidence,
                "ungc_reference_found": item.ungc_reference_found,
                "ungc_reference_type": item.ungc_reference_type,
                "iso_14001_found": item.iso_14001_found,
                "iso_45001_found": item.iso_45001_found,
                "iso_9001_found": item.iso_9001_found,
                "iso_26000_found": item.iso_26000_found,
                "iso_37001_found": item.iso_37001_found,
                "iso_20400_found": item.iso_20400_found,
                "iso_50001_found": item.iso_50001_found,
                "ecovadis_found": item.ecovadis_found,
                "ecovadis_status": item.ecovadis_status,
                "ecovadis_source_url": item.ecovadis_source_url,
                "key_evidence": item.key_evidence,
                "summary": review.summary,
                "retrieval_issues": "; ".join(review.retrieval_issues) if review.retrieval_issues else None,
                "retrieval_reasoning_mode": review.retrieval_reasoning_mode,
                "agent_role": "retrieval_agent",
            })
    else:
        rows.append({
            "supplier_name": review.supplier_name,
            "supplier_url": review.supplier_url,
            "source_url": None,
            "relevance": None,
            "primary_category": None,
            "secondary_categories": None,
            "document_type": None,
            "confidence": None,
            "ungc_reference_found": None,
            "ungc_reference_type": None,
            "iso_14001_found": None,
            "iso_45001_found": None,
            "iso_9001_found": None,
            "iso_26000_found": None,
            "iso_37001_found": None,
            "iso_20400_found": None,
            "iso_50001_found": None,
            "ecovadis_found": None,
            "ecovadis_status": None,
            "ecovadis_source_url": None,
            "key_evidence": None,
            "summary": review.summary,
            "retrieval_issues": "; ".join(review.retrieval_issues) if review.retrieval_issues else
                                "No relevant sources identified by OpenAI",
            "retrieval_reasoning_mode": review.retrieval_reasoning_mode,
            "agent_role": "retrieval_agent",
        })

    return pd.DataFrame(rows)


def excluded_urls_df(review: SupplierReview) -> pd.DataFrame:
    rows = []
    for url in review.excluded_urls:
        rows.append({
            "supplier_name": review.supplier_name,
            "supplier_url": review.supplier_url,
            "excluded_url": url,
            "agent_role": "retrieval_agent",
        })
    return pd.DataFrame(rows)


# EcoVadis Tavily search enrichment — post-crawl step

# EcoVadis staleness helpers (mirrored from crawler.py)

def _extract_ecovadis_year(text: str) -> int | None:
    """
    Extract the most recent year within a 300-character window around the
    first 'ecovadis' mention. Returns int year or None if not found.
    """
    normalized = (text or "").lower().replace("eco vadis", "ecovadis")
    idx = normalized.find("ecovadis")
    if idx == -1:
        return None
    window_start = max(0, idx - 300)
    window_end = min(len(normalized), idx + 300)
    window = normalized[window_start:window_end]
    years = [int(y) for y in re.findall(r'\b(20(?:1[8-9]|2[0-9]|30))\b', window)]
    return max(years) if years else None


def _is_ecovadis_stale(year: int) -> bool:
    """Returns True if year is definitively more than 12 months old."""
    from datetime import date
    return year < (date.today().year - 1)


# EcoVadis keywords used to classify Tavily search results
ECOVADIS_MEDAL_KEYWORDS = {
    "yes_platinum": ["platinum"],
    "yes_gold":     ["gold"],
    "yes_silver":   ["silver"],
    "yes_bronze":   ["bronze"],
    "yes_committed": ["committed"],
    "yes_rated":    ["rated", "ecovadis rating", "ecovadis score"],
}


def _classify_ecovadis_status(text: str) -> str:
    """
    Scan a snippet of text for EcoVadis medal/status keywords.
    Returns the most specific status found, or 'yes_unspecified' if
    EcoVadis is mentioned but no medal level can be determined.
    """
    text_lower = text.lower()
    for status, keywords in ECOVADIS_MEDAL_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            return status
    return "yes_unspecified"


def check_ecovadis_via_tavily(
    supplier_name: str,
    website_url: str,
    api_key: str = TAVILY_API_KEY,
    max_results: int = 5,
    verbose: bool = True,
) -> dict:
    """
    Search Tavily for EcoVadis evidence for a given supplier.

    Returns a dict with keys:
        ecovadis_status   : e.g. "yes_gold", "yes_unspecified", "no"
        ecovadis_proof    : snippet of text evidence (or None)
        ecovadis_source_url: URL where evidence was found (or None)
    """
    empty = {"ecovadis_status": "no", "ecovadis_proof": None, "ecovadis_source_url": None}

    if not api_key:
        if verbose:
            print("    [Tavily] TAVILY_API_KEY not set — skipping EcoVadis search.")
        return empty

    query = f"{supplier_name} EcoVadis rating sustainability"

    try:
        response = requests.post(
            TAVILY_SEARCH_URL,
            json={
                "api_key": api_key,
                "query": query,
                "max_results": max_results,
                "search_depth": "basic",        # "advanced" uses 2× credits
                "include_answer": False,
                "include_raw_content": False,
            },
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        if verbose:
            print(f"    [Tavily] Request failed: {e}")
        return empty

    results = data.get("results", [])
    if not results:
        return empty

    for result in results:
        url = result.get("url", "")
        content = result.get("content", "") or ""
        title = result.get("title", "") or ""
        combined = f"{title} {content}".lower()

        # Must mention EcoVadis to be useful
        if "ecovadis" not in combined:
            continue

        # Must also mention the supplier name (avoid false positives)
        name_tokens = supplier_name.lower().split()
        if not any(token in combined for token in name_tokens if len(token) > 3):
            continue

        # ── Staleness check 1: Tavily published_date field ────────────────
        published = result.get("published_date") or ""
        if published:
            pub_year_match = re.search(r'\b(20(?:1[8-9]|2[0-9]|30))\b', published)
            if pub_year_match and _is_ecovadis_stale(int(pub_year_match.group(1))):
                if verbose:
                    print(f"    [Tavily] Skipping stale result (published {published}): {url[:70]}")
                continue

        # ── Staleness check 2: year extracted from content text ───────────
        year_in_text = _extract_ecovadis_year(combined)
        if year_in_text is not None and _is_ecovadis_stale(year_in_text):
            if verbose:
                print(f"    [Tavily] Skipping stale result (year {year_in_text} in content): {url[:70]}")
            continue

        status = _classify_ecovadis_status(combined)
        proof_snippet = content[:300].strip() if content else title

        if verbose:
            print(f"    [Tavily] Found: {status} — {url}")

        return {
            "ecovadis_status": status,
            "ecovadis_proof": proof_snippet,
            "ecovadis_source_url": url,
        }

    return empty


def enrich_with_ecovadis_search(
    raw_df: pd.DataFrame,
    suppliers_df: pd.DataFrame,
    delay_seconds: float = 1.0,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    For each supplier whose crawl found no EcoVadis evidence, run
    check_ecovadis_via_tavily and apply the result to all rows for that
    supplier.

    Runs AFTER the main crawl loop with its own delay so it doesn't
    compete with page fetching for rate limit quota. Tavily is much more
    rate-limit-friendly than DuckDuckGo; 1 s between suppliers is fine
    for most plans. Set delay_seconds=0 if you have a high-quota plan.
    """
    if raw_df.empty:
        return raw_df

    df = raw_df.copy()

    for _, row in suppliers_df.iterrows():
        supplier_name = row["supplier_name"]
        supplier_url = row["supplier_url"]

        mask = df["supplier_name"] == supplier_name
        supplier_rows = df[mask]
        if supplier_rows.empty:
            continue

        # Skip if crawl already found a specific EcoVadis status
        best_rank = supplier_rows["ecovadis_status"].map(
            lambda x: ECOVADIS_RANK.get(str(x), -2)
        ).max()

        if best_rank >= 0:   # yes_unspecified or better already found by crawl
            if verbose:
                print(f"  EcoVadis search skipped for {supplier_name} "
                      f"(crawl found: {supplier_rows['ecovadis_status'].iloc[0]})")
            continue

        if verbose:
            print(f"  EcoVadis Tavily search: {supplier_name}...")

        result = check_ecovadis_via_tavily(
            supplier_name=supplier_name,
            website_url=supplier_url,
            verbose=verbose,
        )

        if ECOVADIS_RANK.get(result["ecovadis_status"], -2) >= 0:
            if verbose:
                print(f"    → {result['ecovadis_status']}: {str(result['ecovadis_proof'])[:100]}")
            df.loc[mask, "ecovadis_status"] = result["ecovadis_status"]
            df.loc[mask, "ecovadis_proof"] = result["ecovadis_proof"]
            df.loc[mask, "ecovadis_source_url"] = result["ecovadis_source_url"]
        else:
            if verbose:
                print(f"    → Not found via Tavily search")

        time.sleep(delay_seconds)

    return df


# Consolidation — one row per supplier

# EcoVadis status ranked best → worst for picking the strongest finding
ECOVADIS_RANK = {
    "yes_platinum": 6,
    "yes_gold": 5,
    "yes_silver": 4,
    "yes_bronze": 3,
    "yes_committed": 2,
    "yes_rated": 1,
    "yes_unspecified": 0,
    "unknown": -1,
    "no": -2,
}


def consolidate_to_one_row_per_supplier(
    raw_df: pd.DataFrame,
    agent_df: pd.DataFrame,
    summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Collapse all per-URL rows into one clean row per supplier.

    Sources:
    - raw_df (Raw_Candidates): ISO status/proof, EcoVadis, UNGC, top scored URLs
    - agent_df (Retrieval_Agent_Output): LLM summary, relevant source URLs
    - summary_df (Summary): run metadata
    """
    ISO_KEYS = [
        "iso_14001", "iso_45001", "iso_9001",
        "iso_26000", "iso_37001", "iso_20400", "iso_50001",
    ]

    rows = []

    for supplier_name in summary_df["supplier_name"].unique():
        raw = raw_df[raw_df["supplier_name"] == supplier_name].copy()
        agent = agent_df[agent_df["supplier_name"] == supplier_name].copy()
        summ = summary_df[summary_df["supplier_name"] == supplier_name].iloc[0]

        row = {
            "supplier_name": supplier_name,
            "supplier_url": summ.get("supplier_url", ""),
            "run_status": summ.get("run_status", ""),
            # ── Spend tier ────────────────────────────────────────────────────
            "spend_2025": summ.get("spend_2025"),
            "spend_tier": summ.get("spend_tier"),
            "spend_multiplier": summ.get("spend_multiplier", 1.0),
            "spend_missing": summ.get("spend_missing", False),
            # ── Industry risk ─────────────────────────────────────────────────
            "industry": summ.get("industry", "other"),
            "industry_risk_score": summ.get("industry_risk_score", 0),
        }

        # ── UNGC ─────────────────────────────────────────────────────────────
        # Same value on every raw row — just take first non-null
        row["ungc_participant_status"] = (
            raw["ungc_participant_status"].dropna().iloc[0]
            if "ungc_participant_status" in raw.columns and not raw["ungc_participant_status"].dropna().empty
            else "unknown"
        )
        row["ungc_proof"] = (
            raw["ungc_proof"].dropna().iloc[0]
            if "ungc_proof" in raw.columns and not raw["ungc_proof"].dropna().empty
            else None
        )
        row["ungc_source_url"] = (
            raw["ungc_source_url"].dropna().iloc[0]
            if "ungc_source_url" in raw.columns and not raw["ungc_source_url"].dropna().empty
            else None
        )

        # ── HQ country ───────────────────────────────────────────────────────
        # Take the first non-null value across all crawled rows.
        # Priority is already baked in: UNGC country is written to every row
        # during the crawl, so it appears first when non-null.
        row["hq_country"] = (
            raw["hq_country"].dropna().iloc[0]
            if "hq_country" in raw.columns and not raw["hq_country"].dropna().empty
            else None
        )

        # ── ISO certifications ────────────────────────────────────────────────
        # Take "yes" if ANY row across all inspected pages found it,
        # and keep the proof snippet from the highest-scoring page that found it
        for iso in ISO_KEYS:
            status_col = f"{iso}_status"
            proof_col = f"{iso}_proof"
            if status_col not in raw.columns:
                row[f"{iso}_status"] = "no"
                row[f"{iso}_proof"] = None
                row[f"{iso}_source_url"] = None
                continue

            yes_rows = raw[raw[status_col] == "yes"]
            if not yes_rows.empty:
                # Pick the row with highest score as the proof source
                best = yes_rows.loc[yes_rows["score"].fillna(-999).idxmax()]
                row[f"{iso}_status"] = "yes"
                row[f"{iso}_proof"] = best.get(proof_col)
                row[f"{iso}_source_url"] = best.get("source_url")
            else:
                row[f"{iso}_status"] = "no"
                row[f"{iso}_proof"] = None
                row[f"{iso}_source_url"] = None

        # ── EcoVadis ─────────────────────────────────────────────────────────
        # Pick the strongest status found across all rows
        if "ecovadis_status" in raw.columns:
            best_ecovadis_row = raw.loc[
                raw["ecovadis_status"]
                .map(lambda x: ECOVADIS_RANK.get(str(x), -2))
                .idxmax()
            ]
            row["ecovadis_status"] = best_ecovadis_row.get("ecovadis_status", "unknown")
            row["ecovadis_proof"] = best_ecovadis_row.get("ecovadis_proof")
            row["ecovadis_source_url"] = best_ecovadis_row.get("ecovadis_source_url")
        else:
            row["ecovadis_status"] = "unknown"
            row["ecovadis_proof"] = None
            row["ecovadis_source_url"] = None

        # ── Top relevant source URLs ──────────────────────────────────────────
        # Up to 5 highest-scoring successfully inspected pages
        if not raw.empty and "score" in raw.columns:
            raw["score"] = pd.to_numeric(raw["score"], errors="coerce").fillna(0)
            top_urls = (
                raw[raw["status"] == "success"]
                .nlargest(5, "score")[["source_url", "score", "anchor_text", "category"]]
                .dropna(subset=["source_url"])
            )
            row["top_source_url_1"] = top_urls.iloc[0]["source_url"] if len(top_urls) > 0 else None
            row["top_source_url_2"] = top_urls.iloc[1]["source_url"] if len(top_urls) > 1 else None
            row["top_source_url_3"] = top_urls.iloc[2]["source_url"] if len(top_urls) > 2 else None
            row["top_source_url_4"] = top_urls.iloc[3]["source_url"] if len(top_urls) > 3 else None
            row["top_source_url_5"] = top_urls.iloc[4]["source_url"] if len(top_urls) > 4 else None

            # ── Separated prioritisation components ────────────────────────────
            # Spend and industry are kept as distinct signals so the final
            # prioritisation remains transparent and auditable.
            best_raw_score = top_urls.iloc[0]["score"] if len(top_urls) > 0 else 0
            multiplier = float(row.get("spend_multiplier") or 1.0)
            industry_risk_score = int(row.get("industry_risk_score") or 0)
            row["best_raw_score"] = best_raw_score
            row["spend_adjusted_score"] = round(float(best_raw_score or 0) * multiplier, 1)
            row["final_priority_score"] = round(row["spend_adjusted_score"] + industry_risk_score, 1)
        else:
            for i in range(1, 6):
                row[f"top_source_url_{i}"] = None
            row["best_raw_score"] = None
            row["spend_adjusted_score"] = None
            row["final_priority_score"] = None

        # ── LLM summary and relevant URLs from agent output ───────────────────
        row["llm_summary"] = summ.get("summary")
        row["retrieval_issues"] = summ.get("retrieval_issues")

        if not agent.empty:
            relevant_urls = agent["source_url"].dropna().tolist()
            row["llm_relevant_urls"] = "; ".join(relevant_urls) if relevant_urls else None

            # Aggregate ISO found flags from LLM output (True if any row says True)
            for iso in ISO_KEYS:
                col = f"{iso}_found"
                if col in agent.columns:
                    row[f"{iso}_llm_confirmed"] = bool(agent[col].any())
                else:
                    row[f"{iso}_llm_confirmed"] = None

            # EcoVadis LLM finding
            if "ecovadis_found" in agent.columns:
                row["ecovadis_llm_confirmed"] = bool(agent["ecovadis_found"].any())
            if "ecovadis_status" in agent.columns:
                agent_ecovadis = agent["ecovadis_status"].dropna()
                if not agent_ecovadis.empty:
                    # Take strongest status from LLM output
                    row["ecovadis_llm_status"] = max(
                        agent_ecovadis.tolist(),
                        key=lambda x: ECOVADIS_RANK.get(str(x), -2),
                    )
                else:
                    row["ecovadis_llm_status"] = None
            else:
                row["ecovadis_llm_confirmed"] = None
                row["ecovadis_llm_status"] = None
        else:
            row["llm_relevant_urls"] = None
            for iso in ISO_KEYS:
                row[f"{iso}_llm_confirmed"] = None
            row["ecovadis_llm_confirmed"] = None
            row["ecovadis_llm_status"] = None

        # ── All matched keywords (union across all rows) ──────────────────────
        if "matched_keywords" in raw.columns:
            all_kw = set()
            for kw_str in raw["matched_keywords"].dropna():
                all_kw.update(k.strip() for k in str(kw_str).split(";") if k.strip())
            row["all_matched_keywords"] = "; ".join(sorted(all_kw)) if all_kw else None
        else:
            row["all_matched_keywords"] = None

        rows.append(row)

    return pd.DataFrame(rows)


# Batch runner

def run_batch(
    input_file: str,
    top_n_candidates: int = 35,
    crawl_delay_seconds: float = 0.5,   # slightly increased default for politeness
    model_name: str = OPENAI_MODEL,
    max_suppliers: Optional[int] = None,
    enable_second_level_crawl: bool = True,   # passed through to crawler
    enable_search_fallback: bool = True,      # renamed from enable_google_fallback
):
    suppliers_df = load_supplier_file(input_file)

    if max_suppliers is not None:
        suppliers_df = suppliers_df.head(max_suppliers).copy()

    user_agent = os.getenv(
        "USER_AGENT",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    )
    retrieval_agent = RetrievalAgent(model_name=model_name)

    raw_candidate_tables = []
    filtered_tables = []
    excluded_tables = []
    summary_rows = []

    for idx, row in suppliers_df.iterrows():
        supplier_name = row["supplier_name"]
        supplier_url = row["supplier_url"]
        spend_2025 = row.get("Spend_2025")
        spend_tier = row.get("spend_tier")
        spend_multiplier = row.get("spend_multiplier", 1.0)
        spend_missing = row.get("spend_missing", False)
        industry = row.get("industry", "other")
        industry_risk_score = row.get("industry_risk_score", 0)

        print(f"\n[{idx + 1}/{len(suppliers_df)}] Processing: {supplier_name} "
              f"({supplier_url}) | Spend tier: {spend_tier or 'N/A'} ×{spend_multiplier}"
              + (" [spend missing]" if spend_missing else "")
              + f" | Industry: {industry} (+{industry_risk_score})")

        try:
            candidates_df = crawl_supplier(
                supplier_name=supplier_name,
                website_url=supplier_url,
                industry=industry,
                industry_risk_score=industry_risk_score,
                top_n_candidates=top_n_candidates,
                inspect_limit=max(top_n_candidates, 40),   # minimum 40
                delay_seconds=crawl_delay_seconds,
                verbose=True,
                user_agent=user_agent,
                use_openai=False,
                openai_top_k=0,
                enable_second_level_crawl=enable_second_level_crawl,
                enable_google_fallback=enable_search_fallback,  # crawler.py still uses this param name
            )

            if candidates_df is None:
                candidates_df = pd.DataFrame()

            candidates_df = candidates_df.copy()
            candidates_df["input_supplier_name"] = supplier_name
            candidates_df["input_supplier_url"] = supplier_url
            candidates_df["spend_2025"] = spend_2025
            candidates_df["spend_tier"] = spend_tier
            candidates_df["spend_multiplier"] = spend_multiplier
            candidates_df["spend_missing"] = spend_missing
            candidates_df["industry"] = industry
            candidates_df["industry_risk_score"] = industry_risk_score
            candidates_df["agent_role"] = "retrieval_agent"
            raw_candidate_tables.append(candidates_df)

            print(f"  Crawl complete: {len(candidates_df)} candidates. Running LLM review...")

            review = retrieval_agent.review_candidates(
                supplier_name=supplier_name,
                supplier_url=supplier_url,
                candidates_df=candidates_df,
            )

            filtered_tables.append(flatten_supplier_review(review))

            excl_df = excluded_urls_df(review)
            if not excl_df.empty:
                excluded_tables.append(excl_df)

            summary_rows.append({
                "supplier_name": supplier_name,
                "supplier_url": supplier_url,
                "spend_2025": spend_2025,
                "spend_tier": spend_tier,
                "spend_multiplier": spend_multiplier,
                "spend_missing": spend_missing,
                "industry": industry,
                "industry_risk_score": industry_risk_score,
                "candidate_rows": len(candidates_df),
                "relevant_urls_kept": len(review.relevant_sources),
                "excluded_urls": len(review.excluded_urls),
                "retrieval_issues": "; ".join(review.retrieval_issues) if review.retrieval_issues else None,
                "summary": review.summary,
                "retrieval_reasoning_mode": review.retrieval_reasoning_mode,
                "agent_role": "retrieval_agent",
                "run_status": "success",
            })

            # Print a quick summary of key findings after each supplier
            ungc_status = candidates_df["ungc_participant_status"].iloc[0] if "ungc_participant_status" in candidates_df.columns and not candidates_df.empty else "unknown"
            ecovadis_hits = candidates_df[candidates_df.get("ecovadis_status", pd.Series(dtype=str)).str.startswith("yes", na=False)] if "ecovadis_status" in candidates_df.columns else pd.DataFrame()
            print(f"  → UNGC: {ungc_status} | EcoVadis hits: {len(ecovadis_hits)} | "
                  f"Relevant sources: {len(review.relevant_sources)}")

            time.sleep(2)

        except Exception as e:
            print(f"  ERROR for {supplier_name}: {e}")
            summary_rows.append({
                "supplier_name": supplier_name,
                "supplier_url": supplier_url,
                "spend_2025": spend_2025,
                "spend_tier": spend_tier,
                "spend_multiplier": spend_multiplier,
                "spend_missing": spend_missing,
                "industry": industry,
                "industry_risk_score": industry_risk_score,
                "candidate_rows": None,
                "relevant_urls_kept": None,
                "excluded_urls": None,
                "retrieval_issues": str(e),
                "summary": None,
                "retrieval_reasoning_mode": None,
                "agent_role": "retrieval_agent",
                "run_status": "failed",
            })

            raw_candidate_tables.append(pd.DataFrame([{
                "input_supplier_name": supplier_name,
                "input_supplier_url": supplier_url,
                "supplier_name": supplier_name,
                "base_url": supplier_url,
                "source_url": None,
                "anchor_text": None,
                "page_title": None,
                "discovery_score": None,
                "content_score": None,
                "score": None,
                "category": None,
                "matched_keywords": None,
                "is_pdf": None,
                "inspection_status": "batch_failed",
                "inspection_error_detail": str(e),
                "status": "failed",
                "error_detail": str(e),
                "final_url": None,
                "status_code": None,
                "content_type": None,
                "content_excerpt": None,
                "industry": industry,
                "industry_risk_score": industry_risk_score,
                "ungc_participant_status": None,
                "ungc_proof": None,
                "ungc_source_url": None,
                "iso_14001_status": None, "iso_14001_proof": None,
                "iso_45001_status": None, "iso_45001_proof": None,
                "iso_9001_status": None,  "iso_9001_proof": None,
                "iso_26000_status": None, "iso_26000_proof": None,
                "iso_37001_status": None, "iso_37001_proof": None,
                "iso_20400_status": None, "iso_20400_proof": None,
                "iso_50001_status": None, "iso_50001_proof": None,
                "ecovadis_status": None,
                "ecovadis_proof": None,
                "ecovadis_source_url": None,
                "llm_relevance_note": None,
                "crawl_depth": None,
                "agent_role": "retrieval_agent",
            }]))

    raw_candidates_df = pd.concat(raw_candidate_tables, ignore_index=True) if raw_candidate_tables else pd.DataFrame()

    # Always produce a DataFrame with the correct column structure even when
    # no relevant sources were found — prevents reader_agent from crashing on
    # missing columns when loading the Retrieval_Agent_Output sheet.
    RETRIEVAL_OUTPUT_COLS = [
        "supplier_name", "supplier_url", "source_url",
        "relevance", "primary_category", "secondary_categories",
        "document_type", "confidence", "ungc_reference_found",
        "ungc_reference_type", "iso_14001_found", "iso_45001_found",
        "iso_9001_found", "iso_26000_found", "iso_37001_found",
        "iso_20400_found", "iso_50001_found", "ecovadis_found",
        "ecovadis_status", "ecovadis_source_url", "key_evidence",
        "summary", "retrieval_issues", "retrieval_reasoning_mode", "agent_role",
    ]
    if filtered_tables:
        filtered_results_df = pd.concat(filtered_tables, ignore_index=True)
        # Ensure all expected columns are present
        for col in RETRIEVAL_OUTPUT_COLS:
            if col not in filtered_results_df.columns:
                filtered_results_df[col] = None
    else:
        filtered_results_df = pd.DataFrame(columns=RETRIEVAL_OUTPUT_COLS)

    excluded_df = pd.concat(excluded_tables, ignore_index=True) if excluded_tables else pd.DataFrame()
    summary_df = pd.DataFrame(summary_rows)

    # ── EcoVadis Tavily search enrichment ─────────────────────────────────────
    # Runs after all crawling is done, with its own delay per supplier,
    # so rate limits from the crawl phase don't affect search quality.
    if not raw_candidates_df.empty:
        print("\nRunning EcoVadis Tavily search enrichment...")
        print("(Set TAVILY_API_KEY in .env for reliable results)")
        raw_candidates_df = enrich_with_ecovadis_search(
            raw_df=raw_candidates_df,
            suppliers_df=suppliers_df,
            delay_seconds=1.0,
            verbose=True,
        )

    # ── Inject EcoVadis URLs into Retrieval_Agent_Output ──────────────────────
    # enrich_with_ecovadis_search writes EcoVadis findings only to raw_candidates_df.
    # This block promotes confirmed EcoVadis URLs into filtered_results_df so the
    # reader_agent picks them up as scoreable evidence.
    if not raw_candidates_df.empty and "ecovadis_source_url" in raw_candidates_df.columns:
        existing_source_urls = set(filtered_results_df["source_url"].dropna().tolist())
        ecovadis_rows = []

        for supplier_name in raw_candidates_df["supplier_name"].unique():
            sup_raw = raw_candidates_df[raw_candidates_df["supplier_name"] == supplier_name]

            ecovadis_urls = sup_raw["ecovadis_source_url"].dropna()
            if ecovadis_urls.empty:
                continue

            ecovadis_url = ecovadis_urls.iloc[0]
            ecovadis_status = (
                sup_raw["ecovadis_status"].dropna().iloc[0]
                if not sup_raw["ecovadis_status"].dropna().empty
                else "no"
            )

            # Only inject confirmed positives not already in the output
            if ECOVADIS_RANK.get(str(ecovadis_status), -2) >= 0 and ecovadis_url not in existing_source_urls:
                sup_url = (
                    sup_raw["supplier_url"].iloc[0]
                    if "supplier_url" in sup_raw.columns
                    else sup_raw["base_url"].iloc[0]
                )
                ecovadis_proof = (
                    sup_raw["ecovadis_proof"].dropna().iloc[0]
                    if "ecovadis_proof" in sup_raw.columns and not sup_raw["ecovadis_proof"].dropna().empty
                    else None
                )
                ecovadis_rows.append({
                    "supplier_name":            supplier_name,
                    "supplier_url":             sup_url,
                    "source_url":               ecovadis_url,
                    "relevance":                f"EcoVadis {ecovadis_status} evidence found via Tavily search",
                    "primary_category":         "General_Sustainability",
                    "secondary_categories":     None,
                    "document_type":            "webpage",
                    "confidence":               "high",
                    "ungc_reference_found":     None,
                    "ungc_reference_type":      None,
                    "iso_14001_found":          None,
                    "iso_45001_found":          None,
                    "iso_9001_found":           None,
                    "iso_26000_found":          None,
                    "iso_37001_found":          None,
                    "iso_20400_found":          None,
                    "iso_50001_found":          None,
                    "ecovadis_found":           True,
                    "ecovadis_status":          ecovadis_status,
                    "ecovadis_source_url":      ecovadis_url,
                    "key_evidence":             ecovadis_proof,
                    "summary":                  None,
                    "retrieval_issues":         None,
                    "retrieval_reasoning_mode": "tavily_ecovadis_enrichment",
                    "agent_role":               "retrieval_agent",
                })
                existing_source_urls.add(ecovadis_url)

        if ecovadis_rows:
            filtered_results_df = pd.concat(
                [filtered_results_df, pd.DataFrame(ecovadis_rows)],
                ignore_index=True,
            )
            print(f"\nInjected {len(ecovadis_rows)} EcoVadis URL(s) into Retrieval_Agent_Output.")

    # ── HQ country Tavily enrichment ──────────────────────────────────────────
    # For suppliers where the crawl didn't surface a country, ask Tavily.
    if not raw_candidates_df.empty and TAVILY_API_KEY:
        from crawler import lookup_hq_country_via_tavily
        print("\nRunning HQ country enrichment...")
        for _, sup_row in suppliers_df.iterrows():
            sup_name = sup_row["supplier_name"]
            sup_url  = sup_row["supplier_url"]
            mask = raw_candidates_df["supplier_name"] == sup_name

            already = raw_candidates_df.loc[mask, "hq_country"].dropna()
            if not already.empty:
                print(f"  {sup_name}: country already found ({already.iloc[0]}) — skipping")
                continue

            print(f"  {sup_name}: querying Tavily for HQ country...")
            country = lookup_hq_country_via_tavily(
                supplier_name=sup_name,
                website_url=sup_url,
                verbose=True,
            )
            if country:
                raw_candidates_df.loc[mask, "hq_country"] = country
                print(f"    → {country}")
            else:
                print(f"    → not found")
            time.sleep(1.0)

    # Build the consolidated one-row-per-supplier sheet
    consolidated_df = pd.DataFrame()
    if not summary_df.empty and not raw_candidates_df.empty:
        try:
            consolidated_df = consolidate_to_one_row_per_supplier(
                raw_df=raw_candidates_df,
                agent_df=filtered_results_df,
                summary_df=summary_df,
            )
        except Exception as e:
            print(f"Warning: consolidation failed — {e}")

    input_stem = Path(input_file).stem
    output_file = Path(input_file).parent / f"{input_stem}_retrieval_agent_results.xlsx"

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        # Consolidated is the PRIMARY sheet — written first so it's the default tab
        if not consolidated_df.empty:
            sanitize_df_for_excel(consolidated_df).to_excel(writer, sheet_name="Results", index=False)
        sanitize_df_for_excel(summary_df).to_excel(writer, sheet_name="Summary", index=False)
        sanitize_df_for_excel(filtered_results_df).to_excel(writer, sheet_name="Retrieval_Agent_Output", index=False)
        # Sanitize all string columns to remove illegal Excel characters
        for col in raw_candidates_df.select_dtypes(include=["object"]).columns:
            raw_candidates_df[col] = raw_candidates_df[col].apply(
                lambda x: x.encode("utf-8", errors="ignore").decode("utf-8")[:2000]
                if isinstance(x, str) else x
            )
        sanitize_df_for_excel(raw_candidates_df).to_excel(writer, sheet_name="Raw_Candidates", index=False)
        sanitize_df_for_excel(excluded_df).to_excel(writer, sheet_name="Excluded_URLs", index=False)

    print(f"\n{'='*60}")
    print(f"Done. Processed {len(suppliers_df)} suppliers.")
    print(f"Saved results to: {output_file}")
    print(f"{'='*60}")


# Entry point

if __name__ == "__main__":
    print("=" * 60)
    print("Retrieval Agent — Supplier Sustainability Disclosure")
    print("=" * 60)
    print(f"OpenAI API key loaded : {bool(OPENAI_API_KEY)}")
    print(f"OpenAI model          : {OPENAI_MODEL}")
    print(f"Gemini API key loaded : {bool(GEMINI_API_KEY)}")
    print(f"Gemini model          : {GEMINI_MODEL}")
    print(f"Tavily API key loaded : {bool(TAVILY_API_KEY)}")
    print()
    print("Supported input formats : .csv, .xlsx")
    print("Required columns        : supplier_name, supplier_url")
    print("Optional columns        : Spend_2025, industry")
    print()

    input_file = input("Enter input file path: ").strip()

    # Allow user to optionally disable second-level crawl / search fallback
    # for faster runs during testing
    second_level = input("Enable second-level crawl? [Y/n]: ").strip().lower()
    enable_second = second_level != "n"

    search_fb = input("Enable Tavily search fallback? [Y/n]: ").strip().lower()
    enable_search = search_fb != "n"

    run_batch(
        input_file=input_file,
        top_n_candidates=30,
        crawl_delay_seconds=0.5,
        model_name=OPENAI_MODEL,
        max_suppliers=None,
        enable_second_level_crawl=enable_second,
        enable_search_fallback=enable_search,
    )