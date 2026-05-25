import io
import os
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field
from pypdf import PdfReader
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)


# SCHEMA
ALLOWED_PRIMARY_CATEGORIES = [
    "Human_Rights_Modern_Slavery",
    "Sustainability_Report",
    "Annual_Report",
    "Policies",
    "Supplier_Code_of_Conduct",
    "General_Sustainability",
    "UN_Global_Compact",
    "ISO_Related",
    "Other_Relevant_CSDDD",
]


class ExtractedFinding(BaseModel):
    topic: str = Field(
        description=(
            "Main topic of the relevant content, such as human rights, modern slavery, "
            "due diligence, sustainability report, annual report, environmental policy, "
            "health and safety, UN Global Compact, or ISO-related evidence."
        )
    )
    relevance_reason: str = Field(
        description="Very short reason why this content is relevant for assessing supplier performance against CSDDD-related expectations."
    )
    supporting_passage: str = Field(
        description="Short grounded passage or short paraphrase of the relevant content from the source."
    )
    confidence: str = Field(description="high, medium, or low")


class URLReview(BaseModel):
    source_url: str
    document_type: str = Field(
        description="webpage, pdf, annual report, sustainability report, policy, statement, code of conduct, initiative membership page, or other"
    )
    is_relevant: bool
    primary_category: str = Field(
        description=(
            "One of: Human_Rights_Modern_Slavery, Sustainability_Report, Annual_Report, "
            "Policies, Supplier_Code_of_Conduct, General_Sustainability, "
            "UN_Global_Compact, ISO_Related, Other_Relevant_CSDDD"
        )
    )
    short_summary: str = Field(
        description="Very short summary of what this source says and why it is or is not relevant."
    )
    findings: List[ExtractedFinding] = Field(default_factory=list)
    retrieval_issues: List[str] = Field(default_factory=list)
    processing_agent_notes: List[str] = Field(default_factory=list)


# AGENT
class ProcessingAgent:
    """
    Processing agent for supplier sustainability disclosure analysis.

    Role:
    - fetch previously retrieved sources
    - extract grounded evidence from webpages and PDFs
    - structure evidence for downstream CSDDD-related evaluation
    """

    def __init__(self, model_name: str = "gemini-2.5-flash", user_agent: Optional[str] = None):
        # reader_agent uses the Google Gemini API exclusively (genai client).
        # If a non-Gemini model name is passed (e.g. from the OpenAI eval run),
        # fall back to gemini-2.5-flash so the processing stage always works.
        if not model_name.lower().startswith("gemini"):
            print(f"  [reader_agent] model_name='{model_name}' is not a Gemini model — "
                  f"falling back to 'gemini-2.5-flash' for the processing stage.")
            model_name = "gemini-2.5-flash"
        self.model_name = model_name
        self.client = get_client()
        self.session = get_robust_session(user_agent=user_agent)

    def process_url(
        self,
        supplier_name: str,
        supplier_url: str,
        source_url: str,
        category_hint: Optional[str] = None,
        retrieval_hints: Optional[dict] = None,
    ) -> URLReview:
        return review_single_url(
            supplier_name=supplier_name,
            supplier_url=supplier_url,
            source_url=source_url,
            category_hint=category_hint,
            retrieval_hints=retrieval_hints,
            model_name=self.model_name,
            client=self.client,
            session=self.session,
        )


# CLIENT / SESSION
def get_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in .env")
    return genai.Client(api_key=api_key)


def get_robust_session(user_agent: Optional[str] = None) -> requests.Session:
    session = requests.Session()
    session.headers.update({
        "User-Agent": user_agent or os.getenv(
            "USER_AGENT",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
    })

    retries = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET", "OPTIONS"],
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


# FETCH / EXTRACT
def fetch_url(
    session: requests.Session,
    url: str,
    timeout: int = 30,
) -> requests.Response:
    response = session.get(url, timeout=timeout, allow_redirects=True)

    # Better decoding for pages that can otherwise look corrupted
    if not response.encoding or response.encoding.lower() in {"iso-8859-1", "latin-1"}:
        response.encoding = response.apparent_encoding or response.encoding

    response.raise_for_status()
    return response


def extract_text_from_html(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")

    for tag in soup([
        "script", "style", "noscript", "nav", "footer", "header",
        "aside", "form", "svg"
    ]):
        tag.decompose()

    text = soup.get_text(separator=" ", strip=True)
    return " ".join(text.split())


def extract_text_from_pdf_bytes(pdf_bytes: bytes, max_pages: int = 60) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    texts = []

    total_pages = min(len(reader.pages), max_pages)
    for i in range(total_pages):
        try:
            page_text = reader.pages[i].extract_text() or ""
            if page_text.strip():
                texts.append(page_text)
        except Exception:
            continue

    return "\n".join(texts).strip()


def fetch_and_extract(
    url: str,
    session: requests.Session,
    html_char_limit: int = 250000,
    pdf_char_limit: int = 300000,
):
    try:
        response = fetch_url(session=session, url=url)
        content_type = response.headers.get("Content-Type", "").lower()
        final_url = response.url

        if "pdf" in content_type or final_url.lower().endswith(".pdf"):
            text = extract_text_from_pdf_bytes(response.content)
            text = text[:pdf_char_limit]
            notes = []
            if not text.strip():
                notes.append(
                    "PDF fetched but little or no extractable text was obtained. "
                    "The document may be scanned, image-based, protected, or poorly structured."
                )
            elif len(text) < 200:
                notes.append("PDF text extraction succeeded, but the extracted text is very short.")
            if len(text) >= pdf_char_limit:
                notes.append(f"PDF text was truncated to {pdf_char_limit} characters.")
            return {
                "source_url": final_url,
                "document_type_guess": "pdf",
                "text": text,
                "error": None,
                "notes": notes,
            }

        if "html" in content_type:
            text = extract_text_from_html(response.text)
            text = text[:html_char_limit]
            notes = []
            if len(text) < 200:
                notes.append(
                    "Extracted webpage text is very short. The page may be dynamic, boilerplate-heavy, "
                    "embedded, or not well captured by static extraction."
                )
            if len(text) >= html_char_limit:
                notes.append(f"Webpage text was truncated to {html_char_limit} characters.")
            return {
                "source_url": final_url,
                "document_type_guess": "webpage",
                "text": text,
                "error": None,
                "notes": notes,
            }

        return {
            "source_url": final_url,
            "document_type_guess": "other",
            "text": "",
            "error": f"Unsupported content type: {content_type}",
            "notes": [],
        }

    except requests.exceptions.RequestException as e:
        return {
            "source_url": url,
            "document_type_guess": "unknown",
            "text": "",
            "error": f"Failed to fetch document: {str(e)}",
            "notes": [],
        }


# PROMPT
def build_review_prompt(
    supplier_name: str,
    supplier_url: str,
    source_url: str,
    category_hint: Optional[str],
    text: str,
    document_type_guess: str,
    retrieval_hints: Optional[dict] = None,
) -> str:
    trimmed_text = text[:220000]
    retrieval_hints = retrieval_hints or {}

    return f"""
You are a sustainability and due diligence analyst assessing a supplier's public disclosures and how well the supplier appears to perform against CSDDD-related expectations.

Your task is to review one retrieved source, identify whether it contains relevant evidence, and return structured JSON only.

Supplier:
- supplier_name: {supplier_name}
- supplier_url: {supplier_url}

Source:
- source_url: {source_url}
- category_hint: {category_hint or "None"}
- document_type_guess: {document_type_guess}

Retrieval hints from the upstream retrieval layer:
- inspection_status: {retrieval_hints.get("inspection_status")}
- matched_keywords: {retrieval_hints.get("matched_keywords")}
- score: {retrieval_hints.get("score")}
- discovery_score: {retrieval_hints.get("discovery_score")}
- content_score: {retrieval_hints.get("content_score")}
- ungc_participant_status: {retrieval_hints.get("ungc_participant_status")}
- ungc_proof: {retrieval_hints.get("ungc_proof")}
- iso_14001_status: {retrieval_hints.get("iso_14001_status")}
- iso_14001_proof: {retrieval_hints.get("iso_14001_proof")}
- iso_45001_status: {retrieval_hints.get("iso_45001_status")}
- iso_45001_proof: {retrieval_hints.get("iso_45001_proof")}
- iso_9001_status: {retrieval_hints.get("iso_9001_status")}
- iso_9001_proof: {retrieval_hints.get("iso_9001_proof")}
- iso_26000_status: {retrieval_hints.get("iso_26000_status")}
- iso_26000_proof: {retrieval_hints.get("iso_26000_proof")}
- iso_37001_status: {retrieval_hints.get("iso_37001_status")}
- iso_37001_proof: {retrieval_hints.get("iso_37001_proof")}
- iso_20400_status: {retrieval_hints.get("iso_20400_status")}
- iso_20400_proof: {retrieval_hints.get("iso_20400_proof")}
- iso_50001_status: {retrieval_hints.get("iso_50001_status")}
- iso_50001_proof: {retrieval_hints.get("iso_50001_proof")}

Assess relevance to topics such as:
- human rights
- modern slavery
- forced labor / forced labour
- child labor / child labour
- labor rights / labour rights
- due diligence
- responsible sourcing
- supplier responsibility
- supplier code of conduct
- ethics / compliance
- sustainability
- ESG / CSR
- sustainability report
- annual report
- environmental policy
- health and safety
- UN Global Compact
- EcoVadis
- ISO 14001
- ISO 45001
- ISO 9001
- ISO 26000
- ISO 37001
- ISO 20400
- ISO 50001

Instructions:
1. Decide whether this source is genuinely relevant to assessing the supplier against CSDDD-related expectations.
2. Prefer concrete evidence over broad marketing language.
3. Extract only grounded, source-based findings.
4. Keep supporting_passage short and specific.
5. If the source is mostly irrelevant, set is_relevant = false.
6. Be conservative. Do not infer claims that are not supported by the source text.
7. Use primary_category from this set only:
   - Human_Rights_Modern_Slavery
   - Sustainability_Report
   - Annual_Report
   - Policies
   - Supplier_Code_of_Conduct
   - General_Sustainability
   - UN_Global_Compact
   - ISO_Related
   - Other_Relevant_CSDDD
8. Use retrieval_issues for weak text, extraction problems, ambiguity, or thin evidence.
9. Use processing_agent_notes for technical limitations such as truncated text, weak PDF extraction, boilerplate-heavy pages, or unclear structure.
10. If relevant, findings should focus on disclosure evidence, commitments, policies, due diligence processes, governance mechanisms, reporting, initiative participation, or ISO-related evidence.
11. Use the upstream retrieval hints as supporting context, but do not invent claims that are not grounded in the actual source text below.

Content:
{trimmed_text}
"""


# MODEL CALL
def safe_gemini_call(client, **kwargs):
    max_retries = 5

    for attempt in range(max_retries):
        try:
            return client.models.generate_content(**kwargs)
        except Exception as e:
            error_text = str(e)
            if (
                "429" in error_text
                or "rate limit" in error_text.lower()
                or "resource_exhausted" in error_text.lower()
            ) and attempt < max_retries - 1:
                wait_time = 20 * (attempt + 1)
                print(f"Rate limit hit (attempt {attempt + 1}/{max_retries}). Waiting {wait_time}s...")
                time.sleep(wait_time)
            else:
                raise

    raise RuntimeError("Max retries exceeded for Gemini call.")


# SINGLE URL REVIEW
def review_single_url(
    supplier_name: str,
    supplier_url: str,
    source_url: str,
    category_hint: Optional[str] = None,
    retrieval_hints: Optional[dict] = None,
    model_name: str = "gemini-2.5-flash",
    client=None,
    session: Optional[requests.Session] = None,
) -> URLReview:
    client = client or get_client()
    session = session or get_robust_session()

    fetched = fetch_and_extract(source_url, session=session)
    text = fetched["text"]
    notes = list(fetched.get("notes", []))

    if not text.strip():
        issue = fetched.get("error") or "No extractable text found on source."
        return URLReview(
            source_url=fetched["source_url"],
            document_type=fetched.get("document_type_guess", "other"),
            is_relevant=False,
            primary_category=category_hint if category_hint in ALLOWED_PRIMARY_CATEGORIES else "Other_Relevant_CSDDD",
            short_summary=f"Skipped: {issue}",
            findings=[],
            retrieval_issues=[issue],
            processing_agent_notes=notes + ["No usable text could be extracted for grounded review."],
        )

    prompt = build_review_prompt(
        supplier_name=supplier_name,
        supplier_url=supplier_url,
        source_url=fetched["source_url"],
        category_hint=category_hint,
        text=text,
        document_type_guess=fetched["document_type_guess"],
        retrieval_hints=retrieval_hints,
    )

    response = safe_gemini_call(
        client,
        model=model_name,
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": URLReview,
        },
    )

    parsed = response.parsed
    if parsed is None:
        raise ValueError("OPENAI did not return parsed structured output.")

    if parsed.primary_category not in ALLOWED_PRIMARY_CATEGORIES:
        parsed.primary_category = category_hint if category_hint in ALLOWED_PRIMARY_CATEGORIES else "Other_Relevant_CSDDD"

    if notes:
        parsed.processing_agent_notes.extend(notes)

    return parsed


# INPUT / OUTPUT
def load_input_file(file_path: str) -> pd.DataFrame:
    raw = file_path.strip().strip('"').strip("'")
    path = Path(raw)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() in [".xlsx", ".xls"]:
        xls = pd.ExcelFile(path)
        if "Retrieval_Agent_Output" in xls.sheet_names:
            print("  -> Found 'Retrieval_Agent_Output' sheet. Loading retrieval-agent URLs...")
            df = pd.read_excel(xls, sheet_name="Retrieval_Agent_Output")
        elif "OPENAI_Filtered" in xls.sheet_names:
            print("  -> Found legacy 'OPENAI_Filtered' sheet. Loading validated URLs...")
            df = pd.read_excel(xls, sheet_name="OPENAI_Filtered")
        else:
            df = pd.read_excel(xls)
    else:
        raise ValueError("Unsupported file type. Use CSV or Excel.")

    if "supplier_url" not in df.columns:
        if "input_supplier_url" in df.columns:
            df["supplier_url"] = df["input_supplier_url"]
        elif "base_url" in df.columns:
            df["supplier_url"] = df["base_url"]

    required_cols = ["supplier_name", "supplier_url", "source_url"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns in input file: {missing}. "
            "Make sure you are feeding it the output from crawler_agent.py."
        )

    # Capture all suppliers before filtering — needed for zero-evidence fallback
    all_suppliers = (
        df[["supplier_name", "supplier_url"]]
        .dropna(subset=["supplier_name"])
        .drop_duplicates(subset=["supplier_name"])
        .copy()
    )
    all_suppliers["supplier_name"] = all_suppliers["supplier_name"].astype(str).str.strip()
    all_suppliers["supplier_url"] = all_suppliers["supplier_url"].astype(str).str.strip()

    df = df[df["source_url"].notna()].copy()
    df["supplier_name"] = df["supplier_name"].astype(str).str.strip()
    df["supplier_url"] = df["supplier_url"].astype(str).str.strip()
    df["source_url"] = df["source_url"].astype(str).str.strip()

    # Keep supplier/source combinations unique
    df = df.drop_duplicates(subset=["supplier_name", "supplier_url", "source_url"]).reset_index(drop=True)

    return df, all_suppliers


def flatten_review_to_rows(
    supplier_name: str,
    supplier_url: str,
    review: URLReview,
    retrieval_hints: Optional[dict] = None,
) -> List[dict]:
    retrieval_hints = retrieval_hints or {}
    rows = []

    base_info = {
        "supplier_name": supplier_name,
        "supplier_url": supplier_url,
        "source_url": review.source_url,
        "document_type": review.document_type,
        "is_relevant": review.is_relevant,
        "primary_category": review.primary_category,
        "short_summary": review.short_summary,
        "retrieval_issues": "; ".join(review.retrieval_issues) if review.retrieval_issues else None,
        "processing_agent_notes": "; ".join(review.processing_agent_notes) if review.processing_agent_notes else None,
        "agent_role": "processing_agent",
        "retrieval_inspection_status": retrieval_hints.get("inspection_status"),
        "retrieval_matched_keywords": retrieval_hints.get("matched_keywords"),
        "retrieval_score": retrieval_hints.get("score"),
        "retrieval_discovery_score": retrieval_hints.get("discovery_score"),
        "retrieval_content_score": retrieval_hints.get("content_score"),
        "ungc_participant_status": retrieval_hints.get("ungc_participant_status"),
        "ungc_proof": retrieval_hints.get("ungc_proof"),
        "iso_14001_status": retrieval_hints.get("iso_14001_status"),
        "iso_14001_proof": retrieval_hints.get("iso_14001_proof"),
        "iso_45001_status": retrieval_hints.get("iso_45001_status"),
        "iso_45001_proof": retrieval_hints.get("iso_45001_proof"),
        "iso_9001_status": retrieval_hints.get("iso_9001_status"),
        "iso_9001_proof": retrieval_hints.get("iso_9001_proof"),
        "iso_26000_status": retrieval_hints.get("iso_26000_status"),
        "iso_26000_proof": retrieval_hints.get("iso_26000_proof"),
        "iso_37001_status": retrieval_hints.get("iso_37001_status"),
        "iso_37001_proof": retrieval_hints.get("iso_37001_proof"),
        "iso_20400_status": retrieval_hints.get("iso_20400_status"),
        "iso_20400_proof": retrieval_hints.get("iso_20400_proof"),
        "iso_50001_status": retrieval_hints.get("iso_50001_status"),
        "iso_50001_proof": retrieval_hints.get("iso_50001_proof"),
    }

    if not review.findings:
        row = base_info.copy()
        row.update({
            "topic": None,
            "relevance_reason": None,
            "supporting_passage": None,
            "confidence": None,
        })
        rows.append(row)
    else:
        for finding in review.findings:
            row = base_info.copy()
            row.update({
                "topic": finding.topic,
                "relevance_reason": finding.relevance_reason,
                "supporting_passage": finding.supporting_passage,
                "confidence": finding.confidence,
            })
            rows.append(row)

    return rows


# BATCH RUNNER
def run_reader_batch(input_file: str, model_name: str = "gemini-2.5-flash"):
    df, all_suppliers = load_input_file(input_file)
    print(f"Loaded {len(df)} URLs to process.")

    processing_agent = ProcessingAgent(model_name=model_name)
    all_findings = []

    for idx, row in df.iterrows():
        supplier_name = row["supplier_name"]
        supplier_url = row["supplier_url"]
        source_url = row["source_url"]
        category_hint = row.get("primary_category") if "primary_category" in row else None

        retrieval_hints = {
            "inspection_status": row.get("inspection_status"),
            "matched_keywords": row.get("matched_keywords"),
            "score": row.get("score"),
            "discovery_score": row.get("discovery_score"),
            "content_score": row.get("content_score"),
            "ungc_participant_status": row.get("ungc_participant_status"),
            "ungc_proof": row.get("ungc_proof"),
            "iso_14001_status": row.get("iso_14001_status"),
            "iso_14001_proof": row.get("iso_14001_proof"),
            "iso_45001_status": row.get("iso_45001_status"),
            "iso_45001_proof": row.get("iso_45001_proof"),
            "iso_9001_status": row.get("iso_9001_status"),
            "iso_9001_proof": row.get("iso_9001_proof"),
            "iso_26000_status": row.get("iso_26000_status"),
            "iso_26000_proof": row.get("iso_26000_proof"),
            "iso_37001_status": row.get("iso_37001_status"),
            "iso_37001_proof": row.get("iso_37001_proof"),
            "iso_20400_status": row.get("iso_20400_status"),
            "iso_20400_proof": row.get("iso_20400_proof"),
            "iso_50001_status": row.get("iso_50001_status"),
            "iso_50001_proof": row.get("iso_50001_proof"),
        }

        print(f"[{idx + 1}/{len(df)}] Processing agent reading: {source_url} (Supplier: {supplier_name})")

        try:
            review = processing_agent.process_url(
                supplier_name=supplier_name,
                supplier_url=supplier_url,
                source_url=source_url,
                category_hint=category_hint,
                retrieval_hints=retrieval_hints,
            )

            flattened_rows = flatten_review_to_rows(
                supplier_name=supplier_name,
                supplier_url=supplier_url,
                review=review,
                retrieval_hints=retrieval_hints,
            )
            all_findings.extend(flattened_rows)
            print(f"  -> Found {len(review.findings)} findings. Relevant: {review.is_relevant}")

        except Exception as e:
            print(f"  [!] Failed to process URL: {e}")
            all_findings.append({
                "supplier_name": supplier_name,
                "supplier_url": supplier_url,
                "source_url": source_url,
                "document_type": "error",
                "is_relevant": False,
                "primary_category": "Other_Relevant_CSDDD",
                "short_summary": f"System error: {str(e)}",
                "retrieval_issues": str(e),
                "processing_agent_notes": "Processing agent failed before evidence extraction.",
                "agent_role": "processing_agent",
                "retrieval_inspection_status": retrieval_hints.get("inspection_status"),
                "retrieval_matched_keywords": retrieval_hints.get("matched_keywords"),
                "retrieval_score": retrieval_hints.get("score"),
                "retrieval_discovery_score": retrieval_hints.get("discovery_score"),
                "retrieval_content_score": retrieval_hints.get("content_score"),
                "ungc_participant_status": retrieval_hints.get("ungc_participant_status"),
                "ungc_proof": retrieval_hints.get("ungc_proof"),
                "iso_14001_status": retrieval_hints.get("iso_14001_status"),
                "iso_14001_proof": retrieval_hints.get("iso_14001_proof"),
                "iso_45001_status": retrieval_hints.get("iso_45001_status"),
                "iso_45001_proof": retrieval_hints.get("iso_45001_proof"),
                "iso_9001_status": retrieval_hints.get("iso_9001_status"),
                "iso_9001_proof": retrieval_hints.get("iso_9001_proof"),
                "iso_26000_status": retrieval_hints.get("iso_26000_status"),
                "iso_26000_proof": retrieval_hints.get("iso_26000_proof"),
                "iso_37001_status": retrieval_hints.get("iso_37001_status"),
                "iso_37001_proof": retrieval_hints.get("iso_37001_proof"),
                "iso_20400_status": retrieval_hints.get("iso_20400_status"),
                "iso_20400_proof": retrieval_hints.get("iso_20400_proof"),
                "iso_50001_status": retrieval_hints.get("iso_50001_status"),
                "iso_50001_proof": retrieval_hints.get("iso_50001_proof"),
                "topic": None,
                "relevance_reason": None,
                "supporting_passage": None,
                "confidence": None,
            })

    # ── Zero-evidence fallback ────────────────────────────────────────────────
    # Suppliers with no processable source_url never entered the loop above.
    # Add a placeholder row so they flow through to the scorer and receive
    # a zero-score output rather than silently disappearing.
    processed_suppliers = {row["supplier_name"] for row in all_findings}
    for _, sup_row in all_suppliers.iterrows():
        sup_name = sup_row["supplier_name"]
        if sup_name not in processed_suppliers:
            print(f"  [!] No URLs to process for {sup_name} — adding zero-evidence placeholder.")
            all_findings.append({
                "supplier_name":          sup_name,
                "supplier_url":           sup_row["supplier_url"],
                "source_url":             None,
                "document_type":          None,
                "is_relevant":            False,
                "primary_category":       "Other_Relevant_CSDDD",
                "short_summary":          "No relevant sources found for this supplier.",
                "retrieval_issues":       "No source URLs passed from retrieval stage.",
                "processing_agent_notes": "Zero-evidence fallback — supplier will receive zero scores.",
                "agent_role":             "processing_agent",
                "topic":                  None,
                "relevance_reason":       None,
                "supporting_passage":     None,
                "confidence":             None,
            })

    out_df = pd.DataFrame(all_findings)
    input_stem = Path(input_file).stem
    output_file = Path(input_file).parent / f"{input_stem}_processing_agent_extracted.xlsx"

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        out_df.to_excel(writer, sheet_name="Processing_Agent_Output", index=False)

    print(f"\nDone! Saved processing-agent findings to: {output_file}")


if __name__ == "__main__":
    print("Processing Agent for Supplier Sustainability Disclosure Assessment")
    print("Supported input: .csv, .xlsx")
    print("Required columns: supplier_name, supplier_url, source_url\n")

    input_file = input("Enter input file path (e.g., the output from crawler_agent): ").strip()
    run_reader_batch(input_file=input_file)