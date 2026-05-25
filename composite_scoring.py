"""
composite_scoring.py

Combines disclosure scores from scorer_agent.py with contextual risk factors
to produce a final composite priority score for each supplier (thesis section 3.3.3).

Formula:
    composite = disclosure_score_normalized + economic_dependency + geo_risk + industry_risk + coc_risk + size_risk

    disclosure_score_normalized : 2-4  (raw 0-12 inverted to risk scale; no evidence = high risk)
    economic_dependency         : 1-4  (average of spend tier and order tier)
    geo_risk                    : 1-3  (CPI 2025 + WGI 2024 + ITUC GRI 2025 composite)
    industry_risk               : 1-3  (manufacturer / other / distributor)
    coc_risk                    : 0-1  (1 if supplier has not signed or status unknown; 0 if signed)
    size_risk                   : 1-3  (small / medium / large)

Priority tiers (composite range 6-18):
    high   >= 15
    medium  11-14
    low    <= 10

Usage:
    python composite_scoring.py \
        --scores  suppliers_evaluation_agent_scores.xlsx \
        --suppliers suppliers_input.xlsx \
        [--retrieval suppliers_retrieval_agent_results.xlsx]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# Country risk scores derived from a three-indicator composite:
# CPI 2025 (Transparency International), WGI 2024 Rule of Law + Control of
# Corruption percentile ranks (World Bank), and ITUC Global Rights Index 2025
# (converted: 1->100, 2->75, 3->50, 4->25, 5->0). All normalised to 0-100
# and averaged. Thresholds: >=60 Low, 40-59 Medium, <40 High.
COUNTRY_RISK: dict[str, int] = {
    # Low risk (1) — composite >= 60
    "AU": 1, "Australia":      1,
    "AT": 1, "Austria":        1,  # 83.2
    "BE": 1, "Belgium":        1,  # 65.8
    "CA": 1, "Canada":         1,  # 68.8
    "CZ": 1, "Czech Republic": 1,  # 68.6
    "DK": 1, "Denmark":        1,  # 93.9
    "EE": 1, "Estonia":        1,  # 77.7
    "FI": 1, "Finland":        1,  # 85.1
    "FR": 1, "France":         1,  # 71.4
    "DE": 1, "Germany":        1,  # 87.1
    "IS": 1, "Iceland":        1,
    "IE": 1, "Ireland":        1,
    "IT": 1, "Italy":          1,  # 63.8
    "JP": 1, "Japan":          1,  # 75.1
    "LV": 1, "Latvia":         1,
    "LT": 1, "Lithuania":      1,
    "LU": 1, "Luxembourg":     1,
    "NL": 1, "Netherlands":    1,  # 79.8
    "NZ": 1, "New Zealand":    1,
    "NO": 1, "Norway":         1,  # 90.0
    "PT": 1, "Portugal":       1,
    "SG": 1, "Singapore":      1,  # 81.2
    "SI": 1, "Slovenia":       1,
    "KR": 1, "South Korea":    1,
    "SE": 1, "Sweden":         1,  # 89.1
    "CH": 1, "Switzerland":    1,  # 72.6
    "TW": 1, "Taiwan":         1,  # 73.2

    # Medium risk (2) — composite 40-59
    "BR": 2, "Brazil":              2,
    "BG": 2, "Bulgaria":            2,
    "CL": 2, "Chile":               2,
    "CR": 2, "Costa Rica":          2,
    "HR": 2, "Croatia":             2,
    "GR": 2, "Greece":              2,
    "HK": 2, "Hong Kong":           2,  # 50.8
    "HU": 2, "Hungary":             2,
    "MY": 2, "Malaysia":            2,
    "MX": 2, "Mexico":              2,
    "MA": 2, "Morocco":             2,
    "PL": 2, "Poland":              2,  # 56.1
    "RO": 2, "Romania":             2,  # 50.3
    "SK": 2, "Slovakia":            2,
    "ZA": 2, "South Africa":        2,
    "ES": 2, "Spain":               2,
    "TR": 2, "Turkey":              2,
    "AE": 2, "UAE":                 2, "United Arab Emirates": 2,
    "GB": 2, "United Kingdom":      2, "UK": 2,   # 57.9
    "US": 2, "United States":       2, "USA": 2,  # 53.6

    # High risk (3) — composite < 40
    "BD": 3, "Bangladesh": 3,
    "KH": 3, "Cambodia":   3,
    "CN": 3, "China":      3,  # 30.4 — ITUC rating 5 (severe labour rights violations)
    "EG": 3, "Egypt":      3,
    "ET": 3, "Ethiopia":   3,
    "IN": 3, "India":      3,  # 29.4
    "ID": 3, "Indonesia":  3,
    "MM": 3, "Myanmar":    3,
    "NG": 3, "Nigeria":    3,
    "PK": 3, "Pakistan":   3,
    "RU": 3, "Russia":     3,
    "TH": 3, "Thailand":   3,  # 26.1 — ITUC rating 5
    "UA": 3, "Ukraine":    3,
    "VN": 3, "Vietnam":    3,
    "ZW": 3, "Zimbabwe":   3,
}

DEFAULT_GEO_RISK = 2  # falls back to medium when country not in table

INDUSTRY_RISK: dict[str, int] = {
    "manufacturer": 3,  # labour-intensive, highest environmental exposure
    "other":        2,  # services and subcontracting
    "wholesaler":   1,  # distributor — distribution only, limited direct production risk
}

DEFAULT_INDUSTRY_RISK = 2

def assign_priority_tier(score: float) -> str:
    # Thresholds based on theoretical thirds of the 5-16 range (thesis section 3.4.2)
    if score >= 15:
        return "high"
    elif score >= 11:
        return "medium"
    else:
        return "low"


def parse_tier_number(value) -> float | None:
    """Parse tier values like 'Tier 1', '2', or 1.0 into a float."""
    if pd.isna(value):
        return None
    s = str(value).strip().lower().replace("tier", "").strip()
    try:
        n = float(s)
        if 1 <= n <= 4:
            return n
    except ValueError:
        pass
    return None


def impute_disclosure_scores(
    df: pd.DataFrame,
    no_footprint_mask: pd.Series,
    min_cell_size: int = 3,
) -> pd.DataFrame:
    """
    Impute disclosure scores for suppliers with no retrievable digital footprint.
    Uses a two-level hierarchy (thesis section 3.2.2):
      1. Country-industry cell mean (requires >= 3 scored suppliers in cell)
      2. Geo risk score as a conservative proxy
    Imputed rows are flagged for manual review.
    """
    df = df.copy()
    df["imputation_flag"] = False
    df["imputation_method"] = ""

    scored_df = df[~no_footprint_mask & df["disclosure_score_out_of_12"].notna()]
    cell_means = scored_df.groupby(["hq_country", "industry"])["disclosure_score_out_of_12"].mean()

    for idx in df[no_footprint_mask].index:
        row = df.loc[idx]
        country = row.get("hq_country", "")
        industry = str(row.get("industry", "")).strip().lower()
        geo_risk = row.get("geo_risk_score", DEFAULT_GEO_RISK)

        cell_key = (country, industry)
        cell_count = len(scored_df[
            (scored_df["hq_country"] == country) & (scored_df["industry"] == industry)
        ])

        if cell_key in cell_means.index and cell_count >= min_cell_size:
            imputed_value = round(cell_means[cell_key], 2)
            method = f"cell_mean ({country}, {industry})"
        else:
            imputed_value = float(geo_risk)
            method = f"geo_risk_proxy (geo_risk={geo_risk})"

        df.at[idx, "disclosure_score_out_of_12"] = imputed_value
        df.at[idx, "imputation_flag"] = True
        df.at[idx, "imputation_method"] = method

    return df


def load_scores(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Scores file not found: {path}")
    df = pd.read_excel(p)
    if "supplier_name" not in df.columns:
        raise ValueError("Scores file must contain a 'supplier_name' column.")
    if "disclosure_score_out_of_12" not in df.columns:
        raise ValueError(
            "Scores file must contain 'disclosure_score_out_of_12'. "
            "Make sure you are using the output from scorer_agent.py."
        )
    return df


def load_supplier_input(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Supplier input file not found: {path}")
    df = pd.read_excel(p)
    if "supplier_name" not in df.columns:
        raise ValueError("Supplier input file must contain a 'supplier_name' column.")
    return df


def load_retrieval_summary(path: str) -> pd.DataFrame | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        print(f"  [!] Retrieval file not found: {path} — falling back to score=0 heuristic.")
        return None
    try:
        return pd.read_excel(p, sheet_name="Summary")
    except Exception:
        try:
            return pd.read_excel(p)
        except Exception as e:
            print(f"  [!] Could not read retrieval file: {e}")
            return None


def identify_no_footprint_suppliers(
    retrieval_df: pd.DataFrame | None,
    suppliers: pd.DataFrame,
    scores: pd.DataFrame,
) -> pd.Index:
    """
    Identify suppliers with no usable digital footprint.
    Falls back to a score=0 heuristic when no retrieval file is provided.
    """
    if retrieval_df is not None and "supplier_name" in retrieval_df.columns:
        no_content = {
            "no_candidates_after_prefilter", "failed",
            "no_relevant_sources", "http_403", "http_404",
        }
        if "inspection_status" in retrieval_df.columns:
            no_fp = retrieval_df[retrieval_df["inspection_status"].isin(no_content)]["supplier_name"].unique()
            return suppliers[suppliers["supplier_name"].isin(no_fp)].index
        if "run_status" in retrieval_df.columns:
            no_fp = retrieval_df[retrieval_df["run_status"] == "failed"]["supplier_name"].unique()
            return suppliers[suppliers["supplier_name"].isin(no_fp)].index

    # Fallback: score=0 with no critical gap flag suggests the pipeline returned nothing
    if "disclosure_score_out_of_12" in suppliers.columns:
        no_fp_mask = (
            (suppliers["disclosure_score_out_of_12"].fillna(0) == 0)
            & (suppliers.get("critical_gap_flag", pd.Series("", index=suppliers.index))
               .fillna("").str.strip() == "")
        )
        return suppliers[no_fp_mask].index

    return pd.Index([])


def run_composite_scoring(
    scores_file: str,
    suppliers_file: str,
    retrieval_file: str = None,
) -> Path:
    print("\nLoading inputs...")
    scores = load_scores(scores_file)
    suppliers = load_supplier_input(suppliers_file)
    retrieval = load_retrieval_summary(retrieval_file) if retrieval_file else None

    # Merge disclosure scores into supplier context
    score_cols = [
        "disclosure_score_out_of_12", "critical_gap_flag",
        "executive_summary", "key_red_flags", "scoring_notes", "validation_notes",
        "human_rights_score", "human_rights_rationale",
        "modern_slavery_score", "modern_slavery_rationale",
        "sustainability_reporting_score", "sustainability_reporting_rationale",
        "supplier_code_of_conduct_score", "supplier_code_of_conduct_rationale",
        "human_rights_audit_trail", "modern_slavery_audit_trail",
        "sustainability_reporting_audit_trail", "supplier_code_of_conduct_audit_trail",
    ]
    available_score_cols = [c for c in score_cols if c in scores.columns]
    merged = suppliers.copy().merge(
        scores[["supplier_name"] + available_score_cols],
        on="supplier_name",
        how="left",
    )

    print(f"  {len(merged)} suppliers loaded.")
    print(f"  {merged['disclosure_score_out_of_12'].notna().sum()} have scored disclosures.")

    # Geo risk
    merged["hq_country"] = merged.get("hq_country", pd.Series("", index=merged.index)).fillna("")
    merged["geo_risk_score"] = merged["hq_country"].map(COUNTRY_RISK).fillna(DEFAULT_GEO_RISK).astype(int)

    unknown = merged[~merged["hq_country"].isin(COUNTRY_RISK) & (merged["hq_country"] != "")]
    if not unknown.empty:
        print(f"\n  [!] {len(unknown)} supplier(s) with unrecognised country — default geo risk applied:")
        for name, country in unknown[["supplier_name", "hq_country"]].values:
            print(f"      {name}: '{country}'")
        print("      Add to COUNTRY_RISK in composite_scoring.py if needed.\n")

    # Industry risk
    merged["industry_clean"] = (
        merged.get("industry", pd.Series("other", index=merged.index))
        .fillna("other").astype(str).str.strip().str.lower()
    )
    merged["industry_risk_score"] = (
        merged["industry_clean"].map(INDUSTRY_RISK).fillna(DEFAULT_INDUSTRY_RISK).astype(int)
    )

    # Economic dependency — average of spend tier and order tier
    spend_col = next(
        (c for c in ["spend_tier", "Spend_Tier_2025", "Spend_Tier", "spend_tier_2025"] if c in merged.columns),
        None
    )
    order_col = next(
        (c for c in ["order_tier", "Order_Tier_2025", "Order_Tier", "order_tier_2025"] if c in merged.columns),
        None
    )

    merged["spend_tier_num"] = merged[spend_col].apply(parse_tier_number) if spend_col else None
    merged["order_tier_num"] = merged[order_col].apply(parse_tier_number) if order_col else None

    if not spend_col:
        print("  [!] No spend tier column found — economic dependency defaults to 1.0")
    if not order_col:
        print("  [!] No order tier column found — economic dependency uses spend tier only")

    merged["economic_dependency"] = merged.apply(
        lambda r: (
            np.mean([x for x in [r["spend_tier_num"], r["order_tier_num"]] if x is not None])
            if any(x is not None for x in [r["spend_tier_num"], r["order_tier_num"]])
            else 1.0
        ),
        axis=1,
    ).round(2)

    # Impute disclosure scores for suppliers with no digital footprint
    no_fp_idx = identify_no_footprint_suppliers(retrieval, merged, scores)
    if len(no_fp_idx) > 0:
        print(f"  {len(no_fp_idx)} supplier(s) identified for disclosure score imputation.")
        merged = impute_disclosure_scores(merged, merged.index.isin(no_fp_idx))
    else:
        merged["imputation_flag"] = False
        merged["imputation_method"] = ""

    merged["disclosure_score_out_of_12"] = merged["disclosure_score_out_of_12"].fillna(0).round(2)

    # Normalize disclosure score to a risk scale (2-4) to align with baseline model direction:
    # score 0 (no evidence) -> 4 (high risk), score 12 (strong evidence) -> 2 (low risk)
    # Compressed to 2-4 rather than 1-4 to reflect the epistemic difference between
    # absent public disclosure and confirmed poor ESG performance.
    merged["disclosure_score_normalized"] = (
        4 - ((merged["disclosure_score_out_of_12"] / 12) * 2)
    ).round(0).clip(2, 4)

    # CoC risk — 1 if not signed or unknown, 0 if signed
    if "coc_signed" in merged.columns:
        merged["coc_risk"] = merged["coc_signed"].apply(lambda x: 0 if x == 1 else 1)
    else:
        print("  [!] coc_signed not found in supplier input — coc_risk defaulting to 1 for all suppliers.")
        merged["coc_risk"] = 1

    # Size risk — defaults to Medium (2) if missing
    if "size" in merged.columns:
        merged["size_risk"] = merged["size"].astype(int)    
    else:
        print("  [!] size not found in supplier input — size_risk defaulting to 2 (medium) for all suppliers.")
        merged["size_risk"] = 2

    # Composite score
    merged["composite_score"] = (
        merged["disclosure_score_normalized"]
        + merged["economic_dependency"]
        + merged["geo_risk_score"]
        + merged["industry_risk_score"]
        + merged["coc_risk"]
        + merged["size_risk"]
    ).round(2)

    merged["priority_tier"] = merged["composite_score"].apply(assign_priority_tier)

    # Summary
    tier_counts = merged["priority_tier"].value_counts()
    n = len(merged)
    print("\nComposite Score Summary")
    print(f"  Range:  {merged['composite_score'].min():.1f} - {merged['composite_score'].max():.1f}")
    print(f"  Mean:   {merged['composite_score'].mean():.2f}")
    print(f"  Median: {merged['composite_score'].median():.2f}")
    print(f"  Std:    {merged['composite_score'].std():.2f}")
    print("\nPriority Tier Distribution")
    for tier in ["high", "medium", "low"]:
        count = tier_counts.get(tier, 0)
        print(f"  {tier:<10}: {count:>4}  ({count / n * 100:.1f}%)")

    imputed_count = merged["imputation_flag"].sum()
    if imputed_count > 0:
        print(f"\n  Imputed suppliers: {imputed_count} (flagged for manual review)")

    # Output
    output_cols = [
        "supplier_name", "supplier_url", "hq_country", "industry",
        "priority_tier", "composite_score",
        "disclosure_score_out_of_12", "disclosure_score_normalized",
        "economic_dependency", "geo_risk_score", "industry_risk_score",
        "coc_signed", "coc_risk",
        "size", "size_risk",
        "spend_tier_num", "order_tier_num",
        "imputation_flag", "imputation_method",
        "critical_gap_flag",
        "human_rights_score", "human_rights_rationale",
        "modern_slavery_score", "modern_slavery_rationale",
        "sustainability_reporting_score", "sustainability_reporting_rationale",
        "supplier_code_of_conduct_score", "supplier_code_of_conduct_rationale",
        "human_rights_audit_trail", "modern_slavery_audit_trail",
        "sustainability_reporting_audit_trail", "supplier_code_of_conduct_audit_trail",
        "executive_summary", "key_red_flags", "scoring_notes", "validation_notes",
    ]
    output_cols = [c for c in dict.fromkeys(output_cols) if c in merged.columns]
    out_df = merged[output_cols].sort_values("composite_score", ascending=False)

    input_stem = Path(scores_file).stem.replace("_evaluation_agent_scores", "")
    output_file = Path(scores_file).parent / f"{input_stem}_prioritisation_scores.xlsx"

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        out_df.to_excel(writer, sheet_name="Prioritisation_Scores", index=False)
        summary_data = {
            "Metric": [
                "Total suppliers", "High priority", "Medium priority", "Low priority",
                "Imputed (no digital footprint)",
                "Score range (min)", "Score range (max)",
                "Mean composite score", "Median composite score",
            ],
            "Value": [
                n,
                tier_counts.get("high", 0),
                tier_counts.get("medium", 0),
                tier_counts.get("low", 0),
                int(imputed_count),
                merged["composite_score"].min(),
                merged["composite_score"].max(),
                round(merged["composite_score"].mean(), 2),
                round(merged["composite_score"].median(), 2),
            ],
        }
        pd.DataFrame(summary_data).to_excel(writer, sheet_name="Summary", index=False)

    print(f"\nOutput saved to: {output_file}")
    return output_file


def main():
    parser = argparse.ArgumentParser(description="Composite scoring and priority tier assignment.")
    parser.add_argument("--scores", required=True, help="Path to evaluation_agent_scores.xlsx.")
    parser.add_argument("--suppliers", required=True, help="Path to the supplier input Excel file.")
    parser.add_argument("--retrieval", default=None, help="Optional: retrieval_agent_results.xlsx.")
    args = parser.parse_args()

    run_composite_scoring(
        scores_file=args.scores,
        suppliers_file=args.suppliers,
        retrieval_file=args.retrieval,
    )


if __name__ == "__main__":
    main()