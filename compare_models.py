"""
compare_models.py

Compares the baseline model (Supplier_scoring.py) against the AI framework
(composite_scoring.py) and produces the full set of comparative results
needed for thesis sections 4.2 and 4.3.

Outputs (written to comparison_results/):
    comparison_report.xlsx  — Excel workbook with all comparison tables
    comparison_summary.txt  — narrative-ready numbers for Chapter 4

Usage:
    python compare_models.py \
        --baseline supplier_risk_scores.xlsx \
        --ai eval_sample_30_retrieval_agent_results_prioritisation_scores.xlsx
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_baseline(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Baseline file not found: {path}")
    df = pd.read_excel(p)

    # Handle both old capitalised and new lowercase column names
    if "Composite_Score" in df.columns and "composite_score" not in df.columns:
        df = df.rename(columns={"Composite_Score": "composite_score", "Priority_Tier": "priority_tier"})

    required = {"composite_score", "priority_tier"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Baseline file missing columns: {missing}. Check this is output from Supplier_scoring.py.")

    if "supplier_name" not in df.columns:
        for alt in ["Supplier_Name", "Supplier"]:
            if alt in df.columns:
                df = df.rename(columns={alt: "supplier_name"})
                break
        else:
            df["supplier_name"] = df.index.astype(str)

    return df


def load_ai(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"AI framework file not found: {path}")
    try:
        df = pd.read_excel(p, sheet_name="Prioritisation_Scores")
    except Exception:
        df = pd.read_excel(p)

    required = {"supplier_name", "composite_score", "priority_tier"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"AI framework file missing columns: {missing}. Check this is output from composite_scoring.py.")
    return df


def normalise_tier(tier: str) -> str:
    t = str(tier).strip().lower()
    if "high" in t:
        return "High"
    elif "medium" in t or "med" in t:
        return "Medium"
    elif "low" in t:
        return "Low"
    return "Unknown"


def ai_score_distribution(ai: pd.DataFrame):
    tiers = ["high", "medium", "low"]
    tier_labels = {"high": "High", "medium": "Medium", "low": "Low"}
    n = len(ai)
    rows = []

    for tier in tiers:
        subset = ai[ai["priority_tier"] == tier]
        count = len(subset)
        pct = count / n * 100 if n > 0 else 0
        score_min = subset["composite_score"].min() if count > 0 else None
        score_max = subset["composite_score"].max() if count > 0 else None
        rows.append({
            "Priority Tier": tier_labels[tier],
            "Score Range (observed)": f"{score_min:.1f}-{score_max:.1f}" if count > 0 else "-",
            "n": count,
            "%": round(pct, 1),
        })

    rows.append({
        "Priority Tier": "Total",
        "Score Range (observed)": f"{ai['composite_score'].min():.1f}-{ai['composite_score'].max():.1f}",
        "n": n,
        "%": 100.0,
    })

    summary = pd.DataFrame({
        "Metric": ["Min", "Max", "Mean", "Median", "Std dev"],
        "Value": [
            round(ai["composite_score"].min(), 2),
            round(ai["composite_score"].max(), 2),
            round(ai["composite_score"].mean(), 2),
            round(ai["composite_score"].median(), 2),
            round(ai["composite_score"].std(), 2),
        ],
    })

    return pd.DataFrame(rows), summary


def ai_tier_by_industry_country(ai: pd.DataFrame) -> pd.DataFrame:
    rows = []

    if "industry" in ai.columns:
        rows.append({"Group": "Industry", "Category": "", "High": "", "Medium": "", "Low": "", "Total": ""})
        for industry in ["manufacturer", "wholesaler", "other"]:
            subset = ai[ai["industry"].str.lower().str.strip() == industry]
            if len(subset) == 0:
                continue
            rows.append({
                "Group": "", "Category": industry.capitalize(),
                "High":   (subset["priority_tier"] == "high").sum(),
                "Medium": (subset["priority_tier"] == "medium").sum(),
                "Low":    (subset["priority_tier"] == "low").sum(),
                "Total":  len(subset),
            })

    if "geo_risk_score" in ai.columns:
        rows.append({"Group": "Country risk", "Category": "", "High": "", "Medium": "", "Low": "", "Total": ""})
        risk_labels = {1: "Low", 2: "Medium", 3: "High"}
        for score in [3, 2, 1]:
            subset = ai[ai["geo_risk_score"] == score]
            if len(subset) == 0:
                continue
            rows.append({
                "Group": "", "Category": risk_labels[score],
                "High":   (subset["priority_tier"] == "high").sum(),
                "Medium": (subset["priority_tier"] == "medium").sum(),
                "Low":    (subset["priority_tier"] == "low").sum(),
                "Total":  len(subset),
            })

    return pd.DataFrame(rows)


def ai_imputation_summary(ai: pd.DataFrame) -> pd.DataFrame:
    if "imputation_flag" not in ai.columns:
        return pd.DataFrame({"Note": ["imputation_flag column not found in AI output."]})

    n = len(ai)
    imputed = int(ai["imputation_flag"].fillna(False).sum())
    observed = n - imputed

    rows = [
        {"Category": "Total suppliers", "n": n, "%": 100.0},
        {"Category": "Scored (footprint found)", "n": observed, "%": round(observed / n * 100, 1)},
        {"Category": "Imputed (no footprint)", "n": imputed, "%": round(imputed / n * 100, 1)},
    ]

    if "imputation_method" in ai.columns and imputed > 0:
        method_counts = (
            ai[ai["imputation_flag"] == True]["imputation_method"]
            .str.extract(r'^(\w+)')[0]
            .value_counts()
        )
        for method, count in method_counts.items():
            rows.append({
                "Category": f"  - {method} imputation",
                "n": count,
                "%": round(count / n * 100, 1),
            })

    return pd.DataFrame(rows)


def build_tier_agreement_matrix(merged: pd.DataFrame) -> pd.DataFrame:
    tiers = ["High", "Medium", "Low"]
    matrix = pd.DataFrame(0, index=tiers, columns=tiers)
    matrix.index.name = "Baseline \\ AI"

    for _, row in merged.iterrows():
        b = row.get("baseline_tier_norm")
        a = row.get("ai_tier_norm")
        if b in tiers and a in tiers:
            matrix.loc[b, a] += 1

    matrix["Total (baseline)"] = matrix[tiers].sum(axis=1)
    totals_row = matrix.sum(axis=0)
    totals_row.name = "Total (AI)"
    return pd.concat([matrix, totals_row.to_frame().T])


def build_reclassified(merged: pd.DataFrame) -> pd.DataFrame:
    diff = merged[merged["baseline_tier_norm"] != merged["ai_tier_norm"]].copy()

    tier_order = {"High": 3, "Medium": 2, "Low": 1}
    diff["baseline_numeric"] = diff["baseline_tier_norm"].map(tier_order)
    diff["ai_numeric"] = diff["ai_tier_norm"].map(tier_order)
    diff["reclassification_direction"] = diff.apply(
        lambda r: "Upgraded to higher priority" if r["ai_numeric"] > r["baseline_numeric"]
        else "Downgraded to lower priority",
        axis=1,
    )

    output_cols = [
        "supplier_name", "baseline_tier_norm", "ai_tier_norm",
        "reclassification_direction",
        "composite_score_base", "composite_score_ai",
        "industry", "hq_country", "geo_risk_score",
        "disclosure_score_out_of_12", "critical_gap_flag", "imputation_flag",
    ]
    output_cols = [c for c in output_cols if c in diff.columns]

    sort_col = "composite_score_ai" if "composite_score_ai" in diff.columns else "composite_score"
    return (
        diff[output_cols]
        .sort_values(["reclassification_direction", sort_col], ascending=[True, False])
        .reset_index(drop=True)
    )


def build_score_correlation(merged: pd.DataFrame) -> pd.DataFrame:
    score_base = "composite_score_base" if "composite_score_base" in merged.columns else "composite_score"
    score_ai = "composite_score_ai" if "composite_score_ai" in merged.columns else "composite_score"

    cols = ["supplier_name", score_base, score_ai]
    for extra in ["industry", "hq_country"]:
        if extra in merged.columns:
            cols.append(extra)
    cols += ["baseline_tier_norm", "ai_tier_norm"]

    out = merged[[c for c in cols if c in merged.columns]].copy()
    out = out.rename(columns={
        score_base: "baseline_composite",
        score_ai: "ai_composite",
        "baseline_tier_norm": "baseline_tier",
        "ai_tier_norm": "ai_tier",
    })

    if "baseline_composite" in out.columns and "ai_composite" in out.columns:
        out["score_difference"] = (out["ai_composite"] - out["baseline_composite"]).round(2)

    return out.sort_values("score_difference", ascending=False) if "score_difference" in out.columns else out


def build_component_comparison(merged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in merged.iterrows():
        entry = {"supplier_name": row.get("supplier_name", "")}

        # Geo risk
        geo_base = "country_risk_score" if "country_risk_score" in row.index else "Country_Risk_Score"
        if "geo_risk_score" in row.index and geo_base in row.index:
            entry["geo_risk_ai"] = row.get("geo_risk_score")
            entry["geo_risk_baseline"] = row.get(geo_base)
            entry["geo_risk_match"] = entry["geo_risk_ai"] == entry["geo_risk_baseline"]

        # Industry risk
        ind_ai = "industry_risk_score_ai" if "industry_risk_score_ai" in row.index else "industry_risk_score"
        ind_base = "industry_risk_score_base" if "industry_risk_score_base" in row.index else "Industry_Risk_Score"
        if ind_ai in row.index:
            entry["industry_risk_ai"] = row.get(ind_ai)
            entry["industry_risk_baseline"] = row.get(ind_base)
            entry["industry_risk_match"] = entry["industry_risk_ai"] == entry["industry_risk_baseline"]

        # Disclosure vs ESG input
        if "disclosure_score_out_of_12" in row.index:
            entry["ai_disclosure_score"] = row.get("disclosure_score_out_of_12")
        esg_col = "esg_tier_final" if "esg_tier_final" in row.index else "ESG_Tier_Final"
        if esg_col in row.index:
            entry["baseline_esg_tier"] = row.get(esg_col)

        rows.append(entry)

    return pd.DataFrame(rows)


def build_narrative_summary(ai, merged, dist_df, score_summary, reclassified, matrix, n_baseline, n_ai, n_matched):
    def fmt(x):
        if isinstance(x, float):
            return f"{x:.1f}".replace(".", ",")
        return str(x)

    def pct(n, total):
        return fmt(n / total * 100) if total > 0 else "0,0"

    n = len(ai)
    agree = disagree = upgraded = downgraded = 0
    if "baseline_tier_norm" in merged.columns and "ai_tier_norm" in merged.columns:
        agree = int((merged["baseline_tier_norm"] == merged["ai_tier_norm"]).sum())
        disagree = n_matched - agree
        upgraded = len(reclassified[reclassified.get("reclassification_direction", pd.Series()).str.contains("Upgraded", na=False)])
        downgraded = len(reclassified[reclassified.get("reclassification_direction", pd.Series()).str.contains("Downgraded", na=False)])

    imputed = int(ai.get("imputation_flag", pd.Series(False)).fillna(False).sum())

    lines = [
        "=" * 70,
        "  CHAPTER 4 COMPARISON SUMMARY",
        f"  AI framework: {n_ai} suppliers | Baseline: {n_baseline} suppliers | Matched: {n_matched}",
        "=" * 70,
        "",
        "4.2  AI FRAMEWORK RESULTS",
        "",
        "Composite Score Distribution:",
        f"  Range:  {fmt(ai['composite_score'].min())} - {fmt(ai['composite_score'].max())}",
        f"  Mean:   {fmt(ai['composite_score'].mean())}",
        f"  Median: {fmt(ai['composite_score'].median())}",
        f"  Std:    {fmt(ai['composite_score'].std())}",
        "",
        "Priority Tier Distribution:",
    ]

    for _, row in dist_df[dist_df["Priority Tier"] != "Total"].iterrows():
        lines.append(f"  {row['Priority Tier']:<10}: {row['n']:>4}  ({pct(row['n'], n)}%)")

    lines += [
        "",
        "Imputation:",
        f"  Scored (footprint found): {n - imputed}  ({pct(n - imputed, n)}%)",
        f"  Imputed (no footprint):   {imputed}  ({pct(imputed, n)}%)",
        "",
        "4.3  COMPARATIVE ANALYSIS",
        "",
        f"Suppliers matched: {n_matched}",
        f"  Agreement (same tier):   {agree}  ({pct(agree, n_matched)}%)",
        f"  Disagreement:            {disagree}  ({pct(disagree, n_matched)}%)",
        f"    Upgraded by AI:        {upgraded}",
        f"    Downgraded by AI:      {downgraded}",
        "",
    ]

    if "score_difference" in merged.columns:
        diff = merged["score_difference"].dropna()
        lines += [
            "Score difference (AI - Baseline):",
            f"  Mean:   {fmt(diff.mean())}",
            f"  Median: {fmt(diff.median())}",
            f"  Min:    {fmt(diff.min())}",
            f"  Max:    {fmt(diff.max())}",
            "",
        ]

    tiers_short = ["High", "Medium", "Low"]
    lines.append("Tier Agreement Matrix (row = baseline, col = AI):")
    try:
        sub = matrix.loc[tiers_short, tiers_short]
        lines.append(f"  {'':12}" + "".join(f"{t:>10}" for t in tiers_short))
        for tier in tiers_short:
            lines.append(f"  {tier:<12}" + "".join(f"{sub.loc[tier, t]:>10}" for t in tiers_short))
    except Exception:
        lines.append("  (matrix could not be formatted - check Excel output)")

    lines += [
        "",
        "Note: Both models use the same composite range (6-19) and thresholds.",
        "Tier-level comparison is the primary analytical unit.",
        "=" * 70,
    ]

    return "\n".join(lines)


def run_comparison(baseline_file: str, ai_file: str, output_dir: str = "comparison_results"):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("\nLoading baseline model output...")
    baseline = load_baseline(baseline_file)
    print(f"  {len(baseline)} suppliers loaded.")

    print("Loading AI framework output...")
    ai = load_ai(ai_file)
    print(f"  {len(ai)} suppliers loaded.")

    dist_df, score_summary = ai_score_distribution(ai)
    tier_table = ai_tier_by_industry_country(ai)
    imputation_summary = ai_imputation_summary(ai)

    merged = baseline.merge(ai, on="supplier_name", how="inner", suffixes=("_base", "_ai"))
    n_matched = len(merged)
    print(f"\n  {n_matched} suppliers matched for comparison.")

    if n_matched == 0:
        print("\n  [!] No suppliers matched. Check supplier_name values are consistent between files.")
        return

    baseline_tier_col = "priority_tier_base" if "priority_tier_base" in merged.columns else "priority_tier"
    ai_tier_col = "priority_tier_ai" if "priority_tier_ai" in merged.columns else "priority_tier"
    merged["baseline_tier_norm"] = merged[baseline_tier_col].apply(normalise_tier)
    merged["ai_tier_norm"] = merged[ai_tier_col].apply(normalise_tier)

    if "composite_score_base" in merged.columns and "composite_score_ai" in merged.columns:
        merged["score_difference"] = (merged["composite_score_ai"] - merged["composite_score_base"]).round(2)

    matrix = build_tier_agreement_matrix(merged)
    reclassified = build_reclassified(merged)
    score_corr = build_score_correlation(merged)
    comp_compare = build_component_comparison(merged)

    agree = int((merged["baseline_tier_norm"] == merged["ai_tier_norm"]).sum())
    n_upgrade = len(reclassified[reclassified.get("reclassification_direction", pd.Series()).str.contains("Upgraded", na=False)])
    n_downgrade = len(reclassified[reclassified.get("reclassification_direction", pd.Series()).str.contains("Downgraded", na=False)])

    print(f"\nTier Agreement")
    print(f"  Agreement:  {agree} / {n_matched}  ({agree/n_matched*100:.1f}%)")
    print(f"  Upgraded:   {n_upgrade}")
    print(f"  Downgraded: {n_downgrade}")

    report_path = output_path / "comparison_report.xlsx"
    with pd.ExcelWriter(report_path, engine="openpyxl") as writer:
        dist_df.to_excel(writer, sheet_name="AI_Score_Distribution", index=False)
        score_summary.to_excel(writer, sheet_name="AI_Score_Distribution", startrow=len(dist_df) + 2, index=False)
        tier_table.to_excel(writer, sheet_name="AI_Tier_by_Industry_Country", index=False)
        imputation_summary.to_excel(writer, sheet_name="AI_Imputation_Summary", index=False)
        matrix.to_excel(writer, sheet_name="Tier_Agreement_Matrix")
        reclassified.to_excel(writer, sheet_name="Reclassified_Suppliers", index=False)
        score_corr.to_excel(writer, sheet_name="Score_Correlation", index=False)
        comp_compare.to_excel(writer, sheet_name="Component_Comparison", index=False)

    print(f"\nReport saved to: {report_path}")

    summary_text = build_narrative_summary(
        ai=ai, merged=merged, dist_df=dist_df, score_summary=score_summary,
        reclassified=reclassified, matrix=matrix,
        n_baseline=len(baseline), n_ai=len(ai), n_matched=n_matched,
    )
    summary_path = output_path / "comparison_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(f"Summary saved to: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare baseline and AI framework supplier prioritisation outputs.")
    parser.add_argument("--baseline", required=True, help="Path to supplier_risk_scores.xlsx.")
    parser.add_argument("--ai", required=True, help="Path to prioritisation_scores.xlsx.")
    parser.add_argument("--output-dir", default="comparison_results", help="Output directory. Default: comparison_results/")
    args = parser.parse_args()
    run_comparison(args.baseline, args.ai, args.output_dir)


if __name__ == "__main__":
    main()