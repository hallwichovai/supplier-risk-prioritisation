"""
Supplier_scoring.py

Baseline model for CSDDD supplier risk prioritisation (thesis section 3.3).
Scores all 202 suppliers using internal ESG survey data and contextual risk factors.

Formula:
    composite = esg_tier + economic_dependency + country_risk + industry_risk + coc_risk + size_risk

    esg_tier            : 1-4  (survey performance tier; non-responders imputed)
    economic_dependency : 1-4  (average of spend tier and order tier)
    country_risk        : 1-3  (CPI 2025 + WGI 2024 + ITUC GRI 2025 composite)
    industry_risk       : 1-3  (manufacturer / other / distributor)
    coc_risk            : 0-1  (1 if supplier has not signed or status unknown; 0 if signed)
    size_risk           : 1-3  (small / medium / large)

Priority tiers (composite range 5-18):
    high   >= 15
    medium  11-14
    low    <= 10
"""

import pandas as pd
import numpy as np
from pathlib import Path


DATASET_PATH      = Path("working_dataset.xlsx")
COUNTRY_RISK_PATH = Path("country_risk.xlsx")
OUTPUT_PATH       = Path("supplier_risk_scores.xlsx")

MIN_CELL_SIZE = 3

TIER_2025_MAP = {
    "Leadership":                  1,
    "Progressive":                 2,
    "Compliance":                  3,
    "Remediation":                 4,
    "Minimum requirements failure": 4,
}

SPEND_TIER_MAP = {"Tier 1": 1, "Tier 2": 2, "Tier 3": 3, "Tier 4": 4}
ORDER_TIER_MAP = {"Tier 1": 1, "Tier 2": 2, "Tier 3": 3, "Tier 4": 4}

INDUSTRY_RISK_MAP = {
    "wholesaler":   1,
    "other":        2,
    "manufacturer": 3,
}

COUNTRY_RISK_LEVEL_MAP = {"Low": 1, "Medium": 2, "High": 3}


def assign_priority_tier(score):
    if pd.isna(score):
        return None
    if score < 11:
        return "low"
    elif score < 15:
        return "medium"
    else:
        return "high"


def load_country_risk(path):
    df = pd.read_excel(path)
    df = df.rename(columns={df.columns[-1]: "risk_level"})
    df["country_risk_score"] = df["risk_level"].map(COUNTRY_RISK_LEVEL_MAP)
    df = df.rename(columns={
        "CPI 2025":                    "cpi_2025",
        "WGI - Rule of Law":           "wgi_rule_of_law",
        "WGI - Control of Corruption": "wgi_control_of_corruption",
        "ITUC GRI":                    "ituc_gri",
        "ITUC Converted":              "ituc_converted",
        "Total":                       "country_risk_composite",
    })
    return df[["Country", "cpi_2025", "wgi_rule_of_law", "wgi_control_of_corruption",
               "ituc_gri", "ituc_converted", "country_risk_composite",
               "risk_level", "country_risk_score"]]


def impute_esg_tier(df, min_cell_size=MIN_CELL_SIZE):
    """
    Impute esg_tier_numeric for non-responders using a three-level hierarchy:
      1. Country-industry cell mean (requires >= min_cell_size observed suppliers)
      2. Country mean
      3. Dataset mean
    """
    df = df.copy()
    responders = df[df["esg_tier_numeric"].notna()]

    cell_means = (
        responders.groupby(["hq_country", "industry"])["esg_tier_numeric"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "cell_mean", "count": "cell_n"})
    )
    country_means = (
        responders.groupby("hq_country")["esg_tier_numeric"]
        .mean()
        .reset_index()
        .rename(columns={"esg_tier_numeric": "country_mean"})
    )
    dataset_mean = responders["esg_tier_numeric"].mean()

    df = df.merge(cell_means, on=["hq_country", "industry"], how="left")
    df = df.merge(country_means, on="hq_country", how="left")

    imputed_values, imputation_methods = [], []
    for _, row in df.iterrows():
        if pd.notna(row["esg_tier_numeric"]):
            imputed_values.append(row["esg_tier_numeric"])
            imputation_methods.append("observed")
        elif pd.notna(row["cell_mean"]) and row["cell_n"] >= min_cell_size:
            imputed_values.append(round(row["cell_mean"], 2))
            imputation_methods.append("imputed_country_industry_cell")
        elif pd.notna(row["country_mean"]):
            imputed_values.append(round(row["country_mean"], 2))
            imputation_methods.append("imputed_country_average")
        else:
            imputed_values.append(round(dataset_mean, 2))
            imputation_methods.append("imputed_dataset_average")

    df["esg_tier_final"] = imputed_values
    df["imputation_method"] = imputation_methods
    return df.drop(columns=["cell_mean", "cell_n", "country_mean"])


def main():
    print("Loading data...")
    df = pd.read_excel(DATASET_PATH)
    country_risk = load_country_risk(COUNTRY_RISK_PATH)

    df["esg_tier_numeric"] = df["tier_2025"].map(TIER_2025_MAP)
    df = impute_esg_tier(df)

    df["spend_tier_numeric"] = df["spend_tier"].map(SPEND_TIER_MAP)
    df["order_tier_numeric"] = df["order_tier"].map(ORDER_TIER_MAP)
    df["economic_dependency"] = (df["spend_tier_numeric"] + df["order_tier_numeric"]) / 2

    # CoC risk: 1 if not signed or unknown, 0 if signed
    df["coc_risk"] = df["coc_signed"].apply(lambda x: 0 if x == 1 else 1)

    # Size risk: default to Medium (2) if missing
    df["size_risk"] = df["size"].astype(int)
    df = df.merge(
        country_risk[["Country", "cpi_2025", "wgi_rule_of_law", "wgi_control_of_corruption",
                      "ituc_gri", "ituc_converted", "country_risk_composite",
                      "risk_level", "country_risk_score"]],
        left_on="hq_country", right_on="Country", how="left"
    ).drop(columns=["Country"])

    df["industry_risk_score"] = df["industry"].map(INDUSTRY_RISK_MAP)

    df["composite_score"] = (
        df["esg_tier_final"]
        + df["economic_dependency"]
        + df["country_risk_score"]
        + df["industry_risk_score"]
        + df["coc_risk"]
        + df["size_risk"]
    )

    df["priority_tier"] = df["composite_score"].apply(assign_priority_tier)

    output_cols = [
        "supplier_name", "supplier_type", "hq_country", "industry", "size",
        "survey_status_2025", "score_2025", "tier_2025",
        "esg_tier_numeric", "esg_tier_final", "imputation_method",
        "spend_tier", "spend_tier_numeric",
        "order_tier", "order_tier_numeric",
        "economic_dependency",
        "coc_signed", "coc_risk",
        "size_risk",
        "risk_level", "country_risk_score",
        "cpi_2025", "wgi_rule_of_law", "wgi_control_of_corruption",
        "ituc_gri", "ituc_converted", "country_risk_composite",
        "industry_risk_score",
        "composite_score", "priority_tier",
    ]

    result = df[output_cols].copy()
    result.to_excel(OUTPUT_PATH, index=False)

    print(f"\nScored {len(result)} suppliers")
    print(f"  Observed: {(result['imputation_method'] == 'observed').sum()}")
    print(f"  Imputed:  {(result['imputation_method'] != 'observed').sum()}")
    print(f"\nComposite score — min: {result['composite_score'].min():.1f}, "
          f"max: {result['composite_score'].max():.1f}, "
          f"mean: {result['composite_score'].mean():.1f}")
    print(f"\nPriority tier distribution:")
    print(result["priority_tier"].value_counts().to_string())
    print(f"\nOutput saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()