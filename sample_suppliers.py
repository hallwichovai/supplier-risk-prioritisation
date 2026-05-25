"""
sample_suppliers.py

Draws a stratified random sample of 30 suppliers from the full dataset,
stratified by priority tier to ensure all three tiers are represented
in the model comparison (thesis section 3.5).

Allocation:
    High:   all 8 (entire tier included)
    Medium: 19    (proportional to tier size)
    Low:    3     (proportional to tier size)
    Total:  30

Usage:
    python sample_suppliers.py \
        --baseline supplier_risk_scores.xlsx \
        --input working_dataset.xlsx \
        --output eval_sample_30.xlsx
"""

import argparse
import math
import pandas as pd

RANDOM_SEED = 42
SAMPLE_SIZE = 30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, help="Full baseline scores file (supplier_risk_scores.xlsx)")
    parser.add_argument("--input",    required=True, help="Full supplier dataset with URLs and metadata")
    parser.add_argument("--output",   default="eval_sample_30.xlsx")
    args = parser.parse_args()

    baseline = pd.read_excel(args.baseline)
    supplier_input = pd.read_excel(args.input)

    print(f"Loaded {len(baseline)} suppliers from baseline.")
    print(f"\nPriority tier distribution:")
    print(baseline["priority_tier"].value_counts().to_string())

    high   = baseline[baseline["priority_tier"] == "high"]
    medium = baseline[baseline["priority_tier"] == "medium"]
    low    = baseline[baseline["priority_tier"] == "low"]

    # Include all High priority suppliers, split remaining proportionally
    n_high     = len(high)
    remaining  = SAMPLE_SIZE - n_high
    total_rest = len(medium) + len(low)
    n_medium   = math.ceil((len(medium) / total_rest) * remaining)
    n_low      = remaining - n_medium

    print(f"\nSampling:")
    print(f"  High:   {n_high} (all)")
    print(f"  Medium: {n_medium}")
    print(f"  Low:    {n_low}")

    sampled_names = pd.concat([
        high,
        medium.sample(n=n_medium, random_state=RANDOM_SEED),
        low.sample(n=min(n_low, len(low)), random_state=RANDOM_SEED),
    ])["supplier_name"]

    result = supplier_input[supplier_input["supplier_name"].isin(sampled_names)]

    missing = set(sampled_names) - set(result["supplier_name"])
    if missing:
        print(f"\n  [!] {len(missing)} sampled suppliers not found in input file:")
        for name in sorted(missing):
            print(f"      {name}")

    result = result.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    result.to_excel(args.output, index=False)

    print(f"\nSample (n={len(result)}) — Priority tier distribution:")
    merged = result.merge(baseline[["supplier_name", "priority_tier"]], on="supplier_name", how="left")
    print(merged["priority_tier"].value_counts().to_string())

    print(f"\nSample — Country distribution:")
    print(result["hq_country"].value_counts().to_string())

    print(f"\nSaved {len(result)} suppliers to {args.output}")
    print(f"Random seed: {RANDOM_SEED} — document in thesis section 3.5")


if __name__ == "__main__":
    main()