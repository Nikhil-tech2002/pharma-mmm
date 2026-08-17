"""End-to-end pipeline: simulate -> MMM/ROI -> campaign classification -> HCP segmentation.

Run: python main.py
Then explore interactively: streamlit run dashboard.py
"""
import json
from pathlib import Path

import pandas as pd

from src.campaign_classifier import build_campaign_dataset, plot_roc, train_classifiers
from src.hcp_clustering import build_hcp_summary, cluster_hcps, label_segments, plot_clusters
from src.load_real_data import build_real_hcp_summary, load_raw, real_category_breakdown
from src.mmm_model import aggregate_monthly, compute_roi, fit_mmm, plot_roi
from src.simulate_data import simulate_panel


def main():
    Path("data").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)

    print("=" * 60)
    print("STEP 1: Simulating HCP-month panel data")
    print("=" * 60)
    df = simulate_panel()
    df.to_csv("data/hcp_panel.csv", index=False)
    print(f"{len(df)} rows across {df['hcp_id'].nunique()} HCPs x {df['month'].nunique()} months\n")

    print("=" * 60)
    print("STEP 2: Marketing Mix Model (Ridge, adstock + saturation) -> ROI")
    print("=" * 60)
    agg = aggregate_monthly(df)
    model, transformed, feature_cols, mmm_metrics = fit_mmm(agg)
    roi_df = compute_roi(model, transformed, feature_cols)
    plot_roi(roi_df)
    roi_df.to_csv("outputs/roi_by_channel.csv", index=False)
    print(f"In-sample R2: {mmm_metrics['r2']:.3f} | CV R2: {mmm_metrics['cv_r2_mean']:.3f} (+/- {mmm_metrics['cv_r2_std']:.3f})")
    print(roi_df.to_string(index=False), "\n")

    print("=" * 60)
    print("STEP 3: Campaign hit/miss classification")
    print("=" * 60)
    campaigns = build_campaign_dataset(df)
    clf_model, clf_metrics, (X_test, y_test, y_proba) = train_classifiers(campaigns, model_type="random_forest")
    plot_roc(y_test, y_proba)
    print(f"Campaign rows: {len(campaigns)} | Hit rate: {campaigns['hit'].mean():.1%}")
    print(f"ROC-AUC: {clf_metrics['roc_auc']:.3f}")
    with open("outputs/classifier_metrics.json", "w") as f:
        json.dump({"roc_auc": clf_metrics["roc_auc"], "report": clf_metrics["report"]}, f, indent=2)
    print()

    print("=" * 60)
    print("STEP 4: HCP segmentation (KMeans)")
    print("=" * 60)
    summary = build_hcp_summary(df)
    summary, profile, best_k, scores_df = cluster_hcps(summary)
    labels = label_segments(profile)
    plot_clusters(summary)
    summary.to_csv("outputs/hcp_segments.csv", index=False)
    profile.assign(segment=[labels[i] for i in profile.index]).to_csv("outputs/hcp_cluster_profiles.csv")
    print(f"Chosen k={best_k} via silhouette score")
    print(profile.assign(segment=[labels[i] for i in profile.index]).to_string(), "\n")

    print("=" * 60)
    print("STEP 5: Real CMS Open Payments data (2024 General Payments)")
    print("=" * 60)
    real_raw_path = Path("data/raw_open_payments_sample.csv")
    if real_raw_path.exists():
        real_df = load_raw(str(real_raw_path))
        cat_df = real_category_breakdown(real_df)
        cat_df.to_csv("outputs/real_payment_categories.csv", index=False)
        real_hcp_summary = build_real_hcp_summary(real_df)
        real_hcp_summary.to_csv("outputs/real_hcp_summary.csv", index=False)
        print(f"{len(real_df)} real payment rows, {real_df['Covered_Recipient_Profile_ID'].nunique()} unique physicians")
        print(cat_df.head(10).to_string(index=False), "\n")
    else:
        print(f"Skipped: {real_raw_path} not found. See README for how to fetch it.\n")

    print("=" * 60)
    print("Done. Charts + CSVs written to outputs/. Run: streamlit run dashboard.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
