"""Interactive dashboard for the pharma MMM pipeline.

Run: streamlit run dashboard.py
(Run `python main.py` first to generate data/outputs, or use the sidebar button.)
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.campaign_classifier import build_campaign_dataset, train_classifiers
from src.hcp_clustering import build_hcp_summary, cluster_hcps, label_segments
from src.load_real_data import build_real_hcp_summary, load_raw, real_category_breakdown
from src.mmm_model import aggregate_monthly, compute_roi, fit_mmm
from src.simulate_data import simulate_panel

st.set_page_config(page_title="Pharma MMM Dashboard", layout="wide")
st.title("Pharma Marketing Mix Modeling & Patient Outcomes")


@st.cache_data
def load_data():
    path = Path("data/hcp_panel.csv")
    if path.exists():
        return pd.read_csv(path)
    df = simulate_panel()
    path.parent.mkdir(exist_ok=True)
    df.to_csv(path, index=False)
    return df


fit_mmm_cached = st.cache_data(fit_mmm)
train_classifiers_cached = st.cache_data(train_classifiers)
cluster_hcps_cached = st.cache_data(cluster_hcps)

df = load_data()

with st.sidebar:
    st.header("Dataset")
    st.metric("HCPs", df["hcp_id"].nunique())
    st.metric("Months", df["month"].nunique())
    st.metric("Total TRx", f"{df['trx'].sum():,.0f}")
    if st.button("Regenerate synthetic data"):
        st.cache_data.clear()
        Path("data/hcp_panel.csv").unlink(missing_ok=True)
        st.rerun()

tab_roi, tab_campaign, tab_segment, tab_real = st.tabs(
    ["Channel ROI", "Campaign Success", "HCP Segments", "Real CMS Open Payments Data"]
)

with tab_roi:
    st.subheader("Marketing Mix Model: ROI by Channel")
    agg = aggregate_monthly(df)
    model, transformed, feature_cols, metrics = fit_mmm_cached(agg)
    roi_df = compute_roi(model, transformed, feature_cols)

    col1, col2, col3 = st.columns(3)
    col1.metric("In-sample R2", f"{metrics['r2']:.3f}")
    col2.metric("CV R2 (mean)", f"{metrics['cv_r2_mean']:.3f}")
    col3.metric("RMSE", f"{metrics['rmse']:.1f}")

    c1, c2 = st.columns(2)
    c1.bar_chart(roi_df.set_index("channel")["roi"])
    c2.bar_chart(roi_df.set_index("channel")["pct_contribution"])
    st.dataframe(roi_df, use_container_width=True)

with tab_campaign:
    st.subheader("Campaign Hit / Miss Prediction")
    model_type = st.radio("Model", ["random_forest", "xgboost"], horizontal=True)
    campaigns = build_campaign_dataset(df)
    clf_model, clf_metrics, (X_test, y_test, y_proba) = train_classifiers_cached(campaigns, model_type=model_type)

    col1, col2 = st.columns(2)
    col1.metric("Campaign hit rate", f"{campaigns['hit'].mean():.1%}")
    col2.metric("ROC-AUC", f"{clf_metrics['roc_auc']:.3f}")

    report_df = pd.DataFrame(clf_metrics["report"]).T
    st.dataframe(report_df, use_container_width=True)

    importances = pd.Series(clf_model.feature_importances_, index=X_test.columns).sort_values(ascending=False)
    st.bar_chart(importances)

with tab_segment:
    st.subheader("HCP Segmentation")
    summary = build_hcp_summary(df)
    summary, profile, best_k, scores_df = cluster_hcps_cached(summary)
    labels = label_segments(profile)

    st.write(f"Chosen k = **{best_k}** (silhouette-optimal)")
    profile_display = profile.assign(segment=[labels[i] for i in profile.index])
    st.dataframe(profile_display, use_container_width=True)

    st.scatter_chart(summary, x="responsiveness", y="avg_trx", color="cluster")
    st.dataframe(summary, use_container_width=True)

with tab_real:
    st.subheader("Real CMS Open Payments Data (2024 General Payments)")
    st.caption(
        "Real physician-level payment records from the federally mandated Sunshine Act "
        "disclosure (openpaymentsdata.cms.gov). No simulation in this tab. "
        "Note: this dataset has real spend-by-category and real HCPs, but no linked TRx "
        "outcome data is public, so it can't drive the ROI/campaign tabs above -- those "
        "stay synthetic by necessity."
    )
    real_path = Path("data/raw_open_payments_sample.csv")
    if not real_path.exists():
        st.warning(f"{real_path} not found. See README for the download step.")
    else:
        real_df = load_raw(str(real_path))
        col1, col2, col3 = st.columns(3)
        col1.metric("Real payment rows", f"{len(real_df):,}")
        col2.metric("Unique physicians", f"{real_df['Covered_Recipient_Profile_ID'].nunique():,}")
        col3.metric("Total $ paid (sample)", f"${real_df['Total_Amount_of_Payment_USDollars'].sum():,.0f}")

        st.markdown("**Real payment breakdown by category**")
        cat_df = real_category_breakdown(real_df)
        st.bar_chart(cat_df.set_index("category")["total_paid"])
        st.dataframe(cat_df, use_container_width=True)

        st.markdown("**Real HCP segmentation (KMeans on actual payment behavior)**")
        real_summary = build_real_hcp_summary(real_df)
        real_features = ["total_paid", "avg_payment", "n_payments", "n_manufacturers", "n_categories"]
        real_summary = real_summary[real_summary["n_payments"] >= 1].copy()
        clustered, real_profile, real_k, real_scores = cluster_hcps_cached(real_summary, features=real_features)
        real_labels = label_segments(
            real_profile,
            rank_by=["total_paid", "n_payments"],
            names=["High-Value Recipients", "Moderate/Frequent Recipients", "Low-Value/Occasional Recipients"],
        )
        st.write(f"Chosen k = **{real_k}** (silhouette-optimal)")
        st.dataframe(real_profile.assign(segment=[real_labels[i] for i in real_profile.index]), use_container_width=True)
        st.scatter_chart(clustered, x="n_payments", y="total_paid", color="cluster")
