"""Marketing Mix Model: Ridge regression on adstocked & saturated channel
spend, aggregated to the monthly level, to estimate incremental TRx and
channel-wise ROI.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from src.transforms import apply_channel_transform

CHANNELS = ["tv_spend", "digital_spend", "rep_visits"]
# Per-channel adstock/saturation params (rep visits carry over less than paid media)
CHANNEL_PARAMS = {
    "tv_spend": dict(decay=0.6, alpha=2.0, gamma=0.5),
    "digital_spend": dict(decay=0.4, alpha=2.0, gamma=0.4),
    "rep_visits": dict(decay=0.2, alpha=1.5, gamma=0.5),
}


def aggregate_monthly(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("month")
        .agg(tv_spend=("tv_spend", "sum"), digital_spend=("digital_spend", "sum"), rep_visits=("rep_visits", "sum"), trx=("trx", "sum"))
        .reset_index()
        .sort_values("month")
    )


def transform_channels(agg: pd.DataFrame) -> pd.DataFrame:
    out = agg.copy()
    for ch in CHANNELS:
        params = CHANNEL_PARAMS[ch]
        out[f"{ch}_transformed"] = apply_channel_transform(agg[ch].values.astype(float), **params)
    return out


def fit_mmm(agg: pd.DataFrame, alpha: float = 1.0):
    transformed = transform_channels(agg)
    feature_cols = [f"{ch}_transformed" for ch in CHANNELS]
    X, y = transformed[feature_cols], transformed["trx"]

    model = Ridge(alpha=alpha).fit(X, y)
    pred = model.predict(X)

    # Time-series cross-validation (monthly data is autocorrelated; a plain
    # random split would leak future months into training).
    tscv = TimeSeriesSplit(n_splits=4)
    cv_r2 = cross_val_score(Ridge(alpha=alpha), X, y, cv=tscv, scoring="r2")

    metrics = {
        "r2": r2_score(y, pred),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "cv_r2_mean": float(cv_r2.mean()),
        "cv_r2_std": float(cv_r2.std()),
    }
    return model, transformed, feature_cols, metrics


def compute_roi(model: Ridge, agg: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Incremental TRx per channel = coefficient x mean transformed spend level.
    ROI = incremental TRx / total raw spend (rep visits use a nominal cost/visit).
    """
    rows = []
    for ch, feat in zip(CHANNELS, feature_cols):
        coef = model.coef_[feature_cols.index(feat)]
        incremental_trx = coef * agg[feat].sum()
        total_spend = agg[ch].sum() if ch != "rep_visits" else agg[ch].sum() * 150  # $150/visit nominal cost
        roi = incremental_trx / total_spend if total_spend else np.nan
        rows.append({"channel": ch, "coefficient": coef, "incremental_trx": incremental_trx, "spend": total_spend, "roi": roi})
    roi_df = pd.DataFrame(rows).sort_values("roi", ascending=False)
    roi_df["pct_contribution"] = 100 * roi_df["incremental_trx"] / roi_df["incremental_trx"].sum()
    return roi_df


def plot_roi(roi_df: pd.DataFrame, out_path: str = "outputs/roi_by_channel.png"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(roi_df["channel"], roi_df["roi"], color="#4C72B0")
    axes[0].set_title("ROI by Channel (incremental TRx / $ spent)")
    axes[0].set_ylabel("ROI")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(roi_df["channel"], roi_df["pct_contribution"], color="#55A868")
    axes[1].set_title("% Contribution to Incremental TRx")
    axes[1].set_ylabel("%")
    axes[1].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_csv("data/hcp_panel.csv")
    agg = aggregate_monthly(df)
    model, transformed, feature_cols, metrics = fit_mmm(agg)
    roi_df = compute_roi(model, transformed, feature_cols)
    plot_roi(roi_df)

    print("Model fit:", metrics)
    print(roi_df.to_string(index=False))
    roi_df.to_csv("outputs/roi_by_channel.csv", index=False)
