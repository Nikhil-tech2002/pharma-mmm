"""Predict whether a marketing campaign will be a "hit" (drove meaningful
incremental TRx above an HCP's baseline) using engagement features known
before/at campaign time.
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import RocCurveDisplay, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

FEATURES = ["rep_visits", "responsiveness", "trx_trend"]
HIT_THRESHOLD = 5.0


def build_campaign_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["hcp_id", "month"]).copy()
    df["baseline"] = df.groupby("hcp_id")["trx"].transform(lambda s: s.expanding().median().shift(1))
    # No fallback fill: an HCP's first observed month has no past data, so no
    # past-only baseline exists yet. Filling it with that HCP's full-period
    # median would leak future months into the label for that row, so it's
    # dropped instead (see delta_trx dropna below).
    df["trx_trend"] = df.groupby("hcp_id")["trx"].transform(lambda s: s.diff().rolling(3, min_periods=1).mean().fillna(0))
    df["delta_trx"] = df["trx"] - df["baseline"]

    campaigns = df[(df["campaign"] == 1) & df["delta_trx"].notna()].copy()
    campaigns["hit"] = (campaigns["delta_trx"] > HIT_THRESHOLD).astype(int)
    return campaigns


def train_classifiers(campaigns: pd.DataFrame, model_type: str = "random_forest"):
    X, y = campaigns[FEATURES], campaigns["hit"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    if model_type == "xgboost":
        model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, eval_metric="logloss", random_state=42)
    else:
        model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, output_dict=True)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    return model, {"report": report, "roc_auc": auc, "confusion_matrix": cm.tolist()}, (X_test, y_test, y_proba)


def plot_roc(y_test, y_proba, out_path: str = "outputs/campaign_roc_curve.png"):
    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax)
    ax.set_title("Campaign Hit/Miss ROC Curve")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_csv("data/hcp_panel.csv")
    campaigns = build_campaign_dataset(df)
    print(f"Campaign rows: {len(campaigns)}, hit rate: {campaigns['hit'].mean():.2%}")

    model, metrics, (X_test, y_test, y_proba) = train_classifiers(campaigns, model_type="random_forest")
    print(f"ROC-AUC: {metrics['roc_auc']:.3f}")
    print(pd.DataFrame(metrics["report"]).T)

    plot_roc(y_test, y_proba)
