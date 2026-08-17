"""Segment HCPs by responsiveness and engagement so reps/digital spend
can be targeted differently per segment.
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

CLUSTER_FEATURES = ["responsiveness", "rep_visits", "avg_trx", "trx_volatility"]


def build_hcp_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("hcp_id")
        .agg(
            responsiveness=("responsiveness", "mean"),
            rep_visits=("rep_visits", "mean"),
            avg_trx=("trx", "mean"),
            trx_volatility=("trx", "std"),
        )
        .reset_index()
    )
    summary["trx_volatility"] = summary["trx_volatility"].fillna(0)
    return summary


def choose_k(X_scaled, k_range=range(2, 7)) -> tuple[int, pd.DataFrame]:
    """Pick k via silhouette score instead of hardcoding a cluster count."""
    scores = []
    for k in k_range:
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_scaled)
        scores.append({"k": k, "silhouette": silhouette_score(X_scaled, labels)})
    scores_df = pd.DataFrame(scores)
    best_k = int(scores_df.loc[scores_df["silhouette"].idxmax(), "k"])
    return best_k, scores_df


def cluster_hcps(summary: pd.DataFrame, features: list[str] = CLUSTER_FEATURES):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(summary[features])

    best_k, scores_df = choose_k(X_scaled)
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(X_scaled)
    summary = summary.copy()
    summary["cluster"] = kmeans.labels_

    profile = summary.groupby("cluster")[features].mean().round(2)
    profile["n_hcps"] = summary.groupby("cluster").size()
    return summary, profile, best_k, scores_df


DEFAULT_SEGMENT_NAMES = ["Highly Responsive Early Adopters", "Moderately Responsive Prescribers", "Low-Engagement Laggards"]


def label_segments(profile: pd.DataFrame, rank_by: list[str] = ("responsiveness", "avg_trx"), names: list[str] = DEFAULT_SEGMENT_NAMES) -> dict[int, str]:
    """Heuristic naming based on descending rank of the given columns."""
    rank_by = [c for c in rank_by if c in profile.columns]
    ranked = profile.sort_values(rank_by, ascending=False) if rank_by else profile
    labels = {}
    for i, cluster_id in enumerate(ranked.index):
        labels[cluster_id] = names[i] if i < len(names) else f"Segment {cluster_id}"
    return labels


def plot_clusters(summary: pd.DataFrame, out_path: str = "outputs/hcp_clusters.png"):
    fig, ax = plt.subplots(figsize=(6, 5))
    scatter = ax.scatter(summary["responsiveness"], summary["avg_trx"], c=summary["cluster"], cmap="viridis", s=40, alpha=0.8)
    ax.set_xlabel("Responsiveness")
    ax.set_ylabel("Avg Monthly TRx")
    ax.set_title("HCP Segments")
    legend = ax.legend(*scatter.legend_elements(), title="Cluster")
    ax.add_artist(legend)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_csv("data/hcp_panel.csv")
    summary = build_hcp_summary(df)
    summary, profile, best_k, scores_df = cluster_hcps(summary)
    labels = label_segments(profile)

    print(f"Chosen k={best_k} (silhouette selection)")
    print(scores_df.to_string(index=False))
    print("\nCluster profiles:")
    print(profile.assign(segment=[labels[i] for i in profile.index]).to_string())

    plot_clusters(summary)
    summary.to_csv("outputs/hcp_segments.csv", index=False)
