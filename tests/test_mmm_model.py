import pandas as pd
import pytest

from src.mmm_model import CHANNELS, compute_roi


class _FakeModel:
    """Stand-in for a fitted Ridge model: only .coef_ is used by compute_roi."""

    def __init__(self, coef):
        self.coef_ = coef


def test_compute_roi_matches_hand_computed_values():
    feature_cols = [f"{ch}_transformed" for ch in CHANNELS]
    agg = pd.DataFrame(
        {
            "tv_spend": [1000, 1000],
            "digital_spend": [500, 500],
            "rep_visits": [10, 10],
            "tv_spend_transformed": [4.0, 6.0],
            "digital_spend_transformed": [2.0, 2.0],
            "rep_visits_transformed": [1.0, 1.0],
        }
    )
    # coefficients in CHANNELS order: tv=1.0, digital=2.0, rep_visits=3.0
    model = _FakeModel(coef=[1.0, 2.0, 3.0])

    roi_df = compute_roi(model, agg, feature_cols)

    tv_row = roi_df.set_index("channel").loc["tv_spend"]
    assert tv_row["incremental_trx"] == pytest.approx(1.0 * (4.0 + 6.0))
    assert tv_row["spend"] == pytest.approx(2000)
    assert tv_row["roi"] == pytest.approx(tv_row["incremental_trx"] / 2000)

    rep_row = roi_df.set_index("channel").loc["rep_visits"]
    # rep visits use a nominal $150/visit cost, not raw units
    assert rep_row["spend"] == pytest.approx(20 * 150)


def test_compute_roi_pct_contribution_sums_to_100():
    feature_cols = [f"{ch}_transformed" for ch in CHANNELS]
    agg = pd.DataFrame(
        {
            "tv_spend": [1000],
            "digital_spend": [500],
            "rep_visits": [10],
            "tv_spend_transformed": [5.0],
            "digital_spend_transformed": [5.0],
            "rep_visits_transformed": [5.0],
        }
    )
    model = _FakeModel(coef=[1.0, 1.0, 1.0])

    roi_df = compute_roi(model, agg, feature_cols)

    assert roi_df["pct_contribution"].sum() == pytest.approx(100.0)


def test_compute_roi_zero_spend_gives_nan_roi():
    feature_cols = [f"{ch}_transformed" for ch in CHANNELS]
    agg = pd.DataFrame(
        {
            "tv_spend": [0],
            "digital_spend": [500],
            "rep_visits": [10],
            "tv_spend_transformed": [0.0],
            "digital_spend_transformed": [5.0],
            "rep_visits_transformed": [5.0],
        }
    )
    model = _FakeModel(coef=[1.0, 1.0, 1.0])

    roi_df = compute_roi(model, agg, feature_cols)

    tv_row = roi_df.set_index("channel").loc["tv_spend"]
    assert pd.isna(tv_row["roi"])
