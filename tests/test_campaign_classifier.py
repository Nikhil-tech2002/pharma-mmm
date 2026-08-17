import pandas as pd

from src.campaign_classifier import build_campaign_dataset


def _panel(trx, campaign, hcp_id="HCP_0"):
    n = len(trx)
    return pd.DataFrame(
        {
            "hcp_id": [hcp_id] * n,
            "month": range(n),
            "trx": trx,
            "campaign": campaign,
            "rep_visits": [3] * n,
            "responsiveness": [0.5] * n,
        }
    )


def test_first_month_campaign_is_dropped_not_leaked():
    # HCP's very first observed month has no past data, so it can't have a
    # past-only baseline. It must be dropped rather than backfilled with a
    # median that includes this HCP's future months.
    df = _panel(trx=[100, 5, 5, 5], campaign=[1, 0, 0, 0])

    campaigns = build_campaign_dataset(df)

    assert len(campaigns) == 0


def test_later_campaign_uses_only_past_months():
    # baseline for month 2 should be the expanding median of months [0, 1]
    # only, not including month 2's own (large) trx value.
    df = _panel(trx=[10, 10, 100], campaign=[0, 0, 1])

    campaigns = build_campaign_dataset(df)

    assert len(campaigns) == 1
    row = campaigns.iloc[0]
    assert row["baseline"] == 10
    assert row["hit"] == 1
