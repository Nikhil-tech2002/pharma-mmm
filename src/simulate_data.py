"""Synthetic HCP-month panel data: spend across channels, rep visits,
campaign flags, and resulting TRx (prescriptions), driven by a latent
per-HCP responsiveness score.
"""
import numpy as np
import pandas as pd


def simulate_panel(n_hcps: int = 200, months: int = 24, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    hcp_ids = np.repeat(np.arange(n_hcps), months)
    month_idx = np.tile(np.arange(months), n_hcps)

    responsiveness = np.repeat(rng.beta(2, 5, size=n_hcps), months)
    base_rx = np.repeat(rng.poisson(20, size=n_hcps), months)

    tv_spend = rng.integers(500, 5000, size=n_hcps * months)
    digital_spend = rng.integers(200, 2000, size=n_hcps * months)
    rep_visits = rng.poisson(3, size=n_hcps * months)
    campaign = rng.binomial(1, 0.1, size=n_hcps * months)

    noise = rng.normal(0, 3, size=n_hcps * months)
    trx = (
        base_rx
        + responsiveness * (0.002 * tv_spend + 0.005 * digital_spend + 2 * rep_visits)
        + 5 * campaign
        + noise
    )
    trx = np.clip(trx, 0, None)

    df = pd.DataFrame(
        {
            "hcp_id": [f"HCP_{h}" for h in hcp_ids],
            "month": month_idx,
            "tv_spend": tv_spend,
            "digital_spend": digital_spend,
            "rep_visits": rep_visits,
            "campaign": campaign,
            "trx": trx,
            "responsiveness": responsiveness,
        }
    )
    return df


if __name__ == "__main__":
    df = simulate_panel()
    df.to_csv("data/hcp_panel.csv", index=False)
    print(f"Simulated {len(df)} rows -> data/hcp_panel.csv")
