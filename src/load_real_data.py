"""Loads a real slice of CMS Open Payments data (the "Sunshine Act" dataset:
federally mandated public disclosure of payments from pharma/device
manufacturers to physicians) and aggregates it to HCP-level and
payment-category-level summaries.

Source: https://openpaymentsdata.cms.gov  (2024 General Payments,
detailed dataset). `data/raw_open_payments_sample.csv` is the first ~150k
rows of that file (streamed and truncated early -- the full file is
several GB and CMS explicitly warns it's too large for most tools).

What's real vs. synthetic in this project:
- REAL: physician identity/specialty/state, manufacturer, payment amount,
  date, and payment category (e.g. "Food and Beverage", "Travel and
  Lodging", "Consulting Fee"). Used for `real_category_breakdown` (a real
  "spend by category" chart) and `build_real_hcp_summary` (real HCP
  segmentation features).
- NOT AVAILABLE PUBLICLY, still synthetic: per-channel marketing spend
  (TV/digital) linked to prescription (TRx) outcomes at the HCP level.
  No public dataset joins these -- it's commercially confidential for
  manufacturers and privacy-protected for patients/prescribers beyond what
  the Sunshine Act discloses. `src/simulate_data.py` still drives the MMM
  regression and campaign classification modules for that reason.
"""
import pandas as pd

RAW_PATH = "data/raw_open_payments_sample.csv"

USECOLS = [
    "Covered_Recipient_Type",
    "Covered_Recipient_Profile_ID",
    "Covered_Recipient_First_Name",
    "Covered_Recipient_Last_Name",
    "Recipient_State",
    "Covered_Recipient_Specialty_1",
    "Applicable_Manufacturer_or_Applicable_GPO_Making_Payment_Name",
    "Total_Amount_of_Payment_USDollars",
    "Date_of_Payment",
    "Nature_of_Payment_or_Transfer_of_Value",
]


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=USECOLS, low_memory=False)
    df = df[df["Covered_Recipient_Type"] == "Covered Recipient Physician"].copy()
    df["Total_Amount_of_Payment_USDollars"] = pd.to_numeric(df["Total_Amount_of_Payment_USDollars"], errors="coerce")
    df = df.dropna(subset=["Total_Amount_of_Payment_USDollars", "Covered_Recipient_Profile_ID"])
    df["Date_of_Payment"] = pd.to_datetime(df["Date_of_Payment"], format="%m/%d/%Y", errors="coerce")
    df["month"] = df["Date_of_Payment"].dt.month
    return df


def real_category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Real total industry payments by category -- a genuine 'spend by
    channel' breakdown, no simulation involved."""
    out = (
        df.groupby("Nature_of_Payment_or_Transfer_of_Value")
        .agg(total_paid=("Total_Amount_of_Payment_USDollars", "sum"), n_payments=("Total_Amount_of_Payment_USDollars", "count"))
        .reset_index()
        .rename(columns={"Nature_of_Payment_or_Transfer_of_Value": "category"})
        .sort_values("total_paid", ascending=False)
    )
    out["pct_of_total"] = 100 * out["total_paid"] / out["total_paid"].sum()
    return out


def build_real_hcp_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Real per-physician features for segmentation: how much they receive,
    how often, from how many manufacturers, and in how many categories."""
    summary = (
        df.groupby("Covered_Recipient_Profile_ID")
        .agg(
            first_name=("Covered_Recipient_First_Name", "first"),
            last_name=("Covered_Recipient_Last_Name", "first"),
            state=("Recipient_State", "first"),
            specialty=("Covered_Recipient_Specialty_1", "first"),
            total_paid=("Total_Amount_of_Payment_USDollars", "sum"),
            avg_payment=("Total_Amount_of_Payment_USDollars", "mean"),
            n_payments=("Total_Amount_of_Payment_USDollars", "count"),
            n_manufacturers=("Applicable_Manufacturer_or_Applicable_GPO_Making_Payment_Name", "nunique"),
            n_categories=("Nature_of_Payment_or_Transfer_of_Value", "nunique"),
        )
        .reset_index()
    )
    return summary


if __name__ == "__main__":
    df = load_raw()
    print(f"Loaded {len(df)} real physician-payment rows from CMS Open Payments 2024")

    cat = real_category_breakdown(df)
    cat.to_csv("data/real_payment_categories.csv", index=False)
    print("\nReal payment breakdown by category:")
    print(cat.to_string(index=False))

    hcp_summary = build_real_hcp_summary(df)
    hcp_summary.to_csv("data/real_hcp_summary.csv", index=False)
    print(f"\n{len(hcp_summary)} unique real physicians in this sample")