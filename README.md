# Pharma Marketing Mix Modeling with Patient Outcomes

An end-to-end Marketing Mix Modeling (MMM) project for a pharmaceutical brand.
It combines regression, classification, and clustering to answer three business
questions:

1. **Which marketing channels drive incremental prescriptions (TRx), and what's the ROI?**
2. **Which campaigns are likely to "hit" vs. "miss" based on HCP engagement?**
3. **How should HCPs be segmented for targeted resource allocation?**

## Project structure

```
pharma-mmm/
├── src/
│   ├── simulate_data.py       # synthetic HCP-month panel (spend, visits, TRx)
│   ├── transforms.py          # adstock (carryover) + saturation (diminishing returns)
│   ├── mmm_model.py           # Ridge regression -> channel-wise ROI
│   ├── campaign_classifier.py # RandomForest/XGBoost hit-vs-miss prediction
│   ├── hcp_clustering.py      # KMeans HCP segmentation (reused for real + synthetic data)
│   ├── fetch_real_data.py     # streams a capped, real sample of CMS Open Payments data
│   └── load_real_data.py      # cleans/aggregates the real CMS Open Payments sample
├── main.py                    # runs the full pipeline, writes outputs/
├── dashboard.py                # interactive Streamlit app
├── data/                       # generated CSV panel data
├── outputs/                    # charts, ROI tables, cluster profiles
└── requirements.txt
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
python src/fetch_real_data.py  # optional: pulls a real ~150k-row CMS Open Payments sample
python main.py                 # runs the full pipeline, writes data/ and outputs/
streamlit run dashboard.py     # interactive exploration
```

`fetch_real_data.py` is optional and uses only the standard library, so it
can run before `pip install`. Skip it and the pipeline still runs fully on
synthetic data; `main.py` and the dashboard just skip the real-data section
if `data/raw_open_payments_sample.csv` isn't present.

## Real data vs. synthetic data -- what's actually real here

This project is a **hybrid**, and it's worth being upfront about which part
is which:

| Data | Source | Used for |
|---|---|---|
| Physician identity, specialty, state, manufacturer, payment amount/date/category | **Real** -- [CMS Open Payments](https://openpaymentsdata.cms.gov), the federally mandated "Sunshine Act" disclosure of pharma/device industry payments to doctors | Real payment-category breakdown + real HCP segmentation (`load_real_data.py`, dashboard's "Real CMS Open Payments Data" tab) |
| Per-channel marketing spend (TV/digital) linked to prescriptions (TRx) at the HCP level | **Synthetic** -- `simulate_data.py` | MMM regression/ROI, campaign hit/miss classification |

Why the second row is synthetic and not real: no public dataset joins
per-channel marketing spend to prescription outcomes at the individual-HCP
level. Manufacturers treat channel-level spend and its sales impact as
commercially confidential, and prescription data tied to identifiable
prescribers/patients is privacy-restricted well beyond what the Sunshine Act
requires disclosed (that Act covers *payments*, not marketing spend or
prescribing volume). So the ROI and campaign-classification modules
necessarily run on simulated data — this mirrors how MMM vendors in industry
actually operate (spend data is usually real/internal, but a demo or sales
pitch dataset is synthetic for confidentiality).

`src/fetch_real_data.py` streams the real 2024 General Payments detail file
from CMS and saves only the first 150,000 rows, then closes the connection
— the full file is multiple GB (CMS's own docs warn it exceeds what Excel
can open), and a 150k-row sample already yields ~70,000 unique real
physicians, which is plenty for a segmentation demo.

### 1. Data
Synthetic monthly panel of 200 HCPs x 24 months: TV spend, digital spend, rep
visits, a campaign flag, and resulting TRx, driven by a latent per-HCP
responsiveness score. Swap `src/simulate_data.py` for a real data loader
(the rest of the pipeline is agnostic to the source, as long as the same
columns are present).

### 2. Marketing Mix Model (regression)
Raw spend is transformed before regression, since raw dollars are a poor
proxy for response:
- **Adstock** (`transforms.adstock`): geometric decay — this month's exposure
  still influences next month's prescribing (`a_t = x_t + decay * a_{t-1}`).
- **Saturation** (`transforms.saturation`): a Hill curve caps returns so that
  doubling spend doesn't double response.

A Ridge regression is then fit on monthly-aggregated, transformed spend to
predict total TRx. Ridge (rather than OLS) is used because channel spends
are collinear. Model quality is checked with **time-series cross-validation**
(`TimeSeriesSplit`), not a random split — monthly MMM data is autocorrelated,
so a random split would leak future months into training and overstate fit.

Channel coefficients are converted into **incremental TRx** and **ROI**
(incremental TRx / channel spend) in `compute_roi`.

### 3. Campaign classification
A campaign is labeled a "hit" if the HCP's TRx uplift over their **rolling,
past-only baseline** exceeds a threshold. The baseline uses an expanding
median shifted by one period specifically to avoid leaking the current
month's outcome into its own baseline. Features (rep visits, responsiveness,
recent TRx trend) are known at/before campaign time. Both RandomForest and
XGBoost are supported; the dashboard lets you toggle between them and
compares ROC-AUC, precision/recall, and feature importance.

### 4. HCP segmentation
HCPs are summarized by mean responsiveness, rep visits, average TRx, and TRx
volatility, standardized, and clustered with KMeans. Rather than hardcoding
k=3, `choose_k` sweeps k=2..6 and picks the value with the best silhouette
score. Clusters are heuristically labeled (e.g., "Highly Responsive Early
Adopters", "Low-Engagement Laggards") for business-facing use.

### 5. Real HCP segmentation (CMS Open Payments)
Separately from the synthetic pipeline, `load_real_data.py` aggregates the
real payment sample to two real outputs:
- **Category breakdown**: total real industry $ paid per `Nature_of_Payment`
  category (Food and Beverage, Travel and Lodging, Consulting Fee, etc.) —
  a genuine "spend by channel" chart, no simulation.
- **Real HCP segmentation**: real physicians clustered (same `cluster_hcps`/
  silhouette-k logic as the synthetic segmentation) on total $ received,
  average payment, payment count, and manufacturer/category diversity —
  a real analog to "identify high-value vs. low-engagement HCPs," just
  based on payments rather than prescribing response (which isn't public).

### 6. Outputs
`main.py` writes to `outputs/`:
- `roi_by_channel.png` / `.csv` — ROI and % contribution per channel (synthetic)
- `campaign_roc_curve.png`, `classifier_metrics.json` — classifier evaluation (synthetic)
- `hcp_clusters.png`, `hcp_segments.csv`, `hcp_cluster_profiles.csv` — segmentation (synthetic)
- `real_payment_categories.csv`, `real_hcp_summary.csv` — real CMS Open Payments aggregates

`dashboard.py` renders all three analyses interactively (Streamlit), with
model-type toggles and live metrics — a stand-in for a Power BI dashboard
that doesn't require a BI license to demo.

## Resume bullets

- Built an end-to-end Marketing Mix Modeling framework combining regression,
  classification, and clustering to measure channel ROI, predict campaign
  success, and segment HCPs by responsiveness, incorporating a real
  physician-payment dataset (CMS Open Payments / Sunshine Act) alongside a
  simulated outcome layer where no public data exists.
- Applied Ridge regression with adstock and saturation transforms to estimate
  incremental TRx from TV, digital, and rep-visit spend, validated with
  time-series cross-validation, and derived channel-wise ROI.
- Built a RandomForest/XGBoost classifier to predict campaign hit/miss from
  HCP engagement signals. *(Run `python main.py` and read the printed
  ROC-AUC before quoting a number in an interview — it's ~0.79 on the
  default seed and depends on the random seed/threshold.)*
- Segmented both real HCPs (by actual CMS payment behavior) and simulated
  HCPs (by responsiveness/prescribing) via silhouette-optimized KMeans
  clustering to guide differentiated rep/digital targeting.
- Delivered results through an interactive Streamlit dashboard covering ROI
  decomposition, campaign scoring, and both real and simulated HCP cluster
  profiles.

**Be ready to explain the negative cross-validated R² on the MMM regression
if asked** — with only 24 synthetic months and channel spend drawn
independently each month (no trend/seasonality), `TimeSeriesSplit` folds
have very little signal to train on early, so CV R² is often negative even
though in-sample R² looks fine. This is a real, common MMM pitfall (small
n, autocorrelated data, overfit-prone regularized regression) — the honest
move is to show CV alongside in-sample fit rather than hide it, and it's a
good interview talking point about why in-sample R² alone is misleading for
MMM.

## Talking points for interviews

See the walkthrough above for the six-step narrative (business problem ->
data prep -> regression -> classification -> clustering -> deployment). Two
things worth calling out proactively since they're easy to get wrong in MMM
work, and reviewers often probe for them:
- **Leakage in the classifier baseline**: naively computing each HCP's
  overall TRx median as a "baseline" leaks future data into the label. This
  project uses a shifted expanding median instead.
- **Validation strategy for time series**: a random train/test split on
  monthly aggregated spend overstates fit because months are autocorrelated;
  use `TimeSeriesSplit` (or a strict train-on-past/test-on-future split).
