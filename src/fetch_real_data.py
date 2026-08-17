"""Streams the real CMS Open Payments 2024 General Payments detail file and
saves only the first `max_rows` rows, then closes the connection.

Why truncate: CMS explicitly warns this file is multiple GB and exceeds
what most tools (including Excel) can open. We don't need the full year of
US-wide payments for a portfolio-scale HCP segmentation demo -- 150k rows
(~70k unique physicians) is already a real, representative sample.

Uses only the standard library (no pandas/requests) so it can run before
`pip install -r requirements.txt`.

Source dataset discovered via the CMS DKAN metastore search API:
https://openpaymentsdata.cms.gov/api/1/search?theme=General%20Payments&keyword=2024
"""
import urllib.request
from pathlib import Path

# CMS republishes this file periodically with a new timestamp in the path/filename.
# If this URL 404s, look up the current one via:
#   https://openpaymentsdata.cms.gov/api/1/search?theme=General%20Payments&keyword=2024
# and read distribution[0].downloadURL from the JSON response.
SOURCE_URL = "https://download.cms.gov/openpayments/PGYR2024_P06302026_06032026/OP_DTL_GNRL_PGYR2024_P06302026_06032026.csv"
OUT_PATH = Path("data/raw_open_payments_sample.csv")
MAX_ROWS = 150_000


def fetch(max_rows: int = MAX_ROWS, out_path: Path = OUT_PATH) -> Path:
    out_path.parent.mkdir(exist_ok=True)
    with urllib.request.urlopen(SOURCE_URL) as resp, out_path.open("w", encoding="utf-8", newline="") as out:
        for i, raw_line in enumerate(resp):
            if i > max_rows:
                break
            out.write(raw_line.decode("utf-8", errors="replace"))
    return out_path


if __name__ == "__main__":
    path = fetch()
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"Wrote {path} ({size_mb:.1f} MB)")
