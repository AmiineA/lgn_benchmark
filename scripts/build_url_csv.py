#!/usr/bin/env python3
"""
Build src/lgnrob/datasets/raw/url.csv, in the OCEAN format the loader reads
(datasets/ocean.py), from the Mendeley "Web page phishing detection" file.

    curl -sSL -o dataset_B_05_2020.csv \
      https://data.mendeley.com/public-files/datasets/c2gw7fy2j4/files/575316f4-ee1d-453e-a04f-7b950915b61b/file_downloaded
    python scripts/build_url_csv.py dataset_B_05_2020.csv

Source: Hannousse & Yahiouche (2021), Mendeley Data c2gw7fy2j4 v3, 11,430
URLs (5,715 legitimate, 5,715 phishing), 87 features: 56 from the URL
string, 24 from the page content, 7 from external services (WHOIS, DNS,
traffic, Google index, PageRank). sha256 of the file:
21093e2902e5441c86a6daf95e86e7c332046e477fdf109a579d7bd81e586d6c.

Choices, recorded here because they define the dataset:
  * Features: the 56 URL features and the 7 external ones, 63 in all, the
    feature count of the URL dataset in TabularBench (Simonetto et al., 2024).
    The 24 page-content features are dropped.
  * Label: Class = 1 iff status == "phishing".
  * Columns constant over the file are dropped (nb_or): no bit could read them.
  * Type codes: B for 0/1 columns, D for other integer columns, N for real
    ones. D and N are encoded alike (quantile thermometer).
Every column is FREE in the actionability row (recorded, never enforced).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "src" / "lgnrob" / "datasets" / "raw" / "url.csv"


def main(argv=None) -> int:
    src = Path((argv or sys.argv[1:])[0])
    raw = pd.read_csv(src)
    assert raw.shape == (11430, 89), raw.shape
    cols = list(raw.columns)
    url_feats = cols[cols.index("length_url"):cols.index("statistical_report") + 1]
    ext_feats = cols[cols.index("whois_registered_domain"):cols.index("page_rank") + 1]
    assert len(url_feats) == 56 and len(ext_feats) == 7
    df = raw[url_feats + ext_feats]
    df = df.loc[:, df.nunique() > 1]
    types = []
    for c in df.columns:
        v = df[c].to_numpy()
        if set(np.unique(v)) <= {0, 1}:
            types.append("B")
        elif np.all(v == np.round(v)):
            types.append("D")
        else:
            types.append("N")
    df = df.copy()
    for c, t in zip(df.columns, types):
        if t in ("B", "D"):
            df[c] = df[c].astype(int)
    df["Class"] = (raw["status"] == "phishing").astype(int)
    header = pd.DataFrame([types + ["B"], ["FREE"] * len(types) + ["PREDICT"]],
                          columns=df.columns)
    pd.concat([header, df.astype(str)], ignore_index=True).to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(df)} rows, {len(types)} features "
          f"({types.count('B')} B, {types.count('D')} D, {types.count('N')} N), "
          f"class 1 = {df['Class'].mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
