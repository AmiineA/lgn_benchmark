#!/usr/bin/env python3
"""
Build src/lgnrob/datasets/raw/covtype.csv, in the OCEAN format the loader
reads (datasets/ocean.py), from the UCI Covertype file.

    curl -sSL -o covertype.zip https://archive.ics.uci.edu/static/public/31/covertype.zip
    unzip covertype.zip
    python scripts/build_covtype_csv.py covtype.data.gz

Source: UCI Machine Learning Repository, dataset 31 (Blackard & Dean), 581,012
rows: 10 numeric columns, Wilderness_Area as 4 indicator columns, Soil_Type
as 40 indicator columns, Cover_Type in 1..7.

Two choices, both recorded here because they define the dataset:
  * Label: Class = 1 iff Cover_Type == 2 (Lodgepole Pine, 48.8% of rows),
    the binary task of Veritas (Devos et al., ICML 2021).
  * The indicator groups are written back as two CATEGORICAL columns (4 and
    40 categories), as the UCI description defines them. Changing the soil
    type is then one category switch, not two independent bit flips, which is
    what the distance of the paper measures for a categorical feature.
Every column is FREE in the actionability row (recorded, never enforced).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "src" / "lgnrob" / "datasets" / "raw" / "covtype.csv"
NUMERIC = ["Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology",
           "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways",
           "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
           "Horizontal_Distance_To_Fire_Points"]


def main(argv=None) -> int:
    src = Path((argv or sys.argv[1:])[0])
    raw = pd.read_csv(src, header=None).to_numpy()
    assert raw.shape == (581012, 55), raw.shape
    wild, soil, cover = raw[:, 10:14], raw[:, 14:54], raw[:, 54]
    assert set(np.unique(wild)) <= {0, 1} and set(np.unique(soil)) <= {0, 1}
    assert (wild.sum(1) == 1).all() and (soil.sum(1) == 1).all(), \
        "each row must have exactly one wilderness area and one soil type"
    df = pd.DataFrame(raw[:, :10], columns=NUMERIC)
    df["Wilderness_Area"] = [f"W{i + 1}" for i in wild.argmax(1)]
    df["Soil_Type"] = [f"S{i + 1}" for i in soil.argmax(1)]
    df["Class"] = (cover == 2).astype(int)
    header = pd.DataFrame([["N"] * 10 + ["C", "C", "B"],
                           ["FREE"] * 12 + ["PREDICT"]], columns=df.columns)
    pd.concat([header, df.astype(str)], ignore_index=True).to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(df)} rows, class 1 = {df['Class'].mean():.3f}, "
          f"{df['Soil_Type'].nunique()} soil types observed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
