import argparse
from pathlib import Path

import pandas as pd

SEED = 42
N = 10_000

# yfcc_metadata is tab-separated (YFCC100M format); longitude at index 11, latitude at index 12
LON_IDX = 11
LAT_IDX = 12

parser = argparse.ArgumentParser()
parser.add_argument("--geoyfcc_path", type=Path, required=True)
parser.add_argument("--subset", type=Path, required=True, help="CSV from create_geoyfcc_subset.py")
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--n", type=int, default=N)
args = parser.parse_args()

df = pd.read_pickle(args.geoyfcc_path)

coords = df["yfcc_metadata"].str.split("\t", expand=True)
pool = pd.DataFrame(
    {
        "yfcc_row_id": pd.to_numeric(df["yfcc_row_id"], errors="coerce"),
        "lat": pd.to_numeric(coords[LAT_IDX], errors="coerce"),
        "lon": pd.to_numeric(coords[LON_IDX], errors="coerce"),
    }
).dropna()
pool["yfcc_row_id"] = pool["yfcc_row_id"].astype("int64")

subset = pd.read_csv(args.subset)

# Disjoint from the subset by photo and by location (many photos share a geotag)
subset_coords = set(zip(subset["lat"].round(6), subset["lon"].round(6)))
in_subset = pool["yfcc_row_id"].isin(subset["yfcc_row_id"]) | pd.Series(
    [c in subset_coords for c in zip(pool["lat"].round(6), pool["lon"].round(6))],
    index=pool.index,
)
pool = pool[~in_subset]
print(f"{len(pool)} candidate points not in the subset")

result = pool.sample(n=args.n, random_state=SEED).reset_index(drop=True)

args.out.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(args.out, index=False)
print(f"Saved {len(result)} points -> {args.out}")
