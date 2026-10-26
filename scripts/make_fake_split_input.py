"""Write label-only parquet files with the exact per-class row counts of the cleaning baseline, for
`make splits-smoke`: the split kernel's counts can then be checked against docs/SPLIT_PLAN.md exactly.

usage: python scripts/make_fake_split_input.py outputs/clean/cleaning_summary.json <out dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

summary, out = json.load(open(sys.argv[1])), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
for sc in ("scenario_a", "scenario_b"):
    for ds, rec in summary[sc]["datasets"].items():
        cls = [(c, r["family"], r["final"]) for c, r in rec["classes"].items() if r["final"]]
        attack = np.concatenate([np.full(n, c, dtype=object) for c, _, n in cls])
        family = np.concatenate([np.full(n, f, dtype=object) for _, f, n in cls])
        order = rng.permutation(len(attack))          # classes interleaved, as in a real file
        df = pl.DataFrame({"attack": attack[order].astype(str), "family": family[order].astype(str)})
        df = df.with_columns((pl.col("family") != "Benign").cast(pl.Int8).alias("label"))
        df.write_parquet(out / f"{ds}.parquet")
        print(ds, df.height)
