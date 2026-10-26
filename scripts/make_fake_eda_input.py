"""Write small synthetic files laid out like the Kaggle inputs, for `make eda-smoke`.

Not realistic data: just the shapes the EDA kernel has to handle (parquet and CSV, BagIt folders, a zip,
string and 0/1 labels, NaN/inf/nulls, duplicate and label-conflicting rows, 2017 vs 2018 column names).
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

root = Path(sys.argv[1])
rng = np.random.default_rng(0)


def cic(n, names, classes):
    df = pl.DataFrame({c: rng.integers(0, 1000, n).astype(float) for c in names})
    df = df.with_columns(pl.Series("Label", rng.choice(classes, n)))
    df[0, names[1]] = float("inf")
    df[1, names[1]] = float("nan")
    df = pl.concat([df, df.head(50)])                                    # exact duplicates
    conflict = df.head(5).with_columns(pl.lit(classes[-1]).alias("Label"))
    return pl.concat([df, conflict])                                     # label conflicts


cols17 = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Fwd Packet Length Max", "Bwd IAT Mean"]
cols18 = ["Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts", "Fwd Pkt Len Max", "Bwd IAT Mean", "Protocol"]
for name, classes in (("Benign-Monday-no-metadata", ["BENIGN"]), ("DDoS-Friday-no-metadata", ["BENIGN", "DDoS"])):
    p = root / "cicids2017" / f"{name}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    cic(40_000, cols17, classes).write_parquet(p, compression="uncompressed")
p = root / "csecicids2018" / "Bot-Friday-02-03-2018_TrafficForML_CICFlowMeter.parquet"
p.parent.mkdir(parents=True, exist_ok=True)
cic(40_000, cols18, ["Benign", "Bot"]).write_parquet(p, compression="uncompressed")

NF = ["IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT", "PROTOCOL", "IN_BYTES", "OUT_BYTES",
      "FLOW_DURATION_MILLISECONDS", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"]


def nf(n, prefix, attacks):
    attack = rng.choice(["Benign"] + attacks, n)
    df = pl.DataFrame({
        "FLOW_START_MILLISECONDS": rng.integers(1.5e12, 1.6e12, n),
        "FLOW_END_MILLISECONDS": rng.integers(1.5e12, 1.6e12, n),
        "IPV4_SRC_ADDR": [f"{prefix}{rng.integers(1, 255)}" for _ in range(n)],
        "L4_SRC_PORT": rng.integers(0, 65535, n),
        "IPV4_DST_ADDR": [f"{prefix}{rng.integers(1, 255)}" for _ in range(n)],
        "L4_DST_PORT": rng.integers(0, 65535, n),
        "PROTOCOL": rng.choice([6, 17], n),
        "IN_BYTES": rng.integers(0, 50, n),
        "OUT_BYTES": rng.integers(0, 50, n),
        "Label": (attack != "Benign").astype(int),
        "Attack": attack,
    })
    return pl.concat([df, df.head(20)])


bags = {
    "f7546561558c07c5_NFV3DATA-A11964_A11964": ("NF-UNSW-NB15-v3.csv", "59.166.0.", ["Exploits", "Fuzzers", "Worms", "Generic"]),
    "02934b58528a226b_NFV3DATA-A11964_A11964": ("NF-ToN-IoT-v3.csv", "192.168.1.", ["scanning", "xss", "ransomware", "mitm"]),
}
for bag, (fname, prefix, attacks) in bags.items():
    d = root / "nf-v3-nids" / bag / bag / "data"
    d.mkdir(parents=True, exist_ok=True)
    nf(30_000, prefix, attacks).write_csv(d / fname)
    (d / "NetFlow_v3_Features.csv").write_text("Feature,Description\nIN_BYTES,Incoming bytes\n")
    (d.parent / "bag-info.txt").write_text("Bag-Software-Agent: fake\nExternal-Identifier: test\n")

# A generically named zip holding the 2018 NetFlow file, to exercise the zip path and content-based ID.
z = root / "nf-v3-nids" / "archive_3.zip"
tmp = root / "data_part.csv"
nf(30_000, "172.31.", ["FTP-BruteForce", "SSH-Bruteforce", "Infilteration", "DoS_attacks-Hulk"]).write_csv(tmp)
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(tmp, "data/data_part.csv")
tmp.unlink()
print("fake input written to", root)
