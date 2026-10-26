"""Write small synthetic inputs with the real column schemas, for `make clean-smoke`.

Exercises every rule of configs/harmonization.yaml: U+FFFD class names, dropped classes, per-file dtypes and a
categorical Label (as in the dhoogla parquet), negative values, redundant column pairs (one pair deliberately
not identical, to test the "kept" path), inf/NaN/null in the NetFlow SECOND_BYTES columns, exact duplicates and
conflicting-label groups.
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl

root = Path(sys.argv[1])
rng = np.random.default_rng(1)

CIC = ['Protocol', 'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets', 'Fwd Packets Length Total',
       'Bwd Packets Length Total', 'Fwd Packet Length Max', 'Fwd Packet Length Min', 'Fwd Packet Length Mean',
       'Fwd Packet Length Std', 'Bwd Packet Length Max', 'Bwd Packet Length Min', 'Bwd Packet Length Mean',
       'Bwd Packet Length Std', 'Flow Bytes/s', 'Flow Packets/s', 'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max',
       'Flow IAT Min', 'Fwd IAT Total', 'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min', 'Bwd IAT Total',
       'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min', 'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags',
       'Bwd URG Flags', 'Fwd Header Length', 'Bwd Header Length', 'Fwd Packets/s', 'Bwd Packets/s',
       'Packet Length Min', 'Packet Length Max', 'Packet Length Mean', 'Packet Length Std', 'Packet Length Variance',
       'FIN Flag Count', 'SYN Flag Count', 'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count', 'URG Flag Count',
       'CWE Flag Count', 'ECE Flag Count', 'Down/Up Ratio', 'Avg Packet Size', 'Avg Fwd Segment Size',
       'Avg Bwd Segment Size', 'Fwd Avg Bytes/Bulk', 'Fwd Avg Packets/Bulk', 'Fwd Avg Bulk Rate',
       'Bwd Avg Bytes/Bulk', 'Bwd Avg Packets/Bulk', 'Bwd Avg Bulk Rate', 'Subflow Fwd Packets', 'Subflow Fwd Bytes',
       'Subflow Bwd Packets', 'Subflow Bwd Bytes', 'Init Fwd Win Bytes', 'Init Bwd Win Bytes',
       'Fwd Act Data Packets', 'Fwd Seg Size Min', 'Active Mean', 'Active Std', 'Active Max', 'Active Min',
       'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min']
PAIRS = {'Subflow Fwd Packets': 'Total Fwd Packets', 'Subflow Bwd Packets': 'Total Backward Packets',
         'Subflow Fwd Bytes': 'Fwd Packets Length Total', 'Subflow Bwd Bytes': 'Bwd Packets Length Total',
         'Avg Fwd Segment Size': 'Fwd Packet Length Mean', 'Avg Bwd Segment Size': 'Bwd Packet Length Mean'}
NF = ['FLOW_START_MILLISECONDS', 'FLOW_END_MILLISECONDS', 'IPV4_SRC_ADDR', 'L4_SRC_PORT', 'IPV4_DST_ADDR',
      'L4_DST_PORT', 'PROTOCOL', 'L7_PROTO', 'IN_BYTES', 'IN_PKTS', 'OUT_BYTES', 'OUT_PKTS', 'TCP_FLAGS',
      'CLIENT_TCP_FLAGS', 'SERVER_TCP_FLAGS', 'FLOW_DURATION_MILLISECONDS', 'DURATION_IN', 'DURATION_OUT', 'MIN_TTL',
      'MAX_TTL', 'LONGEST_FLOW_PKT', 'SHORTEST_FLOW_PKT', 'MIN_IP_PKT_LEN', 'MAX_IP_PKT_LEN',
      'SRC_TO_DST_SECOND_BYTES', 'DST_TO_SRC_SECOND_BYTES', 'RETRANSMITTED_IN_BYTES', 'RETRANSMITTED_IN_PKTS',
      'RETRANSMITTED_OUT_BYTES', 'RETRANSMITTED_OUT_PKTS', 'SRC_TO_DST_AVG_THROUGHPUT', 'DST_TO_SRC_AVG_THROUGHPUT',
      'NUM_PKTS_UP_TO_128_BYTES', 'NUM_PKTS_128_TO_256_BYTES', 'NUM_PKTS_256_TO_512_BYTES',
      'NUM_PKTS_512_TO_1024_BYTES', 'NUM_PKTS_1024_TO_1514_BYTES', 'TCP_WIN_MAX_IN', 'TCP_WIN_MAX_OUT', 'ICMP_TYPE',
      'ICMP_IPV4_TYPE', 'DNS_QUERY_ID', 'DNS_QUERY_TYPE', 'DNS_TTL_ANSWER', 'FTP_COMMAND_RET_CODE',
      'SRC_TO_DST_IAT_MIN', 'SRC_TO_DST_IAT_MAX', 'SRC_TO_DST_IAT_AVG', 'SRC_TO_DST_IAT_STDDEV',
      'DST_TO_SRC_IAT_MIN', 'DST_TO_SRC_IAT_MAX', 'DST_TO_SRC_IAT_AVG', 'DST_TO_SRC_IAT_STDDEV', 'Label', 'Attack']


def add_dups_and_conflicts(df, label_cols, conflict_values):
    df = pl.concat([df, df.head(30)])                                  # 30 exact duplicates
    conf = df.slice(100, 4).with_columns([pl.lit(v).cast(df.schema[c]).alias(c) for c, v in conflict_values.items()])
    return pl.concat([df, conf, conf.head(1)])                          # 4 conflict groups, one duplicated row


def cic_file(path, n, classes, int_dtype, constant_cols):
    data = {c: rng.integers(0, 50, n) for c in CIC}
    for c in constant_cols:
        data[c] = np.zeros(n, dtype=np.int64)
    for drop, keep in PAIRS.items():
        data[drop] = data[keep].copy()
    data['Avg Bwd Segment Size'] = data['Bwd Packet Length Mean'] + (rng.random(n) < 0.01)  # not identical
    data['Subflow Bwd Bytes'][:3] += 1          # documented exception in the config (with different counts)
    data['Flow Duration'][:5] = -1
    data['Fwd Header Length'][5:8] = -100
    data['Fwd Seg Size Min'][8:10] = -7
    data['Init Fwd Win Bytes'][10:20] = -1                              # sentinel, kept
    df = pl.DataFrame({c: pl.Series(v).cast(int_dtype) for c, v in data.items()})
    df = df.with_columns(pl.Series("Label", rng.choice(classes, n)))
    df = add_dups_and_conflicts(df, ["Label"], {"Label": classes[-1]})
    df.with_columns(pl.col("Label").cast(pl.Categorical)).write_parquet(path)


consts = ['Fwd Avg Bytes/Bulk', 'Bwd Avg Bytes/Bulk', 'Fwd Avg Packets/Bulk', 'Bwd Avg Packets/Bulk',
          'Fwd Avg Bulk Rate', 'Bwd Avg Bulk Rate', 'Bwd PSH Flags', 'Bwd URG Flags', 'Fwd URG Flags', 'CWE Flag Count']
d17 = root / "datasets/dhoogla/cicids2017"
d18 = root / "datasets/dhoogla/csecicids2018"
d17.mkdir(parents=True)
d18.mkdir(parents=True)
cic_file(d17 / "Benign-Monday-no-metadata.parquet", 20_000, ["Benign"], pl.Int32, consts)
cic_file(d17 / "WebAttacks-Thursday-no-metadata.parquet", 20_000,
         ["Benign", "Web Attack � Brute Force", "Web Attack � XSS", "Infiltration", "PortScan"], pl.Int16, consts)
cic_file(d18 / "DoS1-Thursday-15-02-2018_TrafficForML_CICFlowMeter.parquet", 20_000,
         ["Benign", "DoS attacks-Hulk", "Infilteration", "FTP-BruteForce", "DoS attacks-SlowHTTPTest",
          "SSH-Bruteforce", "DDOS attack-HOIC"], pl.Int64, consts)


def nf_file(path, n, attacks, ip):
    attack = rng.choice(["Benign"] + attacks, n)
    data = {c: rng.integers(0, 40, n).astype(float) for c in NF[:-2]}
    data["FLOW_START_MILLISECONDS"] = 1_500_000_000_000 + np.arange(n, dtype=np.int64) * 1000  # integer ms, as in the real files
    data["IPV4_SRC_ADDR"] = [f"{ip}{i % 250}" for i in range(n)]
    data["IPV4_DST_ADDR"] = [f"{ip}{(i * 7) % 250}" for i in range(n)]
    df = pl.DataFrame(data).with_columns(pl.Series("Label", (attack != "Benign").astype(int)), pl.Series("Attack", attack))
    df = add_dups_and_conflicts(df, ["Label", "Attack"], {"Attack": attacks[0], "Label": 1})
    return df


bag = lambda h: root / f"datasets/gltaczeynalzade/nf-v3-nids/{h}_NFV3DATA-A11964_A11964/{h}_NFV3DATA-A11964_A11964/data"  # noqa: E731
for h, name, attacks, ip in (("f754", "NF-UNSW-NB15-v3.csv", ["Exploits", "DoS", "Worms"], "59.166.0."),
                             ("0293", "NF-ToN-IoT-v3.csv", ["ddos", "xss", "password", "scanning", "dos"], "192.168.1."),
                             ("f78a", "NF-CICIDS2018-v3.csv", ["DDOS_attack-HOIC", "DoS_attacks-Hulk", "Bot",
                                                                "SSH-Bruteforce", "SQL_Injection", "FTP-BruteForce",
                                                                "DoS_attacks-SlowHTTPTest", "Brute_Force_-XSS"], "172.31.0.")):
    d = bag(h)
    d.mkdir(parents=True)
    df = nf_file(d, 15_000, attacks, ip)
    if "UNSW" in name:  # inf / null like the real file; written as text "inf" and empty fields
        df = df.with_columns(
            pl.when(pl.int_range(pl.len()) < 40).then(float("inf")).otherwise(pl.col("SRC_TO_DST_SECOND_BYTES")).alias("SRC_TO_DST_SECOND_BYTES"),
            pl.when(pl.int_range(pl.len()).is_between(40, 59)).then(None).otherwise(pl.col("DST_TO_SRC_SECOND_BYTES")).alias("DST_TO_SRC_SECOND_BYTES"))
    df.write_csv(d / name)
    (d / "NetFlow_v3_Features.csv").write_text("Feature,Description\n")
print("fake clean input written to", root)
