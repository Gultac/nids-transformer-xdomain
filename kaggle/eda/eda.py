"""EDA of the NIDS datasets attached to this kernel: CIC-IDS2017, CSE-CIC-IDS2018 (dhoogla parquet)
and the UQ NetFlow v3 datasets (CSV, possibly zipped).

Self-contained Kaggle script kernel (CPU, internet off). Every data file under /kaggle/input is read with
polars lazy scans; CSVs are first streamed into a temporary parquet file so the repeated passes stay cheap.
Writes eda_report.txt, eda_summary.json and label_distribution.csv to /kaggle/working/eda/.

EDA_INPUT / EDA_OUT / EDA_TMP override the paths (used by the local smoke test).
"""
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

try:
    import polars as pl
except ImportError:
    sys.exit("polars is not available in this Kaggle image and internet is off: "
             "enable internet in kernel-metadata.json and pip install polars")
import numpy as np

INPUT = Path(os.environ.get("EDA_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("EDA_OUT", "/kaggle/working/eda"))
TMP = Path(os.environ.get("EDA_TMP", "/tmp/eda"))
AUX_MAX_BYTES = 256 * 1024   # smaller csv/parquet files are documentation (e.g. NetFlow_v3_Features.csv)
TEXT_MAX_BYTES = 8 * 1024    # small auxiliary files are copied verbatim into the report appendix
CHUNK_ROWS = 2_000_000       # rows per batch when hashing rows for duplicate detection
KNOWN_DATASETS = ("cicids2017", "csecicids2018", "nf-v3-nids")

# Normalised column names (lowercase, alphanumerics only).
LABEL_NAMES = {"label", "attack", "attackcat", "attacktype", "category", "class"}
# Flow identifiers / timestamps: not features, so duplicates are also counted without them.
IDENTIFIER_NAMES = {
    "flowid", "srcip", "sourceip", "dstip", "destinationip", "srcport", "sourceport", "dstport",
    "destinationport", "timestamp", "ipv4srcaddr", "ipv4dstaddr", "l4srcport", "l4dstport",
    "flowstartmilliseconds", "flowendmilliseconds",
}

# Content fingerprints of the NetFlow v3 datasets. Row counts are the published totals (weak evidence only).
NF_V3 = {
    "NF-UNSW-NB15-v3": {
        "classes": ["Benign", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "DoS", "Analysis",
                    "Backdoor", "Shellcode", "Worms"],
        "ip_prefixes": ["59.166.", "149.171.", "175.45."],
        "rows": 2_365_424,
        "name_tokens": ["unsw"],
    },
    "NF-ToN-IoT-v3": {
        "classes": ["Benign", "scanning", "xss", "ddos", "password", "injection", "dos", "backdoor",
                    "ransomware", "mitm"],
        "ip_prefixes": ["192.168.1."],
        "rows": 27_520_260,
        "name_tokens": ["toniot", "ton"],
    },
    "NF-CSE-CIC-IDS2018-v3": {
        "classes": ["Benign", "DDOS_attack-HOIC", "DoS_attacks-Hulk", "DDoS_attacks-LOIC-HTTP", "Bot",
                    "Infilteration", "SSH-Bruteforce", "DoS_attacks-GoldenEye", "DoS_attacks-Slowloris",
                    "DDOS_attack-LOIC-UDP", "DoS_attacks-SlowHTTPTest", "FTP-BruteForce", "Brute_Force_-Web",
                    "Brute_Force_-XSS", "SQL_Injection"],
        "ip_prefixes": ["172.31."],
        "rows": 20_115_529,
        "name_tokens": ["cicids2018", "csecic", "ids2018"],
    },
}
NF_KEY_COLUMNS = {"IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT"}

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


def norm(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _streaming_kwargs():
    # polars >= 1.23 uses engine="streaming"; older 1.x releases use streaming=True.
    probe = pl.LazyFrame({"a": [1]})
    for kw in ({"engine": "streaming"}, {"streaming": True}):
        try:
            probe.collect(**kw)
            return kw
        except Exception:
            continue
    return {}


STREAM = _streaming_kwargs()


def collect(lf):
    return lf.collect(**STREAM)


def human(n):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def dataset_of(path):
    parts = path.relative_to(INPUT).parts
    for p in parts:
        if p in KNOWN_DATASETS:
            return p
    return parts[0]


def sha1_file(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------- reading


def csv_to_parquet(src, dst):
    """Stream a CSV into parquet. Falls back to full-file schema inference, then to all-string columns."""
    last = None
    for infer, note in ((100_000, "inferred from first 100,000 rows"),
                        (None, "inferred from the full file"),
                        (0, "all columns read as strings (type inference failed)")):
        try:
            pl.scan_csv(src, infer_schema_length=infer).sink_parquet(dst)
            return note
        except Exception as e:  # noqa: BLE001 - any parse failure triggers the next fallback
            last = e
            log(f"  CSV read with infer_schema_length={infer} failed: {type(e).__name__}: {str(e)[:300]}")
            dst.unlink(missing_ok=True)
    raise last


# --------------------------------------------------------------------------------------------- profiling


def pick_label_columns(schema):
    return [c for c in schema if norm(c) in LABEL_NAMES]


def class_distribution(lf, col):
    df = collect(lf.group_by(col).agg(pl.len().alias("n"))).sort("n", descending=True)
    return [("<null>" if v is None else str(v), int(n)) for v, n in df.iter_rows()]


def column_stats(lf, schema):
    exprs = []
    for c, dt in schema.items():
        col = pl.col(c)
        exprs.append(col.null_count().alias(f"{c}\x00null"))
        exprs.append(col.approx_n_unique().alias(f"{c}\x00nuniq"))
        if dt.is_float():
            exprs.append(col.is_nan().sum().alias(f"{c}\x00nan"))
            exprs.append(col.is_infinite().sum().alias(f"{c}\x00inf"))
        if dt.is_numeric():
            exprs.append(col.filter(col.is_finite() if dt.is_float() else col.is_not_null()).min().alias(f"{c}\x00min"))
            exprs.append(col.filter(col.is_finite() if dt.is_float() else col.is_not_null()).max().alias(f"{c}\x00max"))
    row = collect(lf.select(exprs)).row(0, named=True)
    stats = {c: {} for c in schema}
    for k, v in row.items():
        c, what = k.split("\x00")
        if isinstance(v, float) and not math.isfinite(v):
            v = None
        stats[c][what] = v.item() if hasattr(v, "item") else v
    return stats


def row_hashes(lf, n_rows, feature_cols, label_col):
    """Per-row 64-bit hashes of (all columns), (feature columns) and the label, computed in batches."""
    all_cols = lf.collect_schema().names()
    full, feat, lab = [], [], []
    for off in range(0, n_rows, CHUNK_ROWS):
        exprs = [pl.struct([pl.col(c) for c in all_cols]).hash().alias("full"),
                 pl.struct([pl.col(c) for c in feature_cols]).hash().alias("feat")]
        if label_col:
            exprs.append(pl.col(label_col).cast(pl.String).hash().alias("lab"))
        df = lf.slice(off, CHUNK_ROWS).select(exprs).collect()
        full.append(df["full"].to_numpy())
        feat.append(df["feat"].to_numpy())
        if label_col:
            lab.append(df["lab"].to_numpy())
    cat = lambda xs: np.concatenate(xs) if xs else np.empty(0, dtype=np.uint64)  # noqa: E731
    return cat(full), cat(feat), (cat(lab) if label_col else None)


def duplicate_stats(full, feat, lab):
    n = len(full)
    out = {"rows": n,
           "exact_duplicates": int(n - len(np.unique(full))),
           "feature_duplicates": int(n - len(np.unique(feat)))}
    if lab is not None and n:
        g = (pl.DataFrame({"f": feat, "y": lab})
             .group_by("f").agg(pl.col("y").n_unique().alias("k"), pl.len().alias("n"))
             .filter(pl.col("k") > 1))
        out["conflicting_label_groups"] = g.height
        out["conflicting_label_rows"] = int(g["n"].sum()) if g.height else 0
    return out


def nf_identify(lf, schema, n_rows, classes, file_name):
    """Score the file against each NetFlow v3 fingerprint: attack classes, IP prefixes, row count."""
    found = {norm(c) for c, _ in classes}
    src, dst = "IPV4_SRC_ADDR", "IPV4_DST_ADDR"
    ip_exprs = []
    for key, fp in NF_V3.items():
        hit = pl.lit(False)
        for p in fp["ip_prefixes"]:
            hit = hit | pl.col(src).cast(pl.String).str.starts_with(p) | pl.col(dst).cast(pl.String).str.starts_with(p)
        ip_exprs.append(hit.mean().alias(key))
    ip_share = collect(lf.select(ip_exprs)).row(0, named=True)
    top_prefixes = collect(
        lf.select(pl.col(src).cast(pl.String).str.extract(r"^(\d+\.\d+)\.", 1).alias("p"))
        .group_by("p").agg(pl.len().alias("n"))
    ).sort("n", descending=True).head(5)
    scores = {}
    for key, fp in NF_V3.items():
        ref = {norm(c) for c in fp["classes"]}
        jacc = len(found & ref) / len(found | ref) if found | ref else 0.0
        ipv = float(ip_share[key] or 0.0)
        rowv = max(0.0, 1.0 - abs(math.log10(max(n_rows, 1) / fp["rows"])))
        scores[key] = {"class_jaccard": round(jacc, 3), "ip_prefix_share": round(ipv, 3),
                       "row_count_match": round(rowv, 3), "score": round(0.6 * jacc + 0.25 * ipv + 0.15 * rowv, 3)}
    ranked = sorted(scores, key=lambda k: scores[k]["score"], reverse=True)
    best, second = ranked[0], ranked[1]
    margin = scores[best]["score"] - scores[second]["score"]
    confidence = ("high" if scores[best]["score"] >= 0.7 and margin >= 0.3
                  else "medium" if margin >= 0.15 else "low")
    fname = norm(file_name)
    name_hint = next((k for k, fp in NF_V3.items() if any(t in fname for t in fp["name_tokens"])), None)
    return {"verdict": best, "confidence": confidence, "margin": round(margin, 3), "scores": scores,
            "filename_hint": name_hint, "agrees_with_filename": None if name_hint is None else name_hint == best,
            "top_src_ip_prefixes": [(p, int(n)) for p, n in top_prefixes.iter_rows()],
            "unmatched_classes": sorted(c for c, _ in classes if norm(c) not in {norm(x) for x in NF_V3[best]["classes"]})}


def profile(path_for_scan, meta, hash_store):
    lf = pl.scan_parquet(path_for_scan)
    schema = dict(lf.collect_schema())
    n_rows = int(collect(lf.select(pl.len())).item())
    log(f"  {n_rows:,} rows x {len(schema)} cols")
    stats = column_stats(lf, schema)
    label_cols = pick_label_columns(schema)
    dists = {c: class_distribution(lf, c) for c in label_cols}
    # Most granular label column (most classes) drives the conflicting-label check.
    main_label = max(label_cols, key=lambda c: len(dists[c])) if label_cols else None
    crosstab = None
    if len(label_cols) >= 2:
        df = collect(lf.group_by(label_cols).agg(pl.len().alias("n"))).sort("n", descending=True)
        crosstab = {"columns": label_cols, "rows": [[str(x) for x in r[:-1]] + [int(r[-1])] for r in df.iter_rows()]}
    identifiers = [c for c in schema if norm(c) in IDENTIFIER_NAMES]
    feature_cols = [c for c in schema if c not in identifiers and c not in label_cols]
    log("  hashing rows for duplicates")
    full, feat, lab = row_hashes(lf, n_rows, feature_cols, main_label)
    dups = duplicate_stats(full, feat, lab)
    hash_store.append((meta, full, feat, lab))
    nf = None
    if NF_KEY_COLUMNS <= set(schema):
        nf = nf_identify(lf, schema, n_rows, dists.get(main_label, []), meta["file"])
    return {
        **meta,
        "rows": n_rows,
        "n_columns": len(schema),
        "columns": [{"name": c, "dtype": str(dt), **stats[c]} for c, dt in schema.items()],
        "label_columns": label_cols,
        "main_label": main_label,
        "class_distribution": {c: [{"class": k, "count": n, "pct": round(pct(n, n_rows), 4)} for k, n in d]
                               for c, d in dists.items()},
        "label_crosstab": crosstab,
        "identifier_columns": identifiers,
        "duplicates": dups,
        "nf_v3": nf,
        "_schema": [(c, str(dt)) for c, dt in schema.items()],
    }


# --------------------------------------------------------------------------------------------- schema comparison


def schema_diff(a, b):
    an, bn = dict(a), dict(b)
    na = {norm(c): c for c in an}
    nb = {norm(c): c for c in bn}
    return {
        "only_in_a": [na[k] for k in na if k not in nb],
        "only_in_b": [nb[k] for k in nb if k not in na],
        "spelled_differently": [[na[k], nb[k]] for k in na if k in nb and na[k] != nb[k]],
        "dtype_mismatch": [[na[k], an[na[k]], bn[nb[k]]] for k in na if k in nb and an[na[k]] != bn[nb[k]]],
        "same_order": [c for c in an] == [c for c in bn],
    }


# --------------------------------------------------------------------------------------------- main


def discover():
    data, aux, zips = [], [], []
    for p in sorted(INPUT.rglob("*")):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext == ".zip":
            zips.append(p)
        elif ext in (".csv", ".parquet") and p.stat().st_size > AUX_MAX_BYTES:
            data.append(p)
        else:
            aux.append(p)
    return data, aux, zips


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    log(f"polars {pl.__version__}, collect kwargs {STREAM}, input {INPUT}")
    log(f"free disk in {TMP}: {human(shutil.disk_usage(TMP).free)}")
    data, aux, zips = discover()
    log(f"{len(data)} data files, {len(zips)} zip archives, {len(aux)} auxiliary files")

    # Each job: (display path, dataset, opener) where opener yields (path to read, size info).
    jobs = [(str(p.relative_to(INPUT)), dataset_of(p), p, None) for p in data]
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            for info in zf.infolist():
                if info.filename.lower().endswith((".csv", ".parquet")) and info.file_size > AUX_MAX_BYTES:
                    jobs.append((f"{z.relative_to(INPUT)}!{info.filename}", dataset_of(z), z, info))

    profiles, failures, hash_store = [], [], []
    for i, (disp, ds, path, zinfo) in enumerate(jobs, 1):
        log(f"[{i}/{len(jobs)}] {disp}")
        extracted = None
        try:
            if zinfo is not None:
                extracted = TMP / "zip" / Path(zinfo.filename).name
                extracted.parent.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(path) as zf, zf.open(zinfo) as src, open(extracted, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 24)
                src_path, size = extracted, {"size_bytes": zinfo.compress_size, "uncompressed_bytes": zinfo.file_size}
            else:
                src_path, size = path, {"size_bytes": path.stat().st_size}
            meta = {"path": disp, "file": Path(disp.split("!")[-1]).name, "source_dataset": ds,
                    "format": src_path.suffix.lower().lstrip("."), **size}
            if meta["format"] == "csv":
                pq = TMP / "csv_as_parquet.parquet"
                log("  converting CSV to temporary parquet")
                meta["dtype_source"] = csv_to_parquet(src_path, pq)
                meta["tmp_parquet_bytes"] = pq.stat().st_size
                scan = pq
            else:
                meta["dtype_source"] = "parquet schema"
                scan = src_path
            profiles.append(profile(scan, meta, hash_store))
        except Exception as e:  # noqa: BLE001 - one bad file must not lose the others
            log(f"  FAILED: {type(e).__name__}: {e}")
            failures.append({"path": disp, "error": f"{type(e).__name__}: {e}"})
        finally:
            for f in (extracted, TMP / "csv_as_parquet.parquet"):
                if f is not None and f.exists():
                    f.unlink()

    # Dataset name used for grouping: the identified NetFlow v3 variant, else the Kaggle dataset slug.
    for p in profiles:
        p["dataset"] = p["nf_v3"]["verdict"] if p["nf_v3"] else p["source_dataset"]

    # Schema groups: identical ordered column names. dtypes are compared within a group but do not split it,
    # because the dhoogla parquet files downcast each file's integers/floats independently.
    groups = {}
    for p in profiles:
        key = tuple(c for c, _ in p["_schema"])
        groups.setdefault(key, []).append(p)
    group_list = []
    for gi, (key, members) in enumerate(sorted(groups.items(), key=lambda kv: kv[1][0]["path"]), 1):
        gid = f"S{gi}"
        for m in members:
            m["schema_group"] = gid
        dtypes = [sorted({dict(m["_schema"])[c] for m in members}) for c in key]
        group_list.append({"id": gid, "n_columns": len(key),
                           "columns": [[c, "|".join(d)] for c, d in zip(key, dtypes)],
                           "n_columns_with_varying_dtype": sum(len(d) > 1 for d in dtypes),
                           "datasets": sorted({m["dataset"] for m in members}),
                           "files": [m["path"] for m in members]})
    diffs = []
    for a in range(len(group_list)):
        for b in range(a + 1, len(group_list)):
            ga, gb = group_list[a], group_list[b]
            d = schema_diff(ga["columns"], gb["columns"])
            diffs.append({"a": ga["id"], "b": gb["id"], **d})

    # Dataset-level duplicates (across files of the same dataset) and class distributions.
    datasets = {}
    by_ds = defaultdict(list)
    for meta, full, feat, lab in hash_store:
        by_ds[next(p["dataset"] for p in profiles if p["path"] == meta["path"])].append((full, feat, lab))
    for ds, parts in sorted(by_ds.items()):
        files = [p for p in profiles if p["dataset"] == ds]
        full = np.concatenate([x[0] for x in parts])
        feat = np.concatenate([x[1] for x in parts])
        labs = [x[2] for x in parts]
        lab = np.concatenate(labs) if all(l is not None for l in labs) else None
        dist = defaultdict(lambda: defaultdict(int))
        for p in files:
            for col, rows in p["class_distribution"].items():
                for r in rows:
                    dist[col][r["class"]] += r["count"]
        n = sum(p["rows"] for p in files)
        datasets[ds] = {
            "files": [p["path"] for p in files],
            "rows": n,
            "schema_groups": sorted({p["schema_group"] for p in files}),
            "duplicates_across_files": duplicate_stats(full, feat, lab),
            "class_distribution": {c: [{"class": k, "count": v, "pct": round(pct(v, n), 4)}
                                       for k, v in sorted(d.items(), key=lambda kv: -kv[1])]
                                   for c, d in dist.items()},
        }
    del hash_store, by_ds

    aux_info = []
    seen = {}
    for p in aux:
        rec = {"path": str(p.relative_to(INPUT)), "size_bytes": p.stat().st_size}
        if p.stat().st_size <= TEXT_MAX_BYTES:
            h = sha1_file(p)
            rec["sha1"] = h
            if h not in seen:
                try:
                    seen[h] = p.read_text(errors="replace")
                except Exception:  # noqa: BLE001
                    seen[h] = None
        aux_info.append(rec)

    write_outputs(profiles, failures, group_list, diffs, datasets, aux_info, seen)
    log(f"done; outputs in {OUT}")


# --------------------------------------------------------------------------------------------- output


def write_outputs(profiles, failures, groups, diffs, datasets, aux_info, texts):
    # label_distribution.csv: per file, then per dataset (file = ALL).
    with open(OUT / "label_distribution.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "file", "label_col", "class", "count", "pct"])
        for p in profiles:
            for col, rows in p["class_distribution"].items():
                for r in rows:
                    w.writerow([p["dataset"], p["path"], col, r["class"], r["count"], f"{r['pct']:.4f}"])
        for ds, d in datasets.items():
            for col, rows in d["class_distribution"].items():
                for r in rows:
                    w.writerow([ds, "ALL", col, r["class"], r["count"], f"{r['pct']:.4f}"])

    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.time() - T0, 1),
        "polars_version": pl.__version__,
        "input_root": str(INPUT),
        "files": [{k: v for k, v in p.items() if not k.startswith("_")} for p in profiles],
        "failures": failures,
        "schema_groups": groups,
        "schema_diffs": diffs,
        "datasets": datasets,
        "auxiliary_files": aux_info,
    }
    (OUT / "eda_summary.json").write_text(json.dumps(summary, indent=1, default=str))

    L = []
    add = L.append
    rule = "=" * 100
    add(rule)
    add("NIDS cross-domain EDA report")
    add(f"generated {summary['generated_utc']} | polars {pl.__version__} | runtime {summary['runtime_seconds']} s")
    add(rule)

    add("\n1. FILES")
    add(f"{'#':>3}  {'dataset':<24} {'file':<58} {'size':>10} {'rows':>12} {'cols':>4} {'grp':>4}")
    for i, p in enumerate(profiles, 1):
        add(f"{i:>3}  {p['dataset']:<24} {p['file'][:58]:<58} {human(p['size_bytes']):>10} "
            f"{p['rows']:>12,} {p['n_columns']:>4} {p['schema_group']:>4}")
    if failures:
        add("\nFAILED FILES:")
        for f in failures:
            add(f"  {f['path']}: {f['error']}")

    add("\n\n2. DATASET TOTALS (duplicates counted across all files of a dataset)")
    for ds, d in datasets.items():
        dup = d["duplicates_across_files"]
        add(f"\n{ds}: {len(d['files'])} files, {d['rows']:,} rows, schema groups {', '.join(d['schema_groups'])}")
        add(f"  exact duplicate rows      {dup['exact_duplicates']:>12,}  ({pct(dup['exact_duplicates'], dup['rows']):.2f}%)")
        add(f"  feature duplicate rows    {dup['feature_duplicates']:>12,}  ({pct(dup['feature_duplicates'], dup['rows']):.2f}%)")
        if "conflicting_label_groups" in dup:
            add(f"  conflicting-label groups  {dup['conflicting_label_groups']:>12,}  covering "
                f"{dup['conflicting_label_rows']:,} rows ({pct(dup['conflicting_label_rows'], dup['rows']):.2f}%)")
        garbled = sorted({r["class"] for rows in d["class_distribution"].values() for r in rows if "�" in r["class"]})
        if garbled:
            add(f"  WARNING: class names containing U+FFFD (encoding damage in the source): {garbled}")
        for col, rows in d["class_distribution"].items():
            add(f"  class distribution [{col}] ({len(rows)} classes):")
            for r in rows:
                add(f"    {r['class'][:40]:<40} {r['count']:>12,}  {r['pct']:>8.4f}%")

    add("\n\n3. PER-FILE DETAILS")
    add("Duplicates: exact = all columns; feature = excluding label and identifier columns; conflicting = "
        "identical features with more than one value of the most granular label column.")
    for i, p in enumerate(profiles, 1):
        add(f"\n--- [{i}] {p['path']}")
        size = human(p["size_bytes"])
        if "uncompressed_bytes" in p:
            size += f" zipped / {human(p['uncompressed_bytes'])} uncompressed"
        add(f"dataset {p['dataset']} (Kaggle source {p['source_dataset']}) | {p['format']} {size} | "
            f"{p['rows']:,} rows x {p['n_columns']} cols | schema group {p['schema_group']} | dtypes: {p['dtype_source']}")
        cols = p["columns"]
        nulls = [(c["name"], c["null"]) for c in cols if c.get("null")]
        nans = [(c["name"], c["nan"]) for c in cols if c.get("nan")]
        infs = [(c["name"], c["inf"]) for c in cols if c.get("inf")]
        const = [c["name"] for c in cols if c.get("nuniq") == 1 and not c.get("null")]
        fmt = lambda xs: ", ".join(f"{n}={v:,}" for n, v in xs)  # noqa: E731
        add(f"nulls: {sum(v for _, v in nulls):,} in {len(nulls)} columns" + (f" -> {fmt(nulls)}" if nulls else ""))
        add(f"NaN:   {sum(v for _, v in nans):,} in {len(nans)} columns" + (f" -> {fmt(nans)}" if nans else ""))
        add(f"inf:   {sum(v for _, v in infs):,} in {len(infs)} columns" + (f" -> {fmt(infs)}" if infs else ""))
        add(f"constant columns ({len(const)}): {', '.join(const) if const else '-'}")
        neg = [(c["name"], c["min"]) for c in cols if isinstance(c.get("min"), (int, float)) and c["min"] < 0
               and c["name"] not in p["label_columns"]]
        if neg:
            add(f"columns with negative values ({len(neg)}): " + ", ".join(f"{n} (min {v:g})" for n, v in neg))
        dup = p["duplicates"]
        add(f"identifier columns excluded from feature duplicates: {', '.join(p['identifier_columns']) or '-'}")
        line = (f"duplicates: exact {dup['exact_duplicates']:,} ({pct(dup['exact_duplicates'], dup['rows']):.2f}%) | "
                f"feature {dup['feature_duplicates']:,} ({pct(dup['feature_duplicates'], dup['rows']):.2f}%)")
        if "conflicting_label_groups" in dup:
            line += (f" | conflicting-label groups {dup['conflicting_label_groups']:,} "
                     f"({dup['conflicting_label_rows']:,} rows)")
        add(line)
        add(f"label columns: {', '.join(p['label_columns']) or 'NONE FOUND'}")
        for col, rows in p["class_distribution"].items():
            add(f"  [{col}] {len(rows)} classes")
            for r in rows:
                add(f"    {r['class'][:40]:<40} {r['count']:>12,}  {r['pct']:>8.4f}%")
        if p["label_crosstab"]:
            ct = p["label_crosstab"]
            add(f"  crosstab {' x '.join(ct['columns'])}:")
            for r in ct["rows"]:
                add(f"    {' | '.join(x[:30] for x in r[:-1]):<50} {r[-1]:>12,}")
        if p["nf_v3"]:
            nf = p["nf_v3"]
            add(f"NetFlow v3 identification: {nf['verdict']} (confidence {nf['confidence']}, margin {nf['margin']}); "
                f"filename hint {nf['filename_hint']} -> agrees: {nf['agrees_with_filename']}")

    add("\n\n4. SCHEMA GROUPS (identical ordered column names; 'A|B' = dtype differs between files of the group)")
    for g in groups:
        add(f"\n[{g['id']}] {g['n_columns']} columns | datasets: {', '.join(g['datasets'])} | {len(g['files'])} files | "
            f"{g['n_columns_with_varying_dtype']} columns with file-dependent dtype")
        for f in g["files"]:
            add(f"    {f}")
        add("  columns (position, name, dtype):")
        for j, (c, dt) in enumerate(g["columns"]):
            add(f"    {j:>3}  {c:<45} {dt}")

    add("\n\n5. SCHEMA DIFFERENCES BETWEEN GROUPS (names matched case/space/punctuation-insensitively)")
    for d in diffs:
        add(f"\n{d['a']} vs {d['b']}: same column order: {d['same_order']}")
        for k, title in (("only_in_a", f"only in {d['a']}"), ("only_in_b", f"only in {d['b']}")):
            add(f"  {title} ({len(d[k])}): {', '.join(d[k]) or '-'}")
        add(f"  spelled differently ({len(d['spelled_differently'])}): "
            + (", ".join(f"{a!r}~{b!r}" for a, b in d["spelled_differently"]) or "-"))
        add(f"  dtype mismatches ({len(d['dtype_mismatch'])}): "
            + (", ".join(f"{c} {x}->{y}" for c, x, y in d["dtype_mismatch"]) or "-"))
    # Positional alignment helps map CICFlowMeter 2017 vs 2018 names that differ beyond spelling.
    cic = [g for g in groups if set(g["datasets"]) & {"cicids2017", "csecicids2018"}]
    for a in range(len(cic)):
        for b in range(a + 1, len(cic)):
            ga, gb = cic[a], cic[b]
            if set(ga["datasets"]) == set(gb["datasets"]):
                continue
            add(f"\nPositional alignment {ga['id']} ({', '.join(ga['datasets'])}) vs {gb['id']} ({', '.join(gb['datasets'])}):")
            n = max(len(ga["columns"]), len(gb["columns"]))
            for j in range(n):
                ca = ga["columns"][j][0] if j < len(ga["columns"]) else ""
                cb = gb["columns"][j][0] if j < len(gb["columns"]) else ""
                add(f"    {j:>3}  {ca:<40} {cb:<40} {'' if norm(ca) == norm(cb) else '*'}")

    add("\n\n6. NETFLOW v3 IDENTIFICATION (score = 0.6 class Jaccard + 0.25 IP-prefix share + 0.15 row-count match)")
    for p in profiles:
        nf = p["nf_v3"]
        if not nf:
            continue
        add(f"\n{p['path']}")
        add(f"  verdict: {nf['verdict']}  confidence: {nf['confidence']}  margin: {nf['margin']}")
        add(f"  filename hint: {nf['filename_hint']}  agrees with content: {nf['agrees_with_filename']}")
        for k, s in nf["scores"].items():
            add(f"    {k:<24} score {s['score']:.3f} | classes {s['class_jaccard']:.3f} | "
                f"IP prefixes {s['ip_prefix_share']:.3f} | rows {s['row_count_match']:.3f}")
        add(f"  top source /16 prefixes: {', '.join(f'{a}.x.x ({n:,})' for a, n in nf['top_src_ip_prefixes'])}")
        add(f"  classes not in the {nf['verdict']} fingerprint: {', '.join(nf['unmatched_classes']) or '-'}")

    add("\n\n7. AUXILIARY FILES (not profiled)")
    for a in aux_info:
        add(f"  {a['path']}  {human(a['size_bytes'])}")
    shown = set()
    for a in aux_info:
        h = a.get("sha1")
        if h and h not in shown and texts.get(h):
            shown.add(h)
            add(f"\n--- {a['path']} (identical copies elsewhere omitted)")
            add(texts[h].rstrip())

    (OUT / "eda_report.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
