"""Cleaning + harmonisation kernel for scenario A (dhoogla CIC-IDS2017/2018) and scenario B (UQ NetFlow v3).

All rules come from configs/harmonization.yaml. scripts/build_kernel.py embeds that file into the pushed copy
of this script (CONFIG_YAML below); run locally, the script reads it from the repository (or CLEAN_CONFIG).

Writes to /kaggle/working/clean/: one parquet per dataset (features as Float32 + label, attack, family),
cleaning_report.txt, cleaning_summary.json and harmonization.yaml (the exact rules used).
Later kernels attach the output with kernel_sources and should check the SHA-256 values in the summary.

EDA_INPUT-style overrides for the smoke test: CLEAN_INPUT, CLEAN_OUT, CLEAN_TMP, CLEAN_CONFIG.
"""
import fnmatch
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import yaml

CONFIG_YAML = None  # @@EMBED_CONFIG@@ (replaced by scripts/build_kernel.py)

INPUT = Path(os.environ.get("CLEAN_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("CLEAN_OUT", "/kaggle/working/clean"))
TMP = Path(os.environ.get("CLEAN_TMP", "/tmp/clean"))
CHUNK_ROWS = 2_000_000
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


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


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config():
    if CONFIG_YAML is not None:
        text = CONFIG_YAML
    else:
        default = Path(__file__).resolve().parents[2] / "configs" / "harmonization.yaml"
        text = Path(os.environ.get("CLEAN_CONFIG", default)).read_text()
    return yaml.safe_load(text), text


CFG, CFG_TEXT = load_config()
COMMON = CFG["common"]
SEEDS = COMMON["hash_seeds"]


def find_files(slug, pattern):
    name = slug.split("/")[-1]
    return sorted(p for p in INPUT.rglob(pattern) if p.is_file() and name in p.relative_to(INPUT).parts)


def family_mapping(classes, families, default=None):
    """class -> family by exact/wildcard match (case-sensitive). Returns (mapping, unmatched classes)."""
    mapping, unmatched = {}, []
    for c in classes:
        hits = [f for f, pats in families.items() if f != "default" and any(fnmatch.fnmatchcase(c, p) for p in pats)]
        if len(hits) > 1:
            raise ValueError(f"class {c!r} matches several families: {hits}")
        if hits:
            mapping[c] = hits[0]
        elif default is not None:
            mapping[c] = default
        else:
            unmatched.append(c)
    return mapping, unmatched


def counts(df, key):
    return {r[0]: int(r[1]) for r in df.select([key, "n"]).iter_rows()}


def float32_features(feats):
    # x + 0.0 turns -0.0 into 0.0, so equal values always hash equally.
    zero = pl.lit(0.0, dtype=pl.Float32)
    return [(pl.col(c).cast(pl.Float32) + zero).alias(c) for c in feats]


def nonfinite_count(lf, feats):
    return int(collect(lf.select(pl.any_horizontal([~pl.col(c).is_finite() for c in feats]).sum())).item() or 0)


# --------------------------------------------------------------------------------------------- dedup + conflicts


def finish(ds, stage_path, feats, classes):
    """Exact-duplicate and conflicting-label removal on the Float32 stage file, then write the final parquet.

    classes: per-class bookkeeping dict, updated in place.
    """
    # Rows are identified by their position in the stage file (explicit index), so the keep-mask never depends
    # on the order in which the engine returns rows.
    lf = pl.scan_parquet(stage_path).with_row_index("i")
    n = int(collect(lf.select(pl.len())).item())
    log(f"  {ds}: hashing {n:,} rows ({len(feats)} features)")
    struct = pl.struct([pl.col(c) for c in feats])
    keys = collect(lf.select(pl.col("i"), struct.hash(seed=SEEDS[0]).alias("h1"),
                             struct.hash(seed=SEEDS[1]).alias("h2"), pl.col("attack"))).sort("i")

    groups = keys.group_by(["h1", "h2"]).agg(pl.col("attack").n_unique().alias("k"), pl.len().alias("n"))
    conflict = groups.filter(pl.col("k") > 1).select(["h1", "h2"])
    before = keys.join(conflict, on=["h1", "h2"], how="semi").group_by("attack").agg(pl.len().alias("n"))
    dedup = keys.unique(subset=["h1", "h2", "attack"], keep="first", maintain_order=True)
    after = dedup.join(conflict, on=["h1", "h2"], how="semi").group_by("attack").agg(pl.len().alias("n"))
    n_by_class_before = counts(keys.group_by("attack").agg(pl.len().alias("n")), "attack")
    n_by_class_dedup = counts(dedup.group_by("attack").agg(pl.len().alias("n")), "attack")
    for c, v in n_by_class_before.items():
        classes[c]["duplicates"] = v - n_by_class_dedup.get(c, 0)
    for c, v in counts(before, "attack").items():
        classes[c]["conflict_rows_before_dedup"] = v
    for c, v in counts(after, "attack").items():
        classes[c]["conflict_rows_removed"] = v

    keep = dedup.join(conflict, on=["h1", "h2"], how="anti")["i"].to_numpy()
    mask = np.zeros(n, dtype=bool)
    mask[keep] = True
    stats = {
        "rows_in": n,
        "unique_feature_vectors": groups.height,
        "duplicates_removed": n - dedup.height,
        "conflict_groups": conflict.height,
        "conflict_rows_before_dedup": int(before["n"].sum()) if before.height else 0,
        "conflict_rows_removed": int(after["n"].sum()) if after.height else 0,
    }
    del keys, groups, dedup, before, after

    parts = []
    for off in range(0, n, CHUNK_ROWS):
        chunk = lf.slice(off, CHUNK_ROWS).collect()
        parts.append(chunk.filter(pl.Series(mask[chunk["i"].to_numpy()])).drop("i"))
    final = pl.concat(parts) if parts else lf.head(0).collect().drop("i")
    del parts
    if final.height != int(mask.sum()):
        raise AssertionError(f"{ds}: wrote {final.height} rows, expected {int(mask.sum())}")

    # Verification on the written data: no duplicate feature vectors (every survivor is unique on
    # features alone, since conflicts were removed and duplicates collapsed), no non-finite values.
    h = final.select(pl.struct([pl.col(c) for c in feats]).hash(seed=SEEDS[0]).alias("h"),
                     pl.struct([pl.col(c) for c in feats]).hash(seed=SEEDS[1]).alias("g"))
    stats["verify_unique_feature_vectors"] = h.n_unique() == final.height
    stats["verify_nonfinite_values"] = nonfinite_count(final.lazy(), feats)
    del h

    # meta_* columns are never features: verify that the data without them is the previous baseline, byte for byte.
    meta = [c for c in final.columns if c.startswith("meta_")]
    core = final.drop(meta)
    probe = TMP / f"{ds}_without_meta.parquet"
    core.write_parquet(probe, compression="zstd", statistics=True)
    expected = CFG.get("verify_against", {}).get("sha256_without_meta", {}).get(ds)
    got = sha256_file(probe)
    probe.unlink()
    stats["sha256_without_meta"] = got
    stats["identical_to_previous"] = None if expected is None else got == expected
    # Order-independent fingerprint of the non-meta content, for comparisons across writer versions.
    rows = core.select(pl.struct(pl.all()).hash(seed=SEEDS[0]).alias("h"))["h"].sort().to_numpy()
    stats["content_fingerprint"] = sha256_bytes(rows.tobytes())
    del core, rows
    stats["meta"] = {}
    for c in meta:
        col = final[c]
        m = {"dtype": str(col.dtype), "nulls": int(col.null_count())}
        if col.dtype.is_numeric():
            m.update({"min": int(col.min()), "max": int(col.max())} if col.null_count() < final.height else {})
        else:
            m["distinct"] = int(col.n_unique())
        stats["meta"][c] = m
    log(f"  {ds}: identical to v{CFG.get('verify_against', {}).get('version')} without meta: "
        f"{stats['identical_to_previous']}")

    out = OUT / f"{ds}.parquet"
    final.write_parquet(out, compression="zstd", statistics=True)
    dist = final.group_by(["attack", "family", "label"]).agg(pl.len().alias("n"))
    for a, _, _, v in dist.iter_rows():
        classes[a]["final"] += int(v)
    fam = final.group_by("family").agg(pl.len().alias("n")).sort("n", descending=True)
    lab = final.group_by("label").agg(pl.len().alias("n")).sort("label")
    stats.update({
        "rows_out": final.height,
        "file": out.name,
        "bytes": out.stat().st_size,
        "sha256": sha256_file(out),
        "columns": final.columns,
        "family_distribution": {f: int(v) for f, v in fam.iter_rows()},
        "label_distribution": {str(k): int(v) for k, v in lab.iter_rows()},
    })
    log(f"  {ds}: wrote {out.name}: {final.height:,} rows, sha256 {stats['sha256'][:12]}")
    del final
    return stats


def known_invalid(ds, d, raw_by_class):
    """Classes listed under the dataset's known_invalid_classes; every one must exist in the data."""
    invalid = d.get("known_invalid_classes", [])
    missing = [c for c in invalid if c not in raw_by_class]
    if missing:
        raise ValueError(f"{ds}: known_invalid_classes not found in the data: {missing}")
    return invalid


def new_class_row(family):
    return {"family": family, "raw": 0, "invalid_class": 0, "dropped_class": 0, "negative": 0, "duplicates": 0,
            "conflict_rows_before_dedup": 0, "conflict_rows_removed": 0, "final": 0}


# --------------------------------------------------------------------------------------------- scenario A


def scan_a(slug, pattern, class_col):
    files = find_files(slug, pattern)
    if not files:
        raise FileNotFoundError(f"no {pattern} files for {slug} under {INPUT}")
    lfs, feats = [], None
    for f in files:
        lf = pl.scan_parquet(f)
        names = [c for c in lf.collect_schema().names() if c != class_col]
        if feats is None:
            feats = names
        elif names != feats:
            raise ValueError(f"{f.name}: column list differs from {files[0].name}")
        # The dhoogla files store each column with a per-file dtype; Float64 is lossless for all of them.
        lfs.append(lf.select([pl.col(c).cast(pl.Float64) for c in feats]
                             + [pl.col(class_col).cast(pl.String).alias("attack"), pl.lit(f.name).alias("source_file")]))
    return pl.concat(lfs, how="vertical"), feats, files


def redundancy_check(lf_all, pairs, exceptions):
    exprs = [pl.len().alias("rows")]
    for drop, keep in pairs.items():
        a, b = pl.col(drop), pl.col(keep)
        exprs += [(a.cast(pl.Float32) != b.cast(pl.Float32)).sum().alias(f"{drop}\x00f32"),
                  (a != b).sum().alias(f"{drop}\x00raw"),
                  (a - b).abs().max().alias(f"{drop}\x00maxdiff")]
    row = collect(lf_all.select(exprs)).row(0, named=True)
    out = {}
    for drop, keep in pairs.items():
        m32, mraw = int(row[f"{drop}\x00f32"]), int(row[f"{drop}\x00raw"])
        r = {"equals": keep, "rows": int(row["rows"]), "mismatch_float32": m32, "mismatch_raw": mraw,
             "max_abs_diff": float(row[f"{drop}\x00maxdiff"] or 0.0), "dropped": m32 == 0, "exception": None}
        if m32 and drop in exceptions:
            ex = exceptions[drop]
            r["dropped"] = True
            r["exception"] = {**ex, "matches_observed": ex["mismatch_rows"] == m32 and ex["of_rows"] == r["rows"]}
        out[drop] = r
    return out


def scenario_a():
    A = CFG["scenario_a"]
    class_col = A["class_column"]
    scans = {ds: scan_a(d["kaggle"], d["files"], class_col) for ds, d in A["datasets"].items()}
    feats_all = next(iter(scans.values()))[1]
    for ds, (_, f, _) in scans.items():
        if f != feats_all:
            raise ValueError(f"{ds}: feature columns differ between scenario A datasets")
    for c in A["drop_constant_columns"] + list(A["drop_redundant_columns"]) + A["drop_negative_rows"]:
        if c not in feats_all:
            raise KeyError(f"configured column {c!r} not found in scenario A data")

    log("A: redundancy check on cic2017 + cic2018")
    exceptions = A.get("redundant_column_exceptions", {})
    for c in exceptions:
        if c not in A["drop_redundant_columns"]:
            raise KeyError(f"redundant_column_exceptions: {c!r} is not in drop_redundant_columns")
    redundancy = redundancy_check(pl.concat([s[0] for s in scans.values()]), A["drop_redundant_columns"], exceptions)
    dropped_cols = A["drop_constant_columns"] + [c for c, r in redundancy.items() if r["dropped"]]
    feats = [c for c in feats_all if c not in dropped_cols]
    neg_cols = A["drop_negative_rows"]
    any_neg = pl.any_horizontal([pl.col(c) < 0 for c in neg_cols])

    results = {}
    for ds, (lf, _, files) in scans.items():
        log(f"A: {ds} ({len(files)} files)")
        rec = {"source_files": [str(f.relative_to(INPUT)) for f in files], "steps": []}
        raw = collect(lf.group_by(["source_file", "attack"]).agg(pl.len().alias("n")))
        rec["steps"].append(("raw", int(raw["n"].sum())))

        # fix_class_names
        fixed = pl.col("attack")
        for rule in A["fix_class_names"]:
            fixed = fixed.str.replace_all(rule["find"], rule["replace"], literal=True)
        renames = {}
        for name in sorted(raw["attack"].unique().to_list()):
            new = name
            for rule in A["fix_class_names"]:
                new = new.replace(rule["find"], rule["replace"])
            if new != name:
                renames[name] = new
        rec["class_renames"] = renames
        lf = lf.with_columns(fixed.alias("attack"))
        raw = raw.with_columns(pl.col("attack").replace(renames))
        raw_by_class = counts(raw.group_by("attack").agg(pl.col("n").sum()), "attack")
        d_cfg = A["datasets"][ds]
        rec["report_notes"] = d_cfg.get("report_notes", [])

        # drop_known_invalid_classes
        invalid = known_invalid(ds, d_cfg, raw_by_class)
        rec["known_invalid_classes"] = invalid
        rec["invalid_classes_by_file"] = [
            {"file": f, "class": a, "rows": int(n)}
            for f, a, n in raw.filter(pl.col("attack").is_in(invalid)).sort(["source_file", "attack"]).iter_rows()]
        lf = lf.filter(~pl.col("attack").is_in(invalid))
        rec["steps"].append(("drop_known_invalid_classes",
                             rec["steps"][-1][1] - sum(raw_by_class[c] for c in invalid)))

        # drop_classes + family mapping
        drop = A["drop_classes"]
        kept_classes = [c for c in raw_by_class if c not in drop and c not in invalid]
        fam_map, unmatched = family_mapping(kept_classes, A["families"])
        if unmatched:
            raise ValueError(f"{ds}: classes with no family in harmonization.yaml: {unmatched}")
        rec["family_mapping"] = fam_map
        classes = {c: new_class_row(fam_map.get(c, "(invalid)" if c in invalid else "(dropped)")) for c in raw_by_class}
        for c, v in raw_by_class.items():
            classes[c]["raw"] = v
            if c in invalid:
                classes[c]["invalid_class"] = v
            elif c in drop:
                classes[c]["dropped_class"] = v
        rec["dropped_classes_by_file"] = [
            {"file": f, "class": a, "rows": int(n)}
            for f, a, n in raw.filter(pl.col("attack").is_in(drop)).sort(["source_file", "attack"]).iter_rows()]
        lf = lf.filter(~pl.col("attack").is_in(drop))
        rec["steps"].append(("drop_classes", rec["steps"][-1][1] - sum(classes[c]["dropped_class"] for c in classes)))

        # drop_columns (rows unchanged)
        lf = lf.drop(dropped_cols)
        rec["steps"].append(("drop_columns", rec["steps"][-1][1]))

        # drop_negative_rows: per rule and file, and per class (a row may break several rules)
        neg = collect(lf.group_by("source_file").agg(
            [(pl.col(c) < 0).sum().alias(c) for c in neg_cols] + [any_neg.sum().alias("__any")]
            + [pl.len().alias("__rows")])).sort("source_file")
        rec["negative_by_file"] = neg.to_dicts()
        neg_cls = collect(lf.filter(any_neg).group_by("attack").agg(pl.len().alias("n")))
        for c, v in counts(neg_cls, "attack").items():
            classes[c]["negative"] = v
        lf = lf.filter(~any_neg)
        rec["steps"].append(("drop_negative_rows", rec["steps"][-1][1] - int(neg["__any"].sum())))

        # cast + targets
        benign = A["benign_family"]
        lf = lf.select(float32_features(feats) + [
            (pl.col("attack").replace_strict(fam_map, return_dtype=pl.String) != benign).cast(pl.Int8).alias("label"),
            pl.col("attack"),
            pl.col("attack").replace_strict(fam_map, return_dtype=pl.String).alias("family"),
        ] + [pl.col(src).alias(dst) for src, dst in A.get("meta_columns", {}).items()])
        stage = TMP / f"{ds}_stage.parquet"
        lf.sink_parquet(stage)
        rec["nonfinite_after_cast"] = nonfinite_count(pl.scan_parquet(stage), feats)
        rec["steps"].append(("cast_float32", rec["steps"][-1][1]))

        rec["dedup"] = finish(ds, stage, feats, classes)
        stage.unlink()
        rec["steps"].append(("dedup", rec["steps"][-1][1] - rec["dedup"]["duplicates_removed"]))
        rec["steps"].append(("drop_conflicts", rec["steps"][-1][1] - rec["dedup"]["conflict_rows_removed"]))
        rec["classes"] = classes
        check_balance(ds, rec)
        results[ds] = rec
    return {"redundancy": redundancy, "dropped_columns": dropped_cols, "features": feats,
            "expected_feature_count": A["expected_feature_count"], "datasets": results}


# --------------------------------------------------------------------------------------------- scenario B


def scenario_b():
    B = CFG["scenario_b"]
    label_col, class_col = B["label_column"], B["class_column"]
    drop_cols = B["drop_columns"]
    fill_cols = B["fill_zero"]["columns"]
    results, feats_ref = {}, None
    for ds, d in B["datasets"].items():
        files = find_files(d["kaggle"], d["file"])
        if len(files) != 1:
            raise FileNotFoundError(f"{ds}: expected one {d['file']} under {INPUT}, found {len(files)}")
        path = files[0]
        log(f"B: {ds} ({path.name})")
        names = pl.scan_csv(path, n_rows=1).collect_schema().names()
        for c in drop_cols + fill_cols + [label_col, class_col]:
            if c not in names:
                raise KeyError(f"{ds}: configured column {c!r} not in {path.name}")
        feats = [c for c in names if c not in drop_cols and c not in (label_col, class_col)]
        if feats_ref is None:
            feats_ref = feats
        elif feats != feats_ref:
            raise ValueError(f"{ds}: feature columns differ from the first scenario B dataset")
        # Explicit types: every feature Float64, dropped columns as strings, so no type inference is involved.
        meta_map = B.get("meta_columns", {})
        overrides = ({c: pl.Float64 for c in feats} | {c: pl.String for c in drop_cols} | {class_col: pl.String}
                     | {c: pl.Int64 for c in meta_map})
        raw_path = TMP / f"{ds}_raw.parquet"
        log("  CSV -> temporary parquet")
        (pl.scan_csv(path, schema_overrides=overrides)
         .select([pl.col(c) for c in feats] + [pl.col(label_col).cast(pl.Int8).alias("label"),
                                                 pl.col(class_col).alias("attack")]
                 + [pl.col(src).alias(dst) for src, dst in meta_map.items()])
         .sink_parquet(raw_path))
        lf = pl.scan_parquet(raw_path)
        rec = {"source_file": str(path.relative_to(INPUT)), "steps": []}

        raw = collect(lf.group_by(["attack", "label"]).agg(pl.len().alias("n")))
        n_raw = int(raw["n"].sum())
        rec["steps"].append(("raw", n_raw))
        rec["label_attack_inconsistent_rows"] = int(
            raw.filter((pl.col("label") == 0) != (pl.col("attack") == "Benign"))["n"].sum())
        raw_by_class = counts(raw.group_by("attack").agg(pl.col("n").sum()), "attack")
        rec["report_notes"] = d.get("report_notes", [])
        invalid = known_invalid(ds, d, raw_by_class)
        rec["known_invalid_classes"] = invalid
        fmap_cfg = B["family_maps"][d["family_map"]]
        fam_map, _ = family_mapping([c for c in raw_by_class if c not in invalid], fmap_cfg,
                                    default=fmap_cfg["default"])
        rec["family_map"] = d["family_map"]
        rec["family_mapping"] = fam_map
        classes = {c: new_class_row(fam_map.get(c, "(invalid)")) for c in raw_by_class}
        for c, v in raw_by_class.items():
            classes[c]["raw"] = v
            if c in invalid:
                classes[c]["invalid_class"] = v

        # drop_known_invalid_classes (first step; the CSV was only converted to parquet so far)
        lf = lf.filter(~pl.col("attack").is_in(invalid))
        n_valid = n_raw - sum(raw_by_class[c] for c in invalid)
        rec["steps"].append(("drop_known_invalid_classes", n_valid))
        rec["steps"].append(("drop_columns", n_valid))

        # fill_zero: counts per column and value kind, before replacing
        fill = collect(lf.select(
            [pl.col(c).is_infinite().sum().alias(f"{c}\x00inf") for c in fill_cols]
            + [pl.col(c).is_nan().sum().alias(f"{c}\x00nan") for c in fill_cols]
            + [pl.col(c).is_null().sum().alias(f"{c}\x00null") for c in fill_cols]
            + [(~pl.col(c).is_finite() | pl.col(c).is_null()).sum().alias(f"{c}\x00any") for c in fill_cols]
            + [pl.any_horizontal([~pl.col(c).is_finite() | pl.col(c).is_null() for c in fill_cols]).sum().alias("__rows")]
        )).row(0, named=True)
        rec["fill_zero"] = {c: {k: int(fill[f"{c}\x00{k}"]) for k in ("inf", "nan", "null", "any")} for c in fill_cols}
        rec["fill_zero_rows_affected"] = int(fill["__rows"])
        others = [c for c in feats if c not in fill_cols]
        rec["nonfinite_in_other_features"] = int(collect(lf.select(
            pl.any_horizontal([~pl.col(c).is_finite() | pl.col(c).is_null() for c in others]).sum())).item() or 0)
        filled = [pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(0.0).alias(c) if c in fill_cols
                  else pl.col(c) for c in feats]
        rec["steps"].append(("fill_zero", n_valid))

        metas = [pl.col(dst) for dst in meta_map.values()]
        lf = lf.select(filled + [pl.col("label"), pl.col("attack")] + metas).select(float32_features(feats) + [
            pl.col("label"), pl.col("attack"),
            pl.col("attack").replace_strict(fam_map, return_dtype=pl.String).alias("family")] + metas)
        stage = TMP / f"{ds}_stage.parquet"
        lf.sink_parquet(stage)
        raw_path.unlink()
        rec["nonfinite_after_cast"] = nonfinite_count(pl.scan_parquet(stage), feats)
        rec["steps"].append(("cast_float32", n_valid))

        rec["dedup"] = finish(ds, stage, feats, classes)
        stage.unlink()
        rec["steps"].append(("dedup", rec["steps"][-1][1] - rec["dedup"]["duplicates_removed"]))
        rec["steps"].append(("drop_conflicts", rec["steps"][-1][1] - rec["dedup"]["conflict_rows_removed"]))
        rec["classes"] = classes
        check_balance(ds, rec)
        results[ds] = rec
    return {"dropped_columns": drop_cols, "features": feats_ref,
            "expected_feature_count": B["expected_feature_count"], "datasets": results}


def check_balance(ds, rec):
    """Row accounting must close: raw = invalid + dropped + negative + duplicates + conflicts + final, per class."""
    for c, r in rec["classes"].items():
        removed = (r["invalid_class"] + r["dropped_class"] + r["negative"] + r["duplicates"]
                   + r["conflict_rows_removed"])
        if r["raw"] != removed + r["final"]:
            raise AssertionError(f"{ds}/{c}: row accounting does not close: {r}")
    if rec["steps"][-1][1] != rec["dedup"]["rows_out"]:
        raise AssertionError(f"{ds}: step counts {rec['steps']} do not end at {rec['dedup']['rows_out']}")


# --------------------------------------------------------------------------------------------- report


def write_report(summary):
    L = []
    add = L.append
    rule = "=" * 110
    A, B = summary["scenario_a"], summary["scenario_b"]
    add(rule)
    add("Cleaning + harmonisation report")
    add(f"generated {summary['generated_utc']} | polars {summary['polars_version']} | runtime {summary['runtime_seconds']} s")
    add(f"rules: harmonization.yaml version {summary['config_version']}, sha256 {summary['config_sha256']}")
    add(rule)

    add("\n1. ROW COUNTS AFTER EACH STEP")
    steps = {"raw": "raw", "drop_known_invalid_classes": "invalid classes", "drop_classes": "drop classes",
             "drop_columns": "drop columns", "drop_negative_rows": "negative rows", "fill_zero": "fill zero",
             "cast_float32": "float32", "dedup": "dedup", "drop_conflicts": "conflicts"}
    add("(rows remaining after each step, in pipeline order; '-' = step not used for the dataset)")
    add(f"{'dataset':<12}" + "".join(f"{h:>16}" for h in steps.values()) + f"{'kept %':>9}{'features':>9}")
    for scen in (A, B):
        for ds, rec in scen["datasets"].items():
            d = dict(rec["steps"])
            add(f"{ds:<12}" + "".join(f"{d[s]:>16,}" if s in d else f"{'-':>16}" for s in steps)
                + f"{pct(d['drop_conflicts'], d['raw']):>8.2f}%{len(scen['features']):>9}")

    va = CFG.get("verify_against")
    if va:
        add(f"\nVERIFICATION AGAINST v{va['version']} (each output with its meta_* columns dropped vs the v{va['version']} parquet)")
        for scen in (A, B):
            for ds, rec in scen["datasets"].items():
                x = rec["dedup"]
                ok = {True: "IDENTICAL (byte for byte)", False: "DIFFERENT", None: "no reference"}[x["identical_to_previous"]]
                add(f"  {ds:<12} {ok:<26} sha256 without meta {x['sha256_without_meta'][:16]}...  "
                    f"meta columns: {', '.join(x['meta']) or '-'}")

    add("\n2. DUPLICATES AND CONFLICTING LABELS (on Float32 features; label = original class name)")
    add("conflict rows before dedup = rows in conflicting groups before duplicates are removed;")
    add("conflict rows removed      = rows in those groups after duplicates are removed (what step drop_conflicts deletes).")
    add(f"{'dataset':<12}{'rows in':>14}{'duplicates':>14}{'dup %':>8}{'conflict groups':>17}"
        f"{'conflict before':>17}{'%':>7}{'conflict removed':>18}{'%':>7}{'rows out':>14}")
    for scen in (A, B):
        for ds, rec in scen["datasets"].items():
            x = rec["dedup"]
            add(f"{ds:<12}{x['rows_in']:>14,}{x['duplicates_removed']:>14,}{pct(x['duplicates_removed'], x['rows_in']):>7.2f}%"
                f"{x['conflict_groups']:>17,}{x['conflict_rows_before_dedup']:>17,}"
                f"{pct(x['conflict_rows_before_dedup'], x['rows_in']):>6.2f}%{x['conflict_rows_removed']:>18,}"
                f"{pct(x['conflict_rows_removed'], x['rows_in'] - x['duplicates_removed']):>6.2f}%{x['rows_out']:>14,}")
    add("(conflict removed % is relative to the rows left after dedup)")

    def class_table(rec, with_a_cols):
        cols = ["raw"] + (["invalid_class"] if rec["known_invalid_classes"] else []) + (
            ["dropped_class", "negative"] if with_a_cols else []) + [
            "duplicates", "conflict_rows_before_dedup", "conflict_rows_removed", "final"]
        heads = {"raw": "raw", "invalid_class": "invalid cls", "dropped_class": "dropped cls", "negative": "negative", "duplicates": "duplicates",
                 "conflict_rows_before_dedup": "confl before", "conflict_rows_removed": "confl removed", "final": "final"}
        add(f"    {'class':<30}{'family':<12}" + "".join(f"{heads[c]:>14}" for c in cols) + f"{'final %':>9}")
        total_final = sum(r["final"] for r in rec["classes"].values())
        rows = sorted(rec["classes"].items(), key=lambda kv: (-kv[1]["final"], -kv[1]["raw"]))
        for c, r in rows:
            add(f"    {c[:29]:<30}{r['family'][:11]:<12}" + "".join(f"{r[k]:>14,}" for k in cols)
                + f"{pct(r['final'], total_final):>8.3f}%")
        tot = {k: sum(r[k] for r in rec["classes"].values()) for k in cols}
        add(f"    {'TOTAL':<30}{'':<12}" + "".join(f"{tot[k]:>14,}" for k in cols))

    def meta_lines(x):
        for c, m in x["meta"].items():
            rng = (f"min {m['min']:,}, max {m['max']:,}" if "min" in m else f"{m.get('distinct', 0):,} distinct values")
            add(f"  meta column {c} ({m['dtype']}): {rng}, nulls {m['nulls']:,} (not a feature)")

    def dist(title, d, n):
        add(f"  {title}: " + ", ".join(f"{k} {v:,} ({pct(v, n):.2f}%)" for k, v in d.items()))

    def invalid_lines(rec, reason):
        if not rec["known_invalid_classes"]:
            return
        add("  known invalid classes (dropped right after loading): " + "; ".join(
            f"{c} {rec['classes'][c]['raw']:,}" for c in rec["known_invalid_classes"]))
        if rec.get("invalid_classes_by_file"):
            add("    by file: " + "; ".join(f"{r['class']} {r['rows']:,} ({r['file']})" for r in rec["invalid_classes_by_file"]))
        add(f"    reason: {reason}")

    def composition_and_notes(rec):
        comp = {}
        for c, r in sorted(rec["classes"].items(), key=lambda kv: -kv[1]["final"]):
            if r["final"]:
                comp.setdefault(r["family"], []).append(f"{c} {r['final']:,}")
        add("  final family composition: " + " | ".join(f"{f}: {', '.join(v)}" for f, v in sorted(comp.items())))
        for note in rec["report_notes"]:
            add(f"  NOTE: {note}")

    add("\n\n3. SCENARIO A: dhoogla CIC-IDS2017 / CSE-CIC-IDS2018")
    add("\nRedundant-column check (both datasets together; dropped only if equal on every row after Float32 cast):")
    add(f"    {'column':<24}{'equals':<28}{'rows':>12}{'mismatch f32':>14}{'mismatch raw':>14}{'max |diff|':>14}  result")
    for c, r in A["redundancy"].items():
        add(f"    {c:<24}{r['equals']:<28}{r['rows']:>12,}{r['mismatch_float32']:>14,}{r['mismatch_raw']:>14,}"
            f"{r['max_abs_diff']:>14.6g}  "
            + ("DROPPED (documented exception)" if r["exception"] else "DROPPED" if r["dropped"] else "KEPT (not identical)"))
    for c, r in A["redundancy"].items():
        ex = r["exception"]
        if ex:
            add(f"    exception {c}: {ex['reason']}; config records {ex['mismatch_rows']:,} of {ex['of_rows']:,} rows, "
                f"observed {r['mismatch_float32']:,} of {r['rows']:,}"
                + ("" if ex["matches_observed"] else "  WARNING: observed counts differ from the config"))
    add(f"\nColumns dropped ({len(A['dropped_columns'])}): {', '.join(A['dropped_columns'])}")
    for ds, rec in A["datasets"].items():
        x = rec["dedup"]
        add(f"\n--- {ds}: {len(rec['source_files'])} files, {rec['steps'][0][1]:,} -> {x['rows_out']:,} rows")
        if rec["class_renames"]:
            add("  class names fixed: " + "; ".join(f"{a!r} -> {b!r}" for a, b in rec["class_renames"].items()))
        invalid_lines(rec, CFG["scenario_a"]["known_invalid_classes_reason"])
        add("  family mapping: " + "; ".join(f"{c} -> {f}" for c, f in sorted(rec["family_mapping"].items(), key=lambda kv: (kv[1], kv[0]))))
        if rec["dropped_classes_by_file"]:
            add("  dropped classes by file: " + "; ".join(f"{r['class']} {r['rows']:,} ({r['file']})" for r in rec["dropped_classes_by_file"]))
        add("  negative-value rows per file (after class drop; a row can break several rules):")
        neg_cols = [c for c in CFG["scenario_a"]["drop_negative_rows"] if any(r[c] for r in rec["negative_by_file"])]
        add(f"    {'file':<62}{'rows':>10}{'dropped':>10}  per rule (non-zero only)")
        for r in rec["negative_by_file"]:
            per = ", ".join(f"{c}={r[c]:,}" for c in neg_cols if r[c])
            add(f"    {r['source_file'][:61]:<62}{r['__rows']:>10,}{r['__any']:>10,}  {per or '-'}")
        add(f"    rules with no negative values in {ds}: "
            + (", ".join(c for c in CFG["scenario_a"]["drop_negative_rows"] if c not in neg_cols) or "-"))
        add(f"  non-finite values after Float32 cast: {rec['nonfinite_after_cast']:,}")
        add("  per class:")
        class_table(rec, True)
        n = x["rows_out"]
        dist("final families", x["family_distribution"], n)
        dist("final binary label", x["label_distribution"], n)
        composition_and_notes(rec)
        add(f"  verification: unique feature vectors {x['verify_unique_feature_vectors']}, "
            f"non-finite values {x['verify_nonfinite_values']}")
        meta_lines(x)

    add("\n\n4. SCENARIO B: UQ NetFlow v3")
    add(f"\nColumns dropped ({len(B['dropped_columns'])}): {', '.join(B['dropped_columns'])}")
    for ds, rec in B["datasets"].items():
        x = rec["dedup"]
        add(f"\n--- {ds}: {rec['source_file']}, {rec['steps'][0][1]:,} -> {x['rows_out']:,} rows")
        add(f"  Label vs Attack inconsistent rows: {rec['label_attack_inconsistent_rows']:,}")
        invalid_lines(rec, CFG["scenario_b"]["known_invalid_classes_reason"])
        add(f"  family map '{rec['family_map']}': " + "; ".join(
            f"{c} -> {f}" for c, f in sorted(rec["family_mapping"].items(), key=lambda kv: (kv[1], kv[0]))))
        add(f"  fill_zero (inf/NaN/null -> 0), {rec['fill_zero_rows_affected']:,} rows affected:")
        for c, v in rec["fill_zero"].items():
            add(f"    {c:<26} inf {v['inf']:>10,}  NaN {v['nan']:>10,}  null {v['null']:>10,}  replaced {v['any']:>10,}")
        add(f"  non-finite/null values in the other features: {rec['nonfinite_in_other_features']:,}; "
            f"after Float32 cast: {rec['nonfinite_after_cast']:,}")
        add("  per class:")
        class_table(rec, False)
        n = x["rows_out"]
        dist("final families", x["family_distribution"], n)
        dist("final binary label", x["label_distribution"], n)
        composition_and_notes(rec)
        add(f"  verification: unique feature vectors {x['verify_unique_feature_vectors']}, "
            f"non-finite values {x['verify_nonfinite_values']}")
        meta_lines(x)

    add("\n\n5. FINAL FEATURE LISTS")
    for name, scen in (("A", A), ("B", B)):
        n, exp = len(scen["features"]), scen["expected_feature_count"]
        add(f"\nScenario {name}: {n} features (expected {exp})")
        if name == "A" and n != exp:
            kept = [c for c, r in A["redundancy"].items() if not r["dropped"]]
            add(f"  difference: redundant columns kept because they are not identical to their partner: {', '.join(kept)}")
        elif n != exp:
            add("  difference: unexpected, check the column lists above")
        for j, c in enumerate(scen["features"]):
            add(f"    {j:>3}  {c}")

    add("\n\n6. OUTPUT FILES (/kaggle/working/clean; attach with kernel_sources: gltaczeynalzade/nids-xdomain-clean)")
    add("Each file: features (Float32), label (Int8 0/1), attack (original class name, String), family (String),")
    add("meta_* columns (scenario A: meta_source_file; scenario B: meta_flow_start_ms). meta_* columns are NOT features.")
    for scen in (A, B):
        for ds, rec in scen["datasets"].items():
            x = rec["dedup"]
            add(f"  {x['file']:<20}{x['rows_out']:>12,} rows  {x['bytes'] / 2**20:>9.1f} MiB  sha256 {x['sha256']}")
    (OUT / "cleaning_report.txt").write_text("\n".join(L) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    log(f"polars {pl.__version__}, collect kwargs {STREAM}, free disk in {TMP}: "
        f"{shutil.disk_usage(TMP).free / 2**30:.1f} GiB")
    (OUT / "harmonization.yaml").write_text(CFG_TEXT)
    a = scenario_a()
    b = scenario_b()
    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.time() - T0, 1),
        "polars_version": pl.__version__,
        "config_version": CFG.get("version"),
        "config_sha256": sha256_bytes(CFG_TEXT.encode()),
        "scenario_a": a,
        "scenario_b": b,
    }
    (OUT / "cleaning_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    write_report(summary)
    log(f"done; outputs in {OUT}")


if __name__ == "__main__":
    sys.exit(main())
