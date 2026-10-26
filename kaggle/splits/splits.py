"""Split + subsampling kernel (docs/SPLIT_PLAN.md sections 1-3).

Reads the cleaned parquet files (kernel output of nids-xdomain-clean, checked by SHA-256) and writes, per
dataset, one row-aligned assignment file: row (position in the cleaned parquet), split (train/val/test),
in_train_used, in_val_used, in_test_used, in_da_pool. Only label/class columns are read; features are not
needed to split. All rules come from configs/splits.yaml, embedded by scripts/build_kernel.py.

Writes to /kaggle/working/splits/: <dataset>.parquet, split_report.txt, split_summary.json, splits.yaml.
Overrides for the smoke test: SPLITS_INPUT, SPLITS_OUT, SPLITS_CONFIG, SPLITS_SKIP_SHA=1.
"""
import hashlib
import json
import math
import os
import sys
import time
import zlib
from fractions import Fraction
from pathlib import Path

import numpy as np
import polars as pl
import yaml

CONFIG_YAML = None  # @@EMBED_CONFIG@@ (replaced by scripts/build_kernel.py)

INPUT = Path(os.environ.get("SPLITS_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("SPLITS_OUT", "/kaggle/working/splits"))
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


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
        default = Path(__file__).resolve().parents[2] / "configs" / "splits.yaml"
        text = Path(os.environ.get("SPLITS_CONFIG", default)).read_text()
    return yaml.safe_load(text), text


CFG, CFG_TEXT = load_config()


def rng_for(seed, name, tag=0):
    """Independent random stream per (seed, class, purpose)."""
    return np.random.default_rng([seed, zlib.crc32(name.encode()), tag])


def waterfill(counts, cap):
    """Share `cap` among classes: smallest first, each takes min(own size, equal share of what is left)."""
    out, left = {}, cap
    items = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))
    for i, (c, n) in enumerate(items):
        share = left // (len(items) - i)
        out[c] = min(n, share)
        left -= out[c]
    return out


def quotas(sizes, family_of, scenario, factor):
    """Rows to keep per class for one split (train: factor 1; val: factor 15/70)."""
    caps = CFG["caps"]
    benign = caps["benign_class"]
    ben_cap = int(caps["train"]["benign"] * factor)
    q = {}
    if scenario == "a":
        fam_cap = int(caps["train"]["scenario_a_per_family"] * factor)
        fams = {}
        for c, n in sizes.items():
            fams.setdefault(family_of[c], {})[c] = n
        for fam, cc in fams.items():
            cap = ben_cap if set(cc) == {benign} else fam_cap
            q.update(waterfill(cc, cap) if sum(cc.values()) > cap else cc)
    else:
        cls_cap = int(caps["train"]["scenario_b_per_class"] * factor)
        for c, n in sizes.items():
            q[c] = min(n, ben_cap if c == benign else cls_cap)
    return q


def test_quotas(sizes):
    ts = CFG["test_sample"]
    total = sum(sizes.values())
    if total <= ts["max_rows"]:
        return dict(sizes), 1.0
    keep = {c: n for c, n in sizes.items() if n < ts["keep_whole_below"]}
    big = {c: n for c, n in sizes.items() if n >= ts["keep_whole_below"]}
    f = (ts["max_rows"] - sum(keep.values())) / sum(big.values())
    return {**keep, **{c: round(n * f) for c, n in big.items()}}, f


def pick(rows, k, rng):
    """k rows chosen uniformly without replacement, returned sorted."""
    if k >= len(rows):
        return np.sort(rows)
    return np.sort(rng.choice(rows, size=k, replace=False))


def find_input(name):
    hits = sorted(p for p in INPUT.rglob(name) if p.is_file())
    if len(hits) != 1:
        raise FileNotFoundError(f"expected exactly one {name} under {INPUT}, found {[str(h) for h in hits]}")
    return hits[0]


def split_dataset(ds, spec):
    path = find_input(spec["file"])
    sha = sha256_file(path)
    if os.environ.get("SPLITS_SKIP_SHA") != "1" and sha != spec["sha256"]:
        raise ValueError(f"{ds}: {path} sha256 {sha} != expected {spec['sha256']}")
    df = pl.read_parquet(path, columns=["attack", "family", "label"]).with_row_index("row")
    n_rows = df.height
    log(f"{ds}: {n_rows:,} rows from {path.name} (sha256 "
        + ("check skipped" if os.environ.get("SPLITS_SKIP_SHA") == "1" else "ok") + ")")
    seeds, sp = CFG["seeds"], CFG["split"]
    fv, ft = Fraction(str(sp["val_fraction"])), Fraction(str(sp["test_fraction"]))

    family_of = dict(df.select(["attack", "family"]).unique().iter_rows())
    rows_of = {c: g["row"].to_numpy() for (c,), g in df.group_by(["attack"], maintain_order=True)}
    classes = sorted(rows_of)
    split = np.full(n_rows, -1, dtype=np.int8)          # 0 train, 1 val, 2 test
    parts = {}
    for c in classes:
        rows = np.sort(rows_of[c])
        perm = rng_for(seeds["split"], c).permutation(rows)
        n = len(rows)
        v, t = math.floor(n * fv), math.floor(n * ft)
        parts[c] = {"val": perm[:v], "test": perm[v:v + t], "train": perm[v + t:]}
        split[parts[c]["val"]] = 1
        split[parts[c]["test"]] = 2
        split[parts[c]["train"]] = 0
    assert (split >= 0).all()

    sc = spec["scenario"]
    q_train = quotas({c: len(parts[c]["train"]) for c in classes}, family_of, sc, 1)
    q_val = quotas({c: len(parts[c]["val"]) for c in classes}, family_of, sc, CFG["caps"]["val_factor"])
    q_test, test_frac = test_quotas({c: len(parts[c]["test"]) for c in classes})
    used = {k: np.zeros(n_rows, dtype=bool) for k in ("train", "val", "test")}
    for c in classes:
        for tag, (k, q) in enumerate((("train", q_train), ("val", q_val), ("test", q_test)), start=1):
            used[k][pick(parts[c][k], q[c], rng_for(seeds["subsample"], c, tag))] = True

    # DA pool: uniform over the whole train split, drawn from row ids only (no labels involved).
    train_rows = np.flatnonzero(split == 0)
    pool = np.zeros(n_rows, dtype=bool)
    pool[pick(train_rows, CFG["da_pool"]["rows"], np.random.default_rng(seeds["da_pool"]))] = True

    names = ["train", "val", "test"]
    out = pl.DataFrame({
        "row": df["row"].cast(pl.UInt32),
        "split": pl.Series(np.array(names)[split]).cast(pl.Enum(names)),
        "in_train_used": used["train"], "in_val_used": used["val"], "in_test_used": used["test"],
        "in_da_pool": pool,
    })
    # Consistency checks.
    for k, code in (("train", 0), ("val", 1), ("test", 2)):
        assert not (used[k] & (split != code)).any(), f"{ds}: {k} sample outside its split"
    assert not (pool & (split != 0)).any(), f"{ds}: DA pool outside train"
    assert pool.sum() == min(CFG["da_pool"]["rows"], len(train_rows))

    att = df["attack"].to_numpy()
    per_class = {}
    for c in classes:
        m = att == c
        per_class[c] = {
            "family": family_of[c], "final": int(m.sum()),
            "train": int((m & (split == 0)).sum()), "val": int((m & (split == 1)).sum()),
            "test": int((m & (split == 2)).sum()),
            "train_used": int((m & used["train"]).sum()), "val_used": int((m & used["val"]).sum()),
            "test_used": int((m & used["test"]).sum()), "da_pool": int((m & pool).sum()),
        }
        assert per_class[c]["train_used"] == q_train[c] and per_class[c]["val_used"] == q_val[c] \
            and per_class[c]["test_used"] == q_test[c], f"{ds}/{c}: quota mismatch"

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"{ds}.parquet"
    out.write_parquet(out_path, compression="zstd", statistics=True)
    rec = {
        "input": {"file": str(path.relative_to(INPUT)), "sha256": sha, "rows": n_rows},
        "output": {"file": out_path.name, "sha256": sha256_file(out_path), "bytes": out_path.stat().st_size},
        "scenario": sc, "test_sample_fraction": test_frac, "classes": per_class,
        "totals": {k: int(sum(v[k] for v in per_class.values()))
                   for k in ("final", "train", "val", "test", "train_used", "val_used", "test_used", "da_pool")},
    }
    log(f"{ds}: train used {rec['totals']['train_used']:,}, val used {rec['totals']['val_used']:,}, "
        f"test used {rec['totals']['test_used']:,}, DA pool {rec['totals']['da_pool']:,}")
    return rec


def write_report(summary):
    L = ["=" * 110, "Split + subsampling report",
         f"generated {summary['generated_utc']} | runtime {summary['runtime_seconds']} s",
         f"rules: splits.yaml version {summary['config_version']}, sha256 {summary['config_sha256']}",
         f"seeds: {summary['seeds']}", "=" * 110]
    add = L.append
    add("\n1. SIZES USED")
    add(f"{'dataset':<12}{'final':>12}{'train':>12}{'val':>11}{'test':>11}{'train used':>12}{'val used':>11}"
        f"{'test used':>11}{'DA pool':>10}{'attack % train used':>21}")
    for ds, r in summary["datasets"].items():
        t = r["totals"]
        ben = r["classes"].get("Benign", {}).get("train_used", 0)
        add(f"{ds:<12}{t['final']:>12,}{t['train']:>12,}{t['val']:>11,}{t['test']:>11,}{t['train_used']:>12,}"
            f"{t['val_used']:>11,}{t['test_used']:>11,}{t['da_pool']:>10,}{100 * (1 - ben / t['train_used']):>20.1f}%")
    add("\n2. PER-CLASS COUNTS (test sampling fraction shown when the test set was capped)")
    for ds, r in summary["datasets"].items():
        f = r["test_sample_fraction"]
        add(f"\n--- {ds} (scenario {r['scenario'].upper()}"
            + (f"; test sampled with fraction {f:.4f} for classes with >= "
               f"{CFG['test_sample']['keep_whole_below']:,} test rows" if f < 1 else "") + ")")
        add(f"    {'class':<28}{'family':<12}{'final':>11}{'train':>11}{'val':>10}{'test':>10}"
            f"{'train used':>12}{'val used':>10}{'test used':>11}{'DA pool':>9}")
        for c, v in sorted(r["classes"].items(), key=lambda kv: -kv[1]["final"]):
            flag = " *" if v["test_used"] < 100 else ""
            add(f"    {c[:27]:<28}{v['family'][:11]:<12}{v['final']:>11,}{v['train']:>11,}{v['val']:>10,}"
                f"{v['test']:>10,}{v['train_used']:>12,}{v['val_used']:>10,}{v['test_used']:>11,}{v['da_pool']:>9,}{flag}")
        t = r["totals"]
        add(f"    {'TOTAL':<40}{t['final']:>11,}{t['train']:>11,}{t['val']:>10,}{t['test']:>10,}"
            f"{t['train_used']:>12,}{t['val_used']:>10,}{t['test_used']:>11,}{t['da_pool']:>9,}")
    add("\n(* = fewer than 100 test rows; DA pool class counts are diagnostics only, the pool is drawn without labels)")
    add("\n3. FILES")
    for ds, r in summary["datasets"].items():
        add(f"  input  {r['input']['file']}  sha256 {r['input']['sha256']}")
        add(f"  output {r['output']['file']:<22} sha256 {r['output']['sha256']}")
    (OUT / "split_report.txt").write_text("\n".join(L) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "splits.yaml").write_text(CFG_TEXT)
    log(f"polars {pl.__version__}, numpy {np.__version__}, input {INPUT}")
    datasets = {ds: split_dataset(ds, spec) for ds, spec in CFG["inputs"]["files"].items()}
    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.time() - T0, 1),
        "config_version": CFG["version"],
        "config_sha256": hashlib.sha256(CFG_TEXT.encode()).hexdigest(),
        "seeds": CFG["seeds"],
        "versions": {"polars": pl.__version__, "numpy": np.__version__, "python": sys.version.split()[0]},
        "datasets": datasets,
    }
    (OUT / "split_summary.json").write_text(json.dumps(summary, indent=1))
    write_report(summary)
    log(f"done; outputs in {OUT}")


if __name__ == "__main__":
    main()
