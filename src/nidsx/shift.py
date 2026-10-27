"""P1 feature shift (docs/SPLIT_PLAN.md section 10.6): per direction and feature, the two-sample KS statistic D
between the source train sample and the target test sample. CPU, no torch.

    python -m nidsx.shift --out DIR

Variants: (a) all rows, same transform on both sides (= raw-feature D); (b) benign rows only; (c) source rows with
source standardization vs target rows with target-pool standardization (section 10.5).
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
from scipy import stats as st

from . import data
from .common import load_cfg, log
from .stats import holm

VARIANTS = ("all", "benign", "target_std")


def subsample(y: np.ndarray, n: int, tag: str) -> np.ndarray:
    """Stratified-proportional subsample of n rows (all rows if fewer), fixed seed."""
    if len(y) <= n:
        return np.arange(len(y))
    rng = np.random.default_rng([20261030, zlib.crc32(tag.encode())])
    counts = np.bincount(y)
    quota = np.floor(counts * n / len(y)).astype(int)
    for c in np.argsort(-(counts * n / len(y) - quota))[: n - quota.sum()]:
        quota[c] += 1
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), q, replace=False)
                                   for c, q in enumerate(quota) if q > 0]))


def ks(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d, p = np.zeros(a.shape[1]), np.ones(a.shape[1])
    for j in range(a.shape[1]):
        r = st.ks_2samp(a[:, j], b[:, j])
        d[j], p[j] = r.statistic, r.pvalue
    return d, p


def run(out: Path):
    cfg = load_cfg()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n = cfg["posthoc"]["ks_rows"]
    res = []
    cache: dict = {}

    def part(ds, task, name):
        key = (ds, task, name)
        if key not in cache:
            cache[key] = data.load_parts(cfg, ds, task, (name,))
        return cache[key]

    for d in cfg["grid"]["week2"]["directions"]:
        s, t, task = d["source"], d["target"], d["task"]
        (src, feats), (tgt, feats_t) = part(s, task, "train"), part(t, task, "test")
        if feats != feats_t:
            raise ValueError(f"{s} -> {t}: feature lists differ")
        xs, ys, xt, yt = src["train"].x, src["train"].y, tgt["test"].x, tgt["test"].y
        i_s, i_t = subsample(ys, n, f"{s}/{task}/train"), subsample(yt, n, f"{t}/{task}/test")
        src_pre = data.Preprocessor(cfg).fit(xs)
        tgt_pre = data.Preprocessor(cfg).fit(part(t, task, "da_pool")[0]["da_pool"].x)
        rec = {"source": s, "target": t, "task": task, "n_source": int(len(i_s)), "n_target": int(len(i_t)),
               "features": feats, "variants": {}}
        a, b = xs[i_s], xt[i_t]
        variants = {"all": (a, b), "benign": (a[ys[i_s] == 0], b[yt[i_t] == 0]),
                    "target_std": (src_pre.transform(a), tgt_pre.transform(b))}
        for v, (aa, bb) in variants.items():
            dd, pp = ks(aa, bb)
            ties = [float(1 - len(np.unique(np.concatenate([aa[:, j], bb[:, j]]))) / (len(aa) + len(bb)))
                    for j in range(aa.shape[1])]
            rec["variants"][v] = {"n": [int(len(aa)), int(len(bb))], "D": dd.tolist(), "p": pp.tolist(),
                                  "p_holm": holm(pp.tolist()), "mean_D": float(dd.mean()), "tie_share": ties}
        res.append(rec)
        log(f"{s}/{task} -> {t}: mean D " + ", ".join(f"{v} {rec['variants'][v]['mean_D']:.3f}" for v in VARIANTS))
    summary = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runtime_s": time.time() - t0,
               "rows_per_side": n, "directions": res}
    (out / "shift_summary.json").write_text(json.dumps(summary, indent=1))
    L = ["=" * 120, "P1 feature shift: two-sample KS D, source train vs target test (docs/SPLIT_PLAN.md section 10.6)",
         f"generated {summary['generated_utc']} | {n:,} rows per side (stratified-proportional) | "
         f"{summary['runtime_s'] / 60:.1f} min", "=" * 120,
         "variants: all = all rows, same transform both sides (= raw D); benign = benign rows only; target_std = source "
         "rows source-standardized vs target rows target-pool-standardized",
         f"\n    {'direction':<36}{'mean D all':>11}{'benign':>9}{'tgt-std':>9}{'D>0.5 (all)':>13}  top-5 features by D (all)"]
    for r in res:
        dv = np.array(r["variants"]["all"]["D"])
        top = np.argsort(-dv)[:5]
        L.append(f"    {r['source'] + '/' + r['task'] + ' -> ' + r['target']:<36}"
                 + "".join(f"{r['variants'][v]['mean_D']:>{w}.3f}" for v, w in zip(VARIANTS, (11, 9, 9)))
                 + f"{int((dv > 0.5).sum()):>13}  " + ", ".join(f"{r['features'][j]} {dv[j]:.2f}" for j in top))
    L.append("\nmax tie share over features (share of duplicate values in the pooled sample), variant all: "
             + ", ".join(f"{r['source']}->{r['target']} {max(r['variants']['all']['tie_share']):.2f}" for r in res))
    (out / "shift_report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    run(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
