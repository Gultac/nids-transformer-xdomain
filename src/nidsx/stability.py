"""Attribution ranking stability (docs/SPLIT_PLAN.md section 10.7): seed-0 importance at 200 vs 2,000 expected-
gradient samples, with seed-to-seed variation at 200 samples for context. Local.

    python -m nidsx.stability --out outputs/posthoc
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats as st


def run(out: Path, base: Path, recheck: Path):
    b = json.loads(base.read_text())["records"]
    r = json.loads(recheck.read_text())
    key = lambda x: (x["block"], x["source"], x["task"], x["test"])  # noqa: E731
    by_seed = {(key(x), x["seed"]): np.asarray(x["importance"]) for x in b}
    rows = []
    for x in r["records"]:
        k = key(x)
        lo, hi, s1 = by_seed[(k, 0)], np.asarray(x["importance"]), by_seed[(k, 1)]
        rows.append({"block": k[0], "source": k[1], "task": k[2], "test": k[3], "in_domain": x["in_domain"],
                     "spearman_200_vs_2000": float(st.spearmanr(lo, hi).statistic),
                     "top10_overlap_200_vs_2000": len(set(np.argsort(-lo)[:10]) & set(np.argsort(-hi)[:10])),
                     "spearman_seed0_vs_seed1_200": float(st.spearmanr(lo, s1).statistic),
                     "completeness_200": next(y["completeness_rel_err_median"] for y in b if key(y) == k and y["seed"] == 0),
                     "completeness_2000": x["completeness_rel_err_median"]})
    hi_by = {key(x): np.asarray(x["importance"]) for x in r["records"]}
    change = []
    for k in hi_by:
        if k[3] == k[1]:
            continue
        idk = (k[0], k[1], k[2], k[1])
        c_lo = by_seed[(k, 0)] - by_seed[(idk, 0)]
        c_hi = hi_by[k] - hi_by[idk]
        change.append({"block": k[0], "source": k[1], "task": k[2], "target": k[3],
                       "spearman_change_200_vs_2000": float(st.spearmanr(c_lo, c_hi).statistic)})
    res = {"samples": r.get("samples"), "units": rows, "change": change}
    (out / "stability_summary.json").write_text(json.dumps(res, indent=1))
    L = [f"Attribution ranking stability (docs/SPLIT_PLAN.md section 10.7): seed 0, 200 vs {r.get('samples')} samples, "
         "same rows and background", "",
         f"    {'model':<5}{'units':>6}{'rho 200 vs 2000 (median / min)':>34}{'top-10 overlap (median / min)':>32}"
         f"{'rho seed0 vs seed1 at 200 (median / min)':>43}{'completeness 200 -> 2000 (median)':>36}"]
    for m in ("T1", "B1c", "B2c"):
        u = [x for x in rows if x["block"] == m]
        f = lambda k: (np.median([x[k] for x in u]), np.min([x[k] for x in u]))  # noqa: E731
        a, o, s = f("spearman_200_vs_2000"), f("top10_overlap_200_vs_2000"), f("spearman_seed0_vs_seed1_200")
        L.append(f"    {m:<5}{len(u):>6}{a[0]:>22.3f} / {a[1]:.3f}{o[0]:>22.1f} / {o[1]:.0f}{s[0]:>30.3f} / {s[1]:.3f}"
                 f"{np.median([x['completeness_200'] for x in u]):>24.3f} -> {np.median([x['completeness_2000'] for x in u]):.3f}")
    L += ["", "Importance change (cross - in-domain), seed 0, Spearman between 200- and 2000-sample versions:"]
    for m in ("T1", "B1c", "B2c"):
        c = [x["spearman_change_200_vs_2000"] for x in change if x["block"] == m]
        L.append(f"    {m:<5} median {np.median(c):.3f}, min {np.min(c):.3f} (n = {len(c)} directions)")
    L += ["", "Lowest-stability units (rho 200 vs 2000):"]
    for x in sorted(rows, key=lambda x: x["spearman_200_vs_2000"])[:5]:
        L.append(f"    {x['block']:<5}{x['source']}/{x['task']} on {x['test']}: rho {x['spearman_200_vs_2000']:.3f}, "
                 f"top-10 overlap {x['top10_overlap_200_vs_2000']}/10")
    (out / "stability_report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    run(out, out / "attrib_summary.json", out / "attrib_recheck_summary.json")


if __name__ == "__main__":
    main()
