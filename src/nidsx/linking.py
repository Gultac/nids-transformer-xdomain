"""Linking analyses (docs/SPLIT_PLAN.md section 10.6), local, from the committed P1/P2/tree outputs:
(a) per model and direction, Spearman between feature KS D (P1, variant `all`) and the importance change
    (cross-domain - in-domain; seed-averaged normalized importance);
(b) across the 10 directions, Spearman between the mean D of a direction and the macro-F1 drop (in-domain - cross).

    python -m nidsx.linking --out outputs/linking
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats as st

from .stats import holm

MODELS = ["T1", "B1c", "B2c", "B3", "B4"]


def importances(attrib: Path, trees: list[Path]) -> tuple[dict, dict]:
    """(model, source, task, test set) -> seed-averaged importance; config key -> feature list."""
    imp: dict = {}
    a = json.loads(attrib.read_text())
    feats = dict(a["features"])
    for r in a["records"]:
        imp.setdefault((r["block"], r["source"], r["task"], r["test"]), []).append(r["importance"])
    for p in trees:
        for r in json.loads(p.read_text())["runs"]:
            sp = r["spec"]
            feats.setdefault(f"{sp['source']}__{sp['task']}", r["features"])
            for ds, d in r["shap"].items():
                imp.setdefault((sp["block"], sp["source"], sp["task"], ds), []).append(d["importance"])
    return {k: np.mean(v, 0) for k, v in imp.items()}, feats


def scores(grid: list[Path], trees: list[Path]) -> dict:
    """(model, source, task, test set) -> mean macro-F1 over seeds (reported variants; trees: argmax)."""
    out: dict = {}
    for p in grid:
        for r in json.loads(p.read_text())["runs"]:
            sp = r["spec"]
            if sp["phase"] == "final" and sp["block"] in MODELS and not sp.get("target"):
                for ds, t in r["tests"].items():
                    out.setdefault((sp["block"], sp["source"], sp["task"], ds), []).append(t["argmax"]["macro_f1"])
    for p in trees:
        for r in json.loads(p.read_text())["runs"]:
            sp = r["spec"]
            for ds, t in r["tests"].items():
                out.setdefault((sp["block"], sp["source"], sp["task"], ds), []).append(t["argmax"]["argmax"]["macro_f1"])
    return {k: float(np.mean(v)) for k, v in out.items()}


def run(out: Path, shift: Path, attrib: Path, grid: list[Path], trees: list[Path]):
    sh = json.loads(shift.read_text())["directions"]
    imp, feats = importances(attrib, trees)
    sc = scores(grid, trees)
    res = {"per_direction": [], "across_directions": []}
    for m in MODELS:
        rows = []
        for d in sh:
            s, t, task = d["source"], d["target"], d["task"]
            key = f"{s}__{task}"
            if feats[key] != d["features"]:
                raise ValueError(f"{key}: feature order differs between shift and attribution outputs")
            D = np.asarray(d["variants"]["all"]["D"])
            change = imp[(m, s, task, t)] - imp[(m, s, task, s)]
            r = st.spearmanr(D, change)
            top = np.argsort(-D)[:5]
            rows.append({"model": m, "source": s, "target": t, "task": task, "spearman": float(r.statistic),
                         "p": float(r.pvalue), "mean_D": float(D.mean()),
                         "top5_shift": [[d["features"][j], float(D[j]), float(change[j])] for j in top]})
        for row, pa in zip(rows, holm([x["p"] for x in rows])):
            row["p_holm"] = pa
        res["per_direction"] += rows
        mean_d = [x["mean_D"] for x in rows]
        drop = [sc[(m, x["source"], x["task"], x["source"])] - sc[(m, x["source"], x["task"], x["target"])] for x in rows]
        r = st.spearmanr(mean_d, drop)
        res["across_directions"].append({"model": m, "n": len(rows), "spearman": float(r.statistic), "p": float(r.pvalue),
                                         "pre_registered": m == "T1", "mean_D": mean_d, "macro_f1_drop": drop})
    out.mkdir(parents=True, exist_ok=True)
    (out / "linking_summary.json").write_text(json.dumps(res, indent=1))
    L = ["Linking analyses (docs/SPLIT_PLAN.md section 10.6); descriptive. KS D = P1 variant `all` (source train vs "
         "target test); importance change = cross-domain - in-domain (seed-averaged, normalized; NN: expected gradients, "
         "B3/B4: TreeSHAP)", "",
         "(a) Spearman(feature D, importance change) per direction; Holm within each model's 10 directions",
         f"    {'model':<5}{'direction':<36}{'rho':>7}{'p':>10}{'p Holm':>10}{'mean D':>8}  top-3 shifted features (D, importance change)"]
    for x in res["per_direction"]:
        L.append(f"    {x['model']:<5}{x['source'] + '/' + x['task'] + ' -> ' + x['target']:<36}{x['spearman']:>7.3f}"
                 f"{x['p']:>10.2g}{x['p_holm']:>10.2g}{x['mean_D']:>8.3f}  "
                 + ", ".join(f"{f} ({dd:.2f}, {c:+.3f})" for f, dd, c in x["top5_shift"][:3]))
    L.append("\n    median rho per model: " + ", ".join(
        f"{m} {np.median([x['spearman'] for x in res['per_direction'] if x['model'] == m]):.3f}" for m in MODELS))
    L += ["", "(b) Spearman(mean D of a direction, macro-F1 drop in-domain - cross) over the 10 directions "
          "(pre-registered for T1; others descriptive; n = 10)"]
    for x in res["across_directions"]:
        L.append(f"    {x['model']:<5} rho {x['spearman']:+.3f}  p {x['p']:.3g}" + ("  (pre-registered)" if x["pre_registered"] else ""))
    L += ["", "(c) Importance ranking in-domain vs cross-domain (Spearman of seed-averaged importance; top-10 overlap), all models"]
    res["id_vs_cross"] = []
    for m in MODELS:
        vals = []
        for d in sh:
            i_id, i_cr = imp[(m, d["source"], d["task"], d["source"])], imp[(m, d["source"], d["task"], d["target"])]
            rho = float(st.spearmanr(i_id, i_cr).statistic)
            ov = len(set(np.argsort(-i_id)[:10]) & set(np.argsort(-i_cr)[:10]))
            vals.append((rho, ov))
            res["id_vs_cross"].append({"model": m, "source": d["source"], "task": d["task"], "target": d["target"],
                                       "spearman": rho, "top10_overlap": ov})
        L.append(f"    {m:<5} Spearman median {np.median([v[0] for v in vals]):.3f} (range {min(v[0] for v in vals):.3f} to "
                 f"{max(v[0] for v in vals):.3f}); top-10 overlap median {np.median([v[1] for v in vals]):.0f}/10")
    (out / "linking_summary.json").write_text(json.dumps(res, indent=1))
    (out / "linking_report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(Path(a.out), Path("outputs/shift/shift_summary.json"), Path("outputs/posthoc/attrib_summary.json"),
        [Path("outputs/grid_w1/grid_summary.json"), Path("outputs/grid_w2/grid_summary.json")],
        [Path(f"outputs/trees/s{i}/trees_summary.json") for i in range(1, 5)])


if __name__ == "__main__":
    main()
