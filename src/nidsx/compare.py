"""Scenario A comparison table, cic2017 -> cic2018 (docs/SPLIT_PLAN.md section 10.6): accuracy and macro-F1 for every
model in-domain (cic2017 test) and cross-domain (cic2018 test), with the Kilic & Sengul (IEEE Access 2026) values as
reference rows. Local, from the committed summaries.

    python -m nidsx.compare --out outputs/tables
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SRC, TGT, TASK = "cic2017", "cic2018", "a_family"
NN = [("T1", "Transformer, CE (DG)", None), ("T2", "Transformer, LA (DG)", None),
      ("T3", "Transformer, CE + MMD (DA)", TGT), ("T4", "Transformer, CE + CORAL (DA)", TGT),
      ("T5", "Transformer, CE + DANN (DA)", TGT),
      ("B1c", "MLP, CE", None), ("B1", "MLP, LA", None), ("B2c", "CNN-LSTM, CE", None), ("B2", "CNN-LSTM, LA", None)]
REPORTED = {"T1", "T3", "T4", "T5", "B1c", "B2c"}
REFERENCE = [  # as reported in the abstract of Kilic & Sengul, IEEE Access 2026 (given by the author, 2026-10-27)
    ("Kilic & Sengul 2026: RF", "near-perfect", "≈ 0.90", "high", "0.127"),
    ("Kilic & Sengul 2026: XGBoost", "near-perfect", "≈ 0.90", "high", "0.119"),
    ("Kilic & Sengul 2026: RF, SHAP-guided feature reduction", "–", "–", "–", "0.166"),
    ("Kilic & Sengul 2026: RF, + port removal", "–", "–", "–", "0.207"),
    ("Kilic & Sengul 2026: XGBoost, feature reduction", "–", "–", "–", "no gain"),
]


def _ms(v) -> str:
    v = np.asarray(v, dtype=np.float64)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"


def run(out: Path, grid: list[Path], trees: list[Path]):
    rows, data = [], []
    runs = [r for p in grid for r in json.loads(p.read_text())["runs"] if r["spec"]["phase"] == "final"]
    for block, name, target in NN:
        rs = [r for r in runs if r["spec"]["block"] == block and r["spec"]["source"] == SRC
              and r["spec"]["task"] == TASK and r["spec"].get("target") == target]
        assert len(rs) == 5, (block, len(rs))
        m = {ds: {k: [r["tests"][ds]["argmax"][k] for r in rs] for k in ("accuracy", "macro_f1")} for ds in (SRC, TGT)}
        rows.append((name + (" *" if block in REPORTED else ""), m))
        data.append({"block": block, "model": name, "reported": block in REPORTED, **m})
    truns = [r for p in trees for r in json.loads(p.read_text())["runs"]]
    rule = json.loads((Path(trees[0]).parent.parent / "trees_loss_rule.json").read_text())
    for block, model, name in (("B3", "rf", "Random Forest"), ("B4", "xgb", "XGBoost")):
        rs = [r for r in truns if r["spec"]["block"] == block and r["spec"]["source"] == SRC and r["spec"]["task"] == TASK]
        assert len(rs) == 5, (block, len(rs))
        for rl, label in (("argmax", "argmax"), ("la", "post-hoc LA")):
            m = {ds: {k: [r["tests"][ds][rl]["argmax"][k] for r in rs] for k in ("accuracy", "macro_f1")} for ds in (SRC, TGT)}
            rep = rule[model]["reported_rule"] == rl
            rows.append((f"{name}, {label}" + (" *" if rep else ""), m))
            data.append({"block": block, "model": f"{name}, {label}", "reported": rep, **m})
    chance = 1 / 6
    t1 = next(r for r in runs if r["spec"]["block"] == "T1" and r["spec"]["source"] == SRC and r["spec"]["task"] == TASK)
    majority = {ds: float(np.max(sup_) / sup_.sum()) for ds, sup_ in
                ((ds, np.asarray(t1["tests"][ds]["argmax"]["per_class"]["support"], dtype=np.float64)) for ds in (SRC, TGT))}
    L = ["# Scenario A: CIC-IDS2017 → CSE-CIC-IDS2018 (6 families), all models", "",
         "Mean ± std over 5 seeds. In-domain = cic2017 test set; cross-dataset = cic2018 test set. "
         "\\* = the variant reported in the main tables (pre-registered loss / decision rule, source val only). "
         f"Chance-level macro-F1 (stratified random predictor) = {chance:.3f}. Majority-class (all Benign) accuracy: "
         f"in-domain {majority[SRC]:.3f}, cross-dataset {majority[TGT]:.3f}.", "",
         "| Model | In-domain accuracy | In-domain macro-F1 | Cross-dataset accuracy | Cross-dataset macro-F1 |",
         "|---|---:|---:|---:|---:|"]
    for name, m in rows:
        L.append(f"| {name} | {_ms(m[SRC]['accuracy'])} | {_ms(m[SRC]['macro_f1'])} | {_ms(m[TGT]['accuracy'])} | "
                 f"{_ms(m[TGT]['macro_f1'])} |")
    L.append(f"| *Majority class (always Benign)* | {majority[SRC]:.3f} | {2 * majority[SRC] / (1 + majority[SRC]) / 6:.3f} | "
             f"{majority[TGT]:.3f} | {2 * majority[TGT] / (1 + majority[TGT]) / 6:.3f} |")
    L += ["", "**Reference values (not comparable one-to-one; reported values from the abstract of Kilic & Sengul, "
          "IEEE Access 2026):**", "",
          "| Reference | In-domain accuracy | In-domain macro-F1 | Cross-dataset accuracy | Cross-dataset macro-F1 |",
          "|---|---:|---:|---:|---:|"]
    L += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |" for r in REFERENCE]
    L += ["", "**Protocol differences to state with the reference values:**",
          "- **Cleaning (ours):** exact duplicates and label conflicts removed, rows with negative `Fwd Seg Size Min` "
          "dropped, documented redundant-column exceptions; **61 features** vs their unified **80-feature** "
          "CICFlowMeter space (Flow ID, IPs and Timestamp removed in both).",
          "- **Labels:** our **6-family** mapping (Benign, DoS, DDoS, BruteForce, Web, Botnet); BruteForce is SSH-only "
          "on the 2017 side; known-invalid classes dropped. Their label set differs.",
          "- **Sampling:** caps (benign 500k, 100k per family, water-filling), our stratified splits and test-set "
          "sampling; macro-F1 is over the 6 families present.",
          "- **Source of their values:** the abstract only (not checked against the full text)."]
    out.mkdir(parents=True, exist_ok=True)
    (out / "scenario_a_cic2017_to_cic2018.md").write_text("\n".join(L) + "\n")
    (out / "scenario_a_cic2017_to_cic2018.json").write_text(json.dumps({"rows": data, "reference": REFERENCE,
                                                                         "chance_macro_f1": chance, "majority_accuracy": majority},
                                                                        indent=1))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", nargs="+", default=["outputs/grid_w1/grid_summary.json", "outputs/grid_w2/grid_summary.json",
                                                         "outputs/grid_dann/grid_summary.json"])
    ap.add_argument("--trees", nargs="+", default=[f"outputs/trees/s{i}/trees_summary.json" for i in range(1, 5)])
    a = ap.parse_args()
    run(Path(a.out), [Path(p) for p in a.grid], [Path(p) for p in a.trees])


if __name__ == "__main__":
    main()
