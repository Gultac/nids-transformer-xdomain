"""Paper tables and figures from the committed result files only (no data, no models). Local.

    python -m nidsx.paper --out outputs/paper

Tables: CSV + Markdown. Figures: 300-dpi PNG + PDF, one style (Okabe-Ito colours plus a distinct marker per model;
cividis for heatmaps).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .stats import CONFIGS, Results, tree_runs  # noqa: E402

GRID = [Path("outputs/grid_w1/grid_summary.json"), Path("outputs/grid_w2/grid_summary.json"),
        Path("outputs/grid_dann/grid_summary.json")]
TREES = [Path(f"outputs/trees/s{i}/trees_summary.json") for i in range(1, 5)]
TREE_RULE = Path("outputs/trees/trees_loss_rule.json")

DS = {"cic2017": "CIC-IDS2017", "cic2018": "CSE-CIC-IDS2018", "nf_unsw": "NF-UNSW-NB15-v3", "nf_ton": "NF-ToN-IoT-v3",
      "nf_cic2018": "NF-CSE-CIC-IDS2018-v3"}
SHORT = {"cic2017": "CIC17", "cic2018": "CIC18", "nf_unsw": "UNSW", "nf_ton": "ToN", "nf_cic2018": "NF-CIC18"}
TASK = {"a_family": "A, 6 families", "b_binary": "B, binary", "b_family": "B, 5 families"}
SHAPE = {"a_family": (61, 6), "b_binary": (46, 2), "b_family": (46, 5)}
MAIN = ["T1", "B1c", "B2c", "B3", "B4"]
NAME = {"T1": "Transformer (T1)", "T2": "Transformer, LA (T2)", "T3": "Transformer, CE + MMD (T3)",
        "T4": "Transformer, CE + CORAL (T4)", "T5": "Transformer, CE + DANN (T5)", "B1c": "MLP", "B2c": "CNN-LSTM", "B3": "Random Forest", "B4": "XGBoost"}
# Okabe-Ito; markers make the models distinguishable without colour.
COLOR = {"T1": "#0072B2", "B1c": "#E69F00", "B2c": "#D55E00", "B3": "#009E73", "B4": "#CC79A7"}
MARKER = {"T1": "o", "B1c": "s", "B2c": "^", "B3": "D", "B4": "v"}
DA_TARGET = {"T3", "T4", "T5"}


def style():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.5,
                         "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
                         "ps.fonttype": 42, "font.family": "DejaVu Sans"})


def directions():
    return [(s, task, t) for s, task, targets in CONFIGS for t in targets]


def dname(s, task, t) -> str:
    return f"{SHORT[s]}→{SHORT[t]}" + (" (fam.)" if task == "b_family" else "")


class Data:
    def __init__(self):
        self.grid = [r for p in GRID for r in json.loads(p.read_text())["runs"]]
        self.trees_raw = [r for p in TREES for r in json.loads(p.read_text())["runs"]]
        self.res = Results(self.grid + tree_runs(TREES, TREE_RULE))

    def vals(self, b, s, task, ds, metric="macro_f1", target=None):
        return self.res.values(b, s, task, (target or ds) if b in DA_TARGET else None, ds, metric)

    def test(self, s, task, ds) -> dict:
        """One T1 test record: class supports for the reference levels."""
        return self.res.cells[("T1", s, task, None, ds)][0]

    def refs(self, s, task, ds) -> dict:
        sup = np.asarray(self.test(s, task, ds)["argmax"]["per_class"]["support"], dtype=np.float64)
        k = int((sup > 0).sum())
        p_b = sup[0] / sup.sum()
        out = {"chance_macro_f1": 1 / k, "benign_acc": p_b, "benign_macro_f1": 2 * p_b / (1 + p_b) / k}
        if len(sup) == 2:
            out["prevalence"] = sup[1] / sup.sum()
        return out


def ms(v, d=3) -> str:
    return "–" if v is None else f"{np.mean(v):.{d}f} ± {np.std(v, ddof=1):.{d}f}"


def write_table(out: Path, name: str, header: list[str], rows: list[list], title: str, notes: list[str],
                md_rows: list[list] | None = None):
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    md = [f"# {title}", "", "| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in (md_rows or rows)]
    md += [""] + [f"- {n}" for n in notes]
    (out / f"{name}.md").write_text("\n".join(md) + "\n")


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})  # reproducible bytes
    plt.close(fig)


# ---------------------------------------------------------------- tables

def table1(d: Data, out: Path):
    clean = json.loads(Path("outputs/clean/cleaning_summary.json").read_text())
    split = json.loads(Path("outputs/splits/split_summary.json").read_text())["datasets"]
    header = ["Dataset", "Scenario", "Features", "Raw rows", "Duplicates removed", "Label conflicts removed",
              "Other rows removed", "Rows after cleaning", "Attack share", "Train used", "Val used", "Test used",
              "DA pool"]
    rows = []
    for sc, key in (("A", "scenario_a"), ("B", "scenario_b")):
        for ds, c in clean[key]["datasets"].items():
            steps = dict(c["steps"])
            raw, final = steps["raw"], steps["drop_conflicts"]
            dup = steps["cast_float32"] - steps["dedup"]
            conf = steps["dedup"] - steps["drop_conflicts"]
            sp = split[ds]
            attack = sum(v["final"] for k, v in sp["classes"].items() if v["family"] != "Benign") / sp["totals"]["final"]
            t = sp["totals"]
            rows.append([DS[ds], sc, clean[key]["expected_feature_count"], f"{raw:,}", f"{dup:,}", f"{conf:,}",
                         f"{raw - dup - conf - final:,}", f"{final:,}", f"{attack:.3f}", f"{t['train_used']:,}",
                         f"{t['val_used']:,}", f"{t['test_used']:,}", f"{t['da_pool']:,}"])
    write_table(out, "table1_datasets", header, rows, "Table 1. Datasets after cleaning", [
        "Other rows removed: dropped classes (PortScan, Heartbleed, Infiltration), known-invalid classes and rows with "
        "negative counter/timing values (scenario A).",
        "Splits: stratified 70/15/15 of the cleaned rows; train/val capped (benign 500k, 100k per family, "
        "water-filling); NF-CSE-CIC-IDS2018-v3 test sampled with fraction 0.757 for classes with at least 10,000 "
        "test rows. DA pool: unlabeled target rows for T3/T4/T5 and target standardization, disjoint from the test set.",
        "Attack share: share of non-benign rows after cleaning (all families, including Other in scenario B)."])


def table2(d: Data, out: Path):
    clean = json.loads(Path("outputs/clean/cleaning_summary.json").read_text())
    split = json.loads(Path("outputs/splits/split_summary.json").read_text())["datasets"]
    cols = [("scenario_a", "cic2017"), ("scenario_a", "cic2018"), ("scenario_b", "nf_ton"), ("scenario_b", "nf_cic2018")]
    fams = ["Benign", "DoS", "DDoS", "BruteForce", "Web", "Botnet", "Other"]
    header = ["Family"] + [DS[ds] for _, ds in cols]
    rows = []
    for fam in fams:
        row = [fam + (" (excluded from the family task)" if fam == "Other" else "")]
        for sc, ds in cols:
            m = clean[sc]["datasets"][ds]["family_mapping"]
            cl = split[ds]["classes"]
            names = sorted(k for k, v in m.items() if v == fam)
            row.append("; ".join(f"{n} ({cl[n]['final']:,})" for n in names if n in cl) or "–")
        rows.append(row)
    drop = ["Dropped"]
    for sc, ds in cols:
        c = clean[sc]["datasets"][ds]
        items = sorted({x["class"] for x in c.get("dropped_classes_by_file", [])}) + \
            [f"{k} (known invalid)" for k in c.get("known_invalid_classes", [])]
        drop.append("; ".join(items) or "–")
    rows.append(drop)
    write_table(out, "table2_label_mapping", header, rows, "Table 2. Label-family mapping (rows after cleaning)", [
        "Scenario A task: 6 families (Benign, DoS, DDoS, BruteForce, Web, Botnet). Scenario B binary task: label 0/1 on "
        "all three NetFlow datasets (NF-UNSW-NB15-v3 is binary only). Scenario B family task: NF-ToN-IoT-v3 ↔ "
        "NF-CSE-CIC-IDS2018-v3 over 5 families; rows of family Other are excluded from that task only.",
        "BruteForce is SSH-only on the CIC-IDS2018 side (FTP-BruteForce is a known-invalid class).",
        "Known invalid: every row collapses to a single feature vector shared with other labels after cleaning."])


def table3(d: Data, out: Path):
    cells = [("in-domain", s, task, s) for s, task, _ in CONFIGS] + [("cross-domain", s, task, t) for s, task, t in directions()]
    header = ["Setting", "Source (task)", "Test set"] + [NAME[b] for b in MAIN] + ["Chance", "Always Benign"]
    rows, md = [], []
    for setting, s, task, ds in cells:
        v = {b: d.vals(b, s, task, ds) for b in MAIN}
        r = d.refs(s, task, ds)
        best = max(MAIN, key=lambda b: v[b].mean())
        base = [setting, f"{DS[s]} ({TASK[task]})", DS[ds]]
        rows.append(base + [ms(v[b]) for b in MAIN] + [f"{r['chance_macro_f1']:.3f}", f"{r['benign_macro_f1']:.3f}"])
        md.append(base + [("**" + ms(v[b]) + "**") if round(v[b].mean(), 3) == round(v[best].mean(), 3) else ms(v[b])
                          for b in MAIN]
                  + [f"{r['chance_macro_f1']:.3f}", f"{r['benign_macro_f1']:.3f}"])
    write_table(out, "table3a_main_macro_f1", header, rows, "Table 3a. Macro-F1 in-domain and cross-domain, all models", [
        "Mean ± std over 5 seeds; reported variants (T1, MLP, CNN-LSTM: CE; RF, XGBoost: argmax; pre-registered rules). "
        "Bold: highest mean in the row (ties at 3 decimals all bold).",
        "Chance: stratified random predictor, 1/K over the K classes present in the test set. Always Benign: macro-F1 "
        "of predicting Benign for every flow.",
        "No target data or labels are used for any model in this table (domain generalization)."], md)
    bcells = [(st_, s, task, ds) for st_, s, task, ds in cells if task == "b_binary"]
    header = ["Setting", "Source", "Test set"] + [NAME[b] for b in MAIN] + ["Prevalence"]
    rows, md = [], []
    for setting, s, task, ds in bcells:
        v = {b: d.vals(b, s, task, ds, "pr_auc") for b in MAIN}
        prev = d.refs(s, task, ds)["prevalence"]
        best = max(MAIN, key=lambda b: v[b].mean())
        base = [setting, DS[s], DS[ds]]
        rows.append(base + [ms(v[b]) for b in MAIN] + [f"{prev:.3f}"])
        md.append(base + [(("**" + ms(v[b]) + "**") if round(v[b].mean(), 3) == round(v[best].mean(), 3) else ms(v[b])) + (" †" if v[b].mean() < prev else "")
                          for b in MAIN] + [f"{prev:.3f}"])
    write_table(out, "table3b_main_pr_auc", header, rows, "Table 3b. PR-AUC (attack class), binary task", [
        "Mean ± std over 5 seeds. Prevalence = attack share of the test set = PR-AUC of a random ranking. "
        "† (Markdown only): mean below the prevalence. Bold: highest mean in the row (ties at 3 decimals all bold)."], md)


def table4(d: Data, out: Path):
    adapt = json.loads(Path("outputs/adapt/adapt_summary.json").read_text())["records"]
    tstd: dict = {}
    for r in adapt:
        if r["block"] == "T1":
            tstd.setdefault((r["source"], r["task"], r["target"]), []).append(r)
    blocks = ["T1", "T2", "T3", "T4", "T5"]
    header = ["Metric", "Direction"] + [NAME[b] for b in blocks] + ["T1, target-statistics standardization"]
    rows = []
    for metric in ("macro_f1", "pr_auc"):
        means = {b: [] for b in blocks + ["tstd"]}
        for s, task, t in directions():
            if metric == "pr_auc" and task != "b_binary":
                continue
            v = {b: d.vals(b, s, task, t, metric, target=t) for b in blocks}
            rs = sorted(tstd[(s, task, t)], key=lambda r: r["seed"])
            ts = np.array([r["target_std"]["argmax"]["macro_f1"] if metric == "macro_f1" else r["target_std"].get("pr_auc")
                           for r in rs], dtype=np.float64)
            for b in blocks:
                means[b].append(v[b].mean())
            means["tstd"].append(ts.mean())
            rows.append([metric, dname(s, task, t)] + [ms(v[b]) for b in blocks] + [ms(ts)])
        rows.append([metric, "mean over directions"] + [f"{np.mean(means[b]):.3f}" for b in blocks + ["tstd"]])
        if metric == "macro_f1":
            idm = {b: np.mean([d.vals(b, s, task, s, metric, target=t).mean() for s, task, t in directions()])
                   for b in blocks}
            rows.append([metric, "mean in-domain (source test), same 10 directions"]
                        + [f"{idm[b]:.3f}" for b in blocks] + ["–"])
    write_table(out, "table4_da_ablation", header, rows, "Table 4. Adaptation ablation: cross-domain results", [
        "T1: CE, no adaptation. T2: logit-adjusted CE. T3/T4/T5: CE + MMD / CORAL / DANN with unlabeled target data "
        "from the DA pool (one model per direction). T5 (DANN, §10.8) was added after the week-2 results, pre-registered "
        "before it was run. Target-statistics standardization: the saved T1 models, inputs standardized "
        "with target-pool statistics instead of source-train statistics (training-free).",
        "Mean ± std over 5 seeds; macro-F1 over all 10 directions, PR-AUC over the 6 binary directions."])


def table5(d: Data, out: Path):
    eff = json.loads(Path("outputs/grid_w1/efficiency.json").read_text())
    chosen = {"T1": ("transformer", {"d_model": 32, "n_layers": 2, "d_ff": 64}), "B1c": ("mlp", {"hidden": [256, 128, 64]}),
              "B2c": ("cnn_lstm", {})}
    header = ["Model", "Input (features / classes)", "Params (NN) / nodes (trees)", "FLOPs per flow (NN) / comparisons per flow (trees)",
              "Model size (KiB)", "GPU batch ms/1k, FP32 / AMP", "CPU 1 thread, batch ms/1k", "CPU 1 thread, single ms/1k",
              "GPU infer mem, batch 16k (MB)", "Train time per run (s, median)", "Peak train mem (MB, median)"]
    rows = []
    for b in MAIN:
        for task, (nf, nc) in SHAPE.items():
            if b in chosen:
                m, ov = chosen[b]
                e = next(x for x in eff if x["model"] == m and x["overrides"] == ov and x["n_features"] == nf
                         and x["n_classes"] == nc)
                rs = [r for r in d.grid if r["spec"]["block"] == b and r["spec"]["phase"] == "final" and r["spec"]["task"] == task]
                rows.append([NAME[b], f"{nf} / {nc}", f"{e['params']:,}", f"{e['flops'] / 1e6:.2f} M", f"{e['size_bytes'] / 1024:.0f}",
                             f"{e['gpu_fp32_batch_ms']:.1f} / {e['gpu_amp_batch_ms']:.1f}", f"{e['cpu1_batch_ms']:.1f}",
                             f"{e['cpu1_single_ms']:.0f}", f"{e['gpu_infer_mem_mb_b16384']:.0f}",
                             f"{np.median([r['fit']['train_seconds'] for r in rs]):.0f} (GPU)",
                             f"{np.median([r['fit']['peak_train_mem_mb'] for r in rs]):.0f}"])
            else:
                rs = [r for r in d.trees_raw if r["spec"]["block"] == b and r["spec"]["task"] == task]
                e = next(r["efficiency"] for r in rs if r["spec"]["efficiency"])
                rows.append([NAME[b], f"{nf} / {nc}", f"{e['nodes']:,}", f"{e['comparisons_per_flow']:,.0f}",
                             f"{e['size_bytes'] / 1024:,.0f}", "–", f"{e['cpu1_batch_ms_per_1k']:.1f}",
                             f"{e['cpu1_single_ms_per_1k']:.0f}", "–", f"{np.median([r['fit_seconds'] for r in rs]):.0f} (CPU)", "–"])
    write_table(out, "table5_efficiency", header, rows, "Table 5. Efficiency (selected sizes)", [
        "Latency: ms per 1,000 flows (batch = one batch of 1,000; single = 1,000 sequential one-flow calls), model "
        "forward only, median of 20 repeats; GPU = Kaggle T4, CPU = Kaggle CPU with 1 thread.",
        "Trees: parameters are not defined; nodes over all trees and split comparisons per flow are reported in "
        "their own units and are not comparable one-to-one with parameters/FLOPs. Tree efficiency was measured on one "
        "config per input shape (cic2017, nf_unsw binary, nf_ton family; seed 0).",
        "Train time: NN = GPU training time per final run (T4); trees = CPU fit time per run (Kaggle CPU, all cores).",
        "Wording (decided 2026-10-27): the transformer is lighter than the CNN-LSTM in parameters, FLOPs, size and "
        "GPU memory, not in latency, and is not lighter than the MLP on any metric."])


def table6(out: Path):
    fams = [("§8.1", "outputs/stats/stats_summary.json"), ("§10.5 target-std vs source-std", "outputs/stats/adapt_stats_summary.json"),
            ("§8.2 trees", "outputs/stats/trees_stats_summary.json"), ("§10.8 DANN", "outputs/stats/dann_stats_summary.json")]
    header = ["Family", "Metric", "Test", "Comparison (B vs T1)", "Setting", "Cells", "Mean diff (B − T1)", "Cells B better",
              "p", "p Holm", "Holm-significant cells: B better / T1 better"]
    rows, md = [], []
    for fam, path in fams:
        res = json.loads(Path(path).read_text())
        for metric, m in res["metrics"].items():
            for w in m["wilcoxon"]:
                cs = [c for c in m["cells"] if c["comparison"] == w["comparison"] and c["setting"] == w["setting"]]
                sig = [c for c in cs if c.get("p_holm") is not None and c["p_holm"] < 0.05]
                r = [fam, metric, "Wilcoxon", w["comparison"], w["setting"], w["n_cells"], f"{w['mean_diff']:+.4f}",
                     f"{w['cells_b_better']}/{w['n_cells']}", f"{w['p']:.4f}", f"{w['p_holm']:.4f}",
                     f"{sum(c['mean_diff'] > 0 for c in sig)} / {sum(c['mean_diff'] < 0 for c in sig)} of {len(cs)}"]
                rows.append(r)
                if metric in ("macro_f1", "pr_auc"):
                    md.append(r[:-3] + [r[-3], ("**" + r[-2] + "**") if w["p_holm"] < 0.05 else r[-2], r[-1]])
            for f in m["friedman"]:
                r = [fam, metric, "Friedman", f["blocks"], f["setting"], f["n_cells"], "ranks " + ", ".join(
                    f"{b} {v:.2f}" for b, v in f["mean_rank"].items()), "–", f"{f['p']:.4f}", f"{f['p_holm']:.4f}", "–"]
                rows.append(r)
                if metric in ("macro_f1", "pr_auc"):
                    md.append(r[:-2] + [("**" + r[-2] + "**") if f["p_holm"] < 0.05 else r[-2], r[-1]])
    fr = json.loads(Path("outputs/stats/friedman_t1_t3_t4.json").read_text())
    for t in fr["tests"]:
        r = ["§8.1 supplementary", t["metric"], "Friedman", "T1/T3/T4", "cross-domain", t["n_cells"],
             "ranks " + ", ".join(f"{b} {v:.2f}" for b, v in t["mean_rank"].items()), "–", f"{t['p']:.4f}",
             f"{t['p_holm']:.4f}", "–"]
        rows.append(r)
        md.append(r[:-2] + [("**" + r[-2] + "**") if t["p_holm"] < 0.05 else r[-2], r[-1]])
    fr = json.loads(Path("outputs/stats/friedman_t1_t3_t4_t5.json").read_text())
    for t in fr["tests"]:
        r = ["§10.8 DANN (A)", t["metric"], "Friedman", "T1/T3/T4/T5", "cross-domain", t["n_cells"],
             "ranks " + ", ".join(f"{b} {v:.2f}" for b, v in t["mean_rank"].items()), "–", f"{t['p']:.4f}",
             f"{t['p_holm']:.4f}", "–"]
        rows.append(r)
        md.append(r[:-2] + [("**" + r[-2] + "**") if t["p_holm"] < 0.05 else r[-2], r[-1]])
    write_table(out, "table6_statistical_tests", header, rows, "Table 6. Statistical tests (summary)", [
        "Across-cell tests: two-sided exact Wilcoxon signed-rank on per-cell seed means; Friedman omnibus over models "
        "(mean rank, 1 = best). Per-cell tests: paired t-tests over 5 seeds; the last column counts cells with "
        "Holm-adjusted p < 0.05 by direction of the difference.",
        "Holm–Bonferroni within each (family, metric, level); the families were pre-registered separately "
        "(docs/SPLIT_PLAN.md §8.1, §8.2, §10.5, §10.8). Bold: Holm-adjusted p < 0.05.",
        "§10.5 rows: B = target-statistics standardization, T1 column = source standardization of the same model.",
        "Markdown shows macro-F1 and PR-AUC; the CSV also has balanced accuracy."], md)


def table7(out: Path):
    a = json.loads(Path("outputs/tables/scenario_a_cic2017_to_cic2018.json").read_text())
    header = ["Model", "Reported variant", "In-domain accuracy", "In-domain macro-F1", "Cross-dataset accuracy",
              "Cross-dataset macro-F1"]
    rows = []
    for r in a["rows"]:
        rows.append([r["model"], "yes" if r["reported"] else "no"] + [ms(r[ds][k]) for ds in ("cic2017", "cic2018")
                                                                       for k in ("accuracy", "macro_f1")])
    maj = a["majority_accuracy"]
    rows.append(["Majority class (always Benign)", "reference", f"{maj['cic2017']:.3f}",
                 f"{2 * maj['cic2017'] / (1 + maj['cic2017']) / 6:.3f}", f"{maj['cic2018']:.3f}",
                 f"{2 * maj['cic2018'] / (1 + maj['cic2018']) / 6:.3f}"])
    rows += [[x[0], "reference (abstract)"] + list(x[1:]) for x in a["reference"]]
    write_table(out, "table7_scenario_a_vs_kilic_sengul", header, rows,
                "Table 7. CIC-IDS2017 → CSE-CIC-IDS2018, all models, with Kilic & Sengul (IEEE Access 2026) as reference", [
                    "Mean ± std over 5 seeds. Chance macro-F1 = 0.167 (6 families).",
                    "Reference values are from the abstract of Kilic & Sengul only and are not comparable one-to-one: "
                    "our cleaning (duplicates, label conflicts, negative rows; 61 vs their 80 features), our 6-family "
                    "mapping with dropped/known-invalid classes, our caps and stratified splits.",
                    "Cross-dataset accuracy is close to the always-Benign accuracy for every model."])


# ---------------------------------------------------------------- figures

def fig1(d: Data, out: Path):
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.6), sharey=True, layout="constrained")
    for ax, b in zip(axes, MAIN):
        idv, crv = [], []
        for s, task, t in directions():
            i, c = d.vals(b, s, task, s).mean(), d.vals(b, s, task, t).mean()
            idv.append(i)
            crv.append(c)
            ax.plot([0, 1], [i, c], color=COLOR[b], alpha=0.35, lw=0.8, marker=MARKER[b], ms=3)
        ax.plot([0, 1], [np.mean(idv), np.mean(crv)], color="black", lw=1.8, marker=MARKER[b], ms=5, zorder=5)
        ax.set_title(NAME[b])
        ax.set_xticks([0, 1], ["in-\ndomain", "cross-\ndomain"])
        ax.set_xlim(-0.25, 1.25)
        ax.text(0.5, 0.02, f"mean {np.mean(idv):.2f} → {np.mean(crv):.2f}", transform=ax.transAxes, ha="center",
                fontsize=6.5)
    axes[0].set_ylabel("macro-F1 (mean of 5 seeds)")
    axes[0].set_ylim(0, 1.02)
    save(fig, out, "fig1_in_vs_cross_macro_f1")


def fig2(d: Data, out: Path):
    groups = [("Scenario A, 6 families", "a_family", ["cic2017", "cic2018"]),
              ("Scenario B, binary", "b_binary", ["nf_unsw", "nf_ton", "nf_cic2018"]),
              ("Scenario B, 5 families", "b_family", ["nf_ton", "nf_cic2018"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [2, 3, 2]}, layout="constrained")
    for ax, (title, task, dss) in zip(axes, groups):
        m = np.array([[d.vals("T1", s, task, t).mean() for t in dss] for s in dss])
        im = ax.imshow(m, cmap="cividis", vmin=0, vmax=1)
        for i in range(len(dss)):
            for j in range(len(dss)):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="black" if m[i, j] > 0.6 else "white", fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(len(dss)), [SHORT[x] for x in dss])
        ax.set_yticks(range(len(dss)), [SHORT[x] for x in dss])
        ax.set_title(title)
        ax.grid(False)
        ref = d.refs(dss[0], task, dss[1])
        ax.set_xlabel("test (target)" + (f"\nchance 1/K = {ref['chance_macro_f1']:.2f}" if task != "b_binary"
                                         else "\nreference: PR-AUC in Fig. 3"))
    axes[0].set_ylabel("source (training)")
    fig.suptitle("T1 macro-F1 (mean of 5 seeds); diagonal (bold) = in-domain", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.8, label="T1 macro-F1")
    save(fig, out, "fig2_t1_source_target_heatmap")


def fig3(d: Data, out: Path):
    dirs = [x for x in directions() if x[1] == "b_binary"]
    panels = [("targets with low attack prevalence (UNSW, NF-CIC18)", [x for x in dirs if x[2] != "nf_ton"]),
              ("target NF-ToN-IoT (high attack prevalence)", [x for x in dirs if x[2] == "nf_ton"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [2, 1]}, layout="constrained")
    off = np.linspace(-0.3, 0.3, len(MAIN))
    for ax, (title, ds) in zip(axes, panels):
        for i, (s, task, t) in enumerate(ds):
            prev = d.refs(s, task, t)["prevalence"]
            ax.hlines(prev, i - 0.42, i + 0.42, color="black", lw=1.2, ls="--", zorder=1)
            for o, b in zip(off, MAIN):
                v = d.vals(b, s, task, t, "pr_auc")
                ax.errorbar(i + o, v.mean(), yerr=v.std(ddof=1), color=COLOR[b], marker=MARKER[b], ms=4,
                            mfc=COLOR[b] if v.mean() >= prev else "white", lw=0.8, capsize=1.5)
        ax.set_xticks(range(len(ds)), [dname(*x) for x in ds])
        ax.set_title(title)
    axes[0].set_ylabel("cross-domain PR-AUC (mean ± std, 5 seeds)")
    h = [plt.Line2D([], [], color=COLOR[b], marker=MARKER[b], ls="", ms=4, label=NAME[b]) for b in MAIN]
    h += [plt.Line2D([], [], color="black", ls="--", label="attack prevalence (random ranking)"),
          plt.Line2D([], [], color="#555555", marker="o", mfc="white", ls="", ms=4, label="hollow: mean below prevalence")]
    fig.legend(handles=h, loc="outside lower center", ncol=4, frameon=False)
    save(fig, out, "fig3_pr_auc_vs_prevalence")


def fig4(d: Data, out: Path):
    """Neural networks only; the tree baselines' nodes / comparisons are in Table 5 (different units)."""
    eff = json.loads(Path("outputs/grid_w1/efficiency.json").read_text())
    chosen = {"T1": ("transformer", {"d_model": 32, "n_layers": 2, "d_ff": 64}), "B1c": ("mlp", {"hidden": [256, 128, 64]}),
              "B2c": ("cnn_lstm", {})}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True, layout="constrained")
    for b, (m, ov) in chosen.items():
        xs = {"p": [], "f": []}
        y = []
        for s, task, t in directions():
            nf, nc = SHAPE[task]
            e = next(x for x in eff if x["model"] == m and x["overrides"] == ov and x["n_features"] == nf
                     and x["n_classes"] == nc)
            xs["p"].append(e["params"])
            xs["f"].append(e["flops"])
            y.append(d.vals(b, s, task, t).mean())
        for ax, k in zip(axes, ("p", "f")):
            ax.scatter(np.mean(xs[k]), np.mean(y), s=40, marker=MARKER[b], color=COLOR[b], zorder=3)
            ax.annotate(NAME[b], (np.mean(xs[k]), np.mean(y)), textcoords="offset points", xytext=(5, 4), fontsize=6.5)
    for ax in axes:
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.margins(x=0.3, y=0.25)
    axes[0].xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1e4, 2e4, 5e4, 1e5, 2e5, 5e5]))
    axes[0].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:.0f}k"))
    axes[0].set_xlabel("trainable parameters")
    axes[1].set_xlabel("FLOPs per flow")
    axes[0].set_ylabel("cross-domain macro-F1\n(mean over 10 directions)")
    save(fig, out, "fig4_efficiency_vs_cross_domain")


def fig5(d: Data, out: Path):
    classes = ["Benign", "DoS", "DDoS", "BruteForce", "Web", "Botnet"]
    rs = [r for r in d.grid if r["spec"]["block"] == "T1" and r["spec"]["phase"] == "final"
          and r["spec"]["source"] == "cic2017" and r["spec"]["task"] == "a_family"]
    assert len(rs) == 5
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, ds, title in zip(axes, ("cic2017", "cic2018"), ("in-domain: CIC-IDS2017 test", "cross-domain: CSE-CIC-IDS2018 test")):
        c = np.sum([np.asarray(r["tests"][ds]["argmax"]["confusion"], dtype=np.float64) for r in rs], axis=0)
        sup = c.sum(1) / len(rs)
        n = c / np.maximum(c.sum(1, keepdims=True), 1)
        ax.imshow(n, cmap="cividis", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                if c[i, j] > 0:
                    ax.text(j, i, f"{100 * n[i, j]:.0f}" if n[i, j] >= 0.005 else "<1", ha="center", va="center",
                            fontsize=6.5, color="black" if n[i, j] > 0.6 else "white")
        ax.set_xticks(range(6), classes, rotation=40, ha="right")
        ax.set_yticks(range(6), [f"{k} ({int(s):,})" for k, s in zip(classes, sup)])
        ax.set_xlabel("predicted")
        ax.set_title(title)
        ax.grid(False)
    axes[0].set_ylabel("true family (test rows)")
    fig.suptitle("T1 (trained on CIC-IDS2017): row-normalized confusion, % (summed over 5 seeds)", fontsize=8)
    fig.tight_layout()
    save(fig, out, "fig5_t1_confusion_cic2017_to_cic2018")


def fig6(out: Path):
    sh = json.loads(Path("outputs/shift/shift_summary.json").read_text())["directions"]
    groups = [("Scenario A", [x for x in sh if x["task"] == "a_family"], 8),
              ("Scenario B", [x for x in sh if x["task"] != "a_family"], 5)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.6), gridspec_kw={"width_ratios": [2, 7]}, layout="constrained")
    for ax, (title, ds, k) in zip(axes, groups):
        feats = ds[0]["features"]
        top = []
        for x in ds:
            for j in np.argsort(-np.asarray(x["variants"]["all"]["D"]))[:k]:
                if j not in top:
                    top.append(j)
        m = np.array([[x["variants"]["all"]["D"][j] for x in ds] for j in top])
        order = np.argsort(-m.mean(1))
        m, top = m[order], [top[i] for i in order]
        im = ax.imshow(m, cmap="cividis", vmin=0, vmax=1, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                        color="black" if m[i, j] > 0.6 else "white")
        ax.set_yticks(range(len(top)), [feats[j] for j in top], fontsize=6)
        ax.set_xticks(range(len(ds)), [dname(x["source"], x["task"], x["target"]) for x in ds], rotation=40, ha="right")
        ax.set_title(f"{title}\n(top {k} per direction)")
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.6, label="KS D (source train vs target test)")
    save(fig, out, "fig6_top_shifted_features")


def fig7(out: Path):
    a = json.loads(Path("outputs/posthoc/attrib_summary.json").read_text())
    sh = {(x["source"], x["task"], x["target"]): x for x in json.loads(Path("outputs/shift/shift_summary.json").read_text())["directions"]}
    link = {(x["source"], x["task"], x["target"]): x for x in
            json.loads(Path("outputs/linking/linking_summary.json").read_text())["id_vs_cross"] if x["model"] == "T1"}
    imp: dict = {}
    for r in a["records"]:
        if r["block"] == "T1":
            imp.setdefault((r["source"], r["task"], r["test"]), []).append(r["importance"])
    imp = {k: np.mean(v, 0) for k, v in imp.items()}
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.3), layout="constrained")
    for ax, (s, task, t) in zip(axes.ravel(), directions()):
        i_id, i_cr = imp[(s, task, s)], imp[(s, task, t)]
        D = np.asarray(sh[(s, task, t)]["variants"]["all"]["D"])
        feats = sh[(s, task, t)]["features"]
        sc = ax.scatter(i_id, i_cr, c=D, cmap="cividis", vmin=0, vmax=1, s=9, edgecolor="#555555", linewidth=0.3)
        hi = max(i_id.max(), i_cr.max()) * 1.08
        ax.plot([0, hi], [0, hi], color="#888888", lw=0.6, ls="--")
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        j = int(np.argmax(np.abs(i_cr - i_id)))
        ax.annotate(feats[j], (i_id[j], i_cr[j]), fontsize=5, xytext=(0.04 * hi, 0.62 * hi), textcoords="data",
                    arrowprops={"arrowstyle": "-", "lw": 0.4, "color": "#555555"})
        lk = link[(s, task, t)]
        ax.set_title(dname(s, task, t), fontsize=7)
        ax.set_aspect("equal")
        ax.text(0.97, 0.04, f"ρ = {lk['spearman']:.2f}\ntop-10: {lk['top10_overlap']}/10", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=6)
        ax.tick_params(labelsize=5.5)
    fig.supxlabel("in-domain importance (source test)", fontsize=8)
    fig.supylabel("cross-domain importance (target test)", fontsize=8)
    fig.colorbar(sc, ax=axes, shrink=0.7, label="KS D (feature shift)")
    save(fig, out, "fig7_t1_importance_in_vs_cross")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/paper")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    d = Data()
    for f in (table1, table2, table3, table4, table5):
        f(d, out)
    table6(out)
    table7(out)
    for f in (fig1, fig2, fig3, fig4, fig5):
        f(d, out)
    fig6(out)
    fig7(out)
    print("\n".join(sorted(p.name for p in out.iterdir())))


if __name__ == "__main__":
    main()
