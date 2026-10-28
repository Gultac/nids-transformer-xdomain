"""Section 11 robustness experiments, local analysis from committed outputs (docs/SPLIT_PLAN.md section 11):
E1 BBSE statistics and Table 10, E2 lambda-sensitivity statistics, Table 11 and Fig 8, all tests in
outputs/stats/e1_e2_stats_summary.json.

    python -m nidsx.robust --out outputs           # needs outputs/bbse/*.json; E2 parts only if outputs/e2 exists
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats as st

from .stats import CONFIGS, holm

E1_BLOCKS = ["T1", "B1c", "B2c", "B3", "B4"]
NAME = {"T1": "Transformer (T1)", "B1c": "MLP (B1c)", "B2c": "CNN-LSTM (B2c)", "B3": "Random Forest (B3)",
        "B4": "XGBoost (B4)", "T3": "MMD (T3)", "T4": "CORAL (T4)"}
SHORT = {"cic2017": "CIC17", "cic2018": "CIC18", "nf_unsw": "UNSW", "nf_ton": "ToN", "nf_cic2018": "NF-CIC18"}
METRICS = ["macro_f1", "balanced_acc", "pr_auc"]
LAMBDAS = [0.1, 0.3, 1.0, 3.0]
E2_SEEDS = [0, 1, 2]
ALIGN = {"T3": "mmd", "T4": "coral"}


def directions():
    return [(s, task, t) for s, task, targets in CONFIGS for t in targets]


def dname(s, task, t) -> str:
    return f"{SHORT[s]}→{SHORT[t]}" + (" (fam.)" if task == "b_family" else "")


def ms(v, d=3) -> str:
    v = np.asarray(v, dtype=np.float64)
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v.mean():.{d}f}"


def wilcoxon(a: np.ndarray, b: np.ndarray) -> dict:
    """Two-sided exact Wilcoxon of b vs a on paired cell means; p = 1 if all differences are 0."""
    d = b - a
    w = st.wilcoxon(b, a, method="exact") if np.any(d != 0) else None
    return {"n_cells": int(len(d)), "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
            "cells_b_better": int((d > 0).sum()), "statistic": float(w.statistic) if w else None,
            "p": float(w.pvalue) if w else 1.0}


def friedman(cols: dict[str, list[float]]) -> dict:
    names = list(cols)
    n = len(cols[names[0]])
    f = st.friedmanchisquare(*[cols[b] for b in names])
    ranks = np.mean([st.rankdata([-cols[b][i] for b in names]) for i in range(n)], axis=0)
    return {"n_cells": n, "chi2": float(f.statistic), "p": float(f.pvalue), "mean_rank": dict(zip(names, ranks.tolist())),
            "means": {b: float(np.mean(v)) for b, v in cols.items()}}


def write_table(out: Path, name: str, header: list[str], rows: list[list], title: str, notes: list[str]):
    import csv
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    md = [f"# {title}", "", "| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""] + [f"- {n}" for n in notes]
    (out / f"{name}.md").write_text("\n".join(md) + "\n")


# --------------------------------------------------------------------------------------------- E1


def e1_cells(root: Path) -> dict:
    """(block, source, task, target) -> {seed: direction record}."""
    cells: dict = {}
    for part in ("nn", "trees"):
        s = json.loads((root / "bbse" / f"bbse_{part}_summary.json").read_text())
        if s["missing"]:
            raise ValueError(f"bbse {part}: missing models {s['missing'][:5]}")
        for r in s["records"]:
            for t, d in r["directions"].items():
                cells.setdefault((r["block"], r["source"], r["task"], t), {})[r["seed"]] = d
    return cells


def e1(root: Path, paper: Path) -> dict:
    cells = e1_cells(root)
    val = lambda c, rule, var, m: np.array([c[k][rule][var].get(m, np.nan) for k in sorted(c)], dtype=np.float64)  # noqa: E731
    res = {"family": "E1 (section 11): BBSE - uncorrected, primary decision rule; Holm within each metric", "metrics": {}}
    for m in METRICS:
        per_cell, per_model = [], []
        for b in E1_BLOCKS:
            a_means, b_means = [], []
            for s, task, t in directions():
                if m == "pr_auc" and task != "b_binary":
                    continue
                c = cells[(b, s, task, t)]
                if len(c) != 5:
                    raise ValueError(f"E1 {b} {s} {task} -> {t}: {len(c)} seeds")
                u, v = val(c, "primary", "uncorrected", m), val(c, "primary", "bbse", m)
                d = v - u
                tt = None if np.allclose(d, d[0], rtol=0, atol=0) else st.ttest_rel(v, u)
                per_cell.append({"model": b, "cell": f"{s}/{task} -> {t}", "mean_uncorrected": float(u.mean()),
                                 "mean_bbse": float(v.mean()), "mean_diff": float(d.mean()), "seeds_bbse_better": int((d > 0).sum()),
                                 "t": float(tt.statistic) if tt else None, "p": float(tt.pvalue) if tt else None})
                a_means.append(u.mean())
                b_means.append(v.mean())
            per_model.append({"model": b, **wilcoxon(np.array(a_means), np.array(b_means))})
        tested = [c for c in per_cell if c["p"] is not None]
        for c, pa in zip(tested, holm([c["p"] for c in tested])):
            c["p_holm"] = pa
        for w, pa in zip(per_model, holm([w["p"] for w in per_model])):
            w["p_holm"] = pa
        res["metrics"][m] = {"wilcoxon": per_model, "cells": per_cell, "n_cells_tested": len(tested)}
    # descriptives: estimation diagnostics, oracle prior, secondary binary argmax rule
    diag = []
    for b in E1_BLOCKS:
        for s, task, t in directions():
            c = cells[(b, s, task, t)]
            rs = [c[k] for k in sorted(c)]
            row = {"model": b, "cell": f"{s}/{task} -> {t}",
                   "l1_prior_error": [r["primary"]["l1_prior_error"] for r in rs],
                   "cond": [r["primary"]["cond"] for r in rs], "method": [r["primary"]["method"] for r in rs],
                   "n_clipped": [r["primary"]["n_clipped"] for r in rs],
                   "prior_true": rs[0]["primary"]["prior_true"],
                   "prior_hat_mean": np.mean([r["primary"]["prior_hat"] for r in rs], axis=0).tolist(),
                   "reproduction_flags": sum(r["reproduction"]["flag"] for r in rs)}
            for var in ("uncorrected", "bbse", "oracle_prior"):
                for m in METRICS:
                    v = [r["primary"][var].get(m) for r in rs]
                    row[f"{var}_{m}"] = None if v[0] is None else float(np.mean(v))
            if "argmax" in rs[0]:
                row["argmax_rule_macro_f1"] = {var: float(np.mean([r["argmax"][var]["macro_f1"] for r in rs]))
                                               for var in ("uncorrected", "bbse", "oracle_prior")}
            diag.append(row)
    res["cells_descriptive"] = diag
    table10(diag, res, paper)
    return res


def table10(diag: list[dict], res: dict, paper: Path):
    header = ["Model", "Direction", "macro-F1 uncorrected", "macro-F1 BBSE", "macro-F1 oracle prior",
              "bal. acc. uncorrected", "bal. acc. BBSE", "bal. acc. oracle prior", "PR-AUC uncorrected", "PR-AUC BBSE",
              "PR-AUC oracle prior", "L1 prior error (BBSE)", "ridge solutions"]
    rows = []
    f = lambda x: "–" if x is None else f"{x:.3f}"  # noqa: E731
    for b in E1_BLOCKS:
        ds = [d for d in diag if d["model"] == b]
        mean = lambda key: (None if all(d[key] is None for d in ds) else  # noqa: E731
                            float(np.mean([d[key] for d in ds if d[key] is not None])))
        w = {m: next(x for x in res["metrics"][m]["wilcoxon"] if x["model"] == b) for m in METRICS}
        star = lambda m: f" (p_Holm {w[m]['p_holm']:.3f})"  # noqa: E731
        rows.append([f"**{NAME[b]}**", "**mean over directions**",
                     f(mean("uncorrected_macro_f1")), f(mean("bbse_macro_f1")) + star("macro_f1"), f(mean("oracle_prior_macro_f1")),
                     f(mean("uncorrected_balanced_acc")), f(mean("bbse_balanced_acc")) + star("balanced_acc"),
                     f(mean("oracle_prior_balanced_acc")), f(mean("uncorrected_pr_auc")), f(mean("bbse_pr_auc")),
                     f(mean("oracle_prior_pr_auc")), f(float(np.mean([np.mean(d["l1_prior_error"]) for d in ds]))),
                     f"{sum(m == 'ridge' for d in ds for m in d['method'])}/{sum(len(d['method']) for d in ds)}"])
        for d in ds:
            s, rest = d["cell"].split("/", 1)
            task, t = rest.split(" -> ")
            rows.append([NAME[b], dname(s, task, t)] + [f(d[f"{v}_{m}"]) for m in METRICS
                                                          for v in ("uncorrected", "bbse", "oracle_prior")]
                        + [ms(d["l1_prior_error"]), f"{sum(m == 'ridge' for m in d['method'])}/5"])
    write_table(paper, "table10_bbse", header, rows,
                "Table 10. Label-shift correction (BBSE) on the cross-domain test sets (post hoc, SPLIT_PLAN §11 E1)", [
                    "Training-free: the saved final models; weights w from the source-val confusion matrix and the predicted "
                    "label distribution on the unlabeled target DA pool (Lipton et al., 2018). Decision rule: argmax (family "
                    "tasks), the stored source-val threshold (binary), for uncorrected and corrected alike.",
                    "Oracle prior: the same correction with the TRUE target-test prior. A diagnostic upper bound that uses "
                    "target labels; never a method.",
                    "Mean over 5 seeds per direction; model rows: mean over the 10 directions (PR-AUC: 6 binary directions), "
                    "with the Holm-adjusted p of the two-sided exact Wilcoxon BBSE vs uncorrected (Holm over the 5 models, per metric).",
                    "PR-AUC is unchanged by construction when both weights are positive (monotone rescaling of P(attack)).",
                    "L1 prior error: sum_j |q_hat_j - q_j| between the BBSE prior estimate and the true target-test prior, "
                    "mean ± std over seeds. Ridge solutions: cond(C) > 1e6 (RLLS-style regularisation towards w = 1).",
                    "Post-hoc analysis, pre-registered before it was run; target labels are used only for scoring and the oracle row."])


# --------------------------------------------------------------------------------------------- E2


def e2_values(root: Path) -> dict:
    """(cond, source, task, target) -> {seed: cross-domain test record}; cond in T1, (T3|T4, lambda)."""
    runs = [r for p in ("grid_w1", "grid_w2", "e2") for r in json.loads((root / p / "grid_summary.json").read_text())["runs"]]
    out: dict = {}
    for r in runs:
        sp = r["spec"]
        if sp["phase"] != "final" or sp["seed"] not in E2_SEEDS:
            continue
        if sp["block"] == "T1":
            for t, rec in r["tests"].items():
                if t != sp["source"]:
                    out.setdefault(("T1", sp["source"], sp["task"], t), {})[sp["seed"]] = rec
        elif sp["block"] in ("T3", "T4") and "lambda" not in sp:
            out.setdefault(((sp["block"], 1.0), sp["source"], sp["task"], sp["target"]), {})[sp["seed"]] = r["tests"][sp["target"]]
        elif sp["block"] in ("E2_T3", "E2_T4"):
            out.setdefault(((sp["block"][3:], float(sp["lambda"])), sp["source"], sp["task"], sp["target"]), {})[sp["seed"]] = \
                r["tests"][sp["target"]]
    return out


def e2(root: Path, paper: Path) -> dict:
    vals = e2_values(root)
    get = {"macro_f1": lambda r: r["argmax"]["macro_f1"], "pr_auc": lambda r: r.get("pr_auc")}

    def seeds(cond, s, task, t, m):
        c = vals.get((cond, s, task, t), {})
        if sorted(c) != E2_SEEDS:
            raise ValueError(f"E2 {cond} {s} {task} -> {t}: seeds {sorted(c)}")
        return np.array([get[m](c[k]) for k in E2_SEEDS], dtype=np.float64)

    conds = {b: ["T1"] + [(b, lam) for lam in LAMBDAS] for b in ("T3", "T4")}
    label = lambda c: "T1" if c == "T1" else f"lambda={c[1]:g}"  # noqa: E731
    res = {"family": "E2 (section 11): Friedman {T1, lambda} per method and metric (Holm over 4); pairwise Wilcoxon "
                     "lambda vs T1 (Holm over 8 per metric)", "seeds": E2_SEEDS, "summary": {}, "friedman": [], "pairwise": {}}
    for m in ("macro_f1", "pr_auc"):
        dirs = [d for d in directions() if m == "macro_f1" or d[1] == "b_binary"]
        pw = []
        for b in ("T3", "T4"):
            cols = {label(c): [seeds(c, *d, m).mean() for d in dirs] for c in conds[b]}
            res["friedman"].append({"method": b, "metric": m, **friedman(cols)})
            for c in conds[b][1:]:
                pw.append({"method": b, "lambda": c[1], **wilcoxon(np.array(cols["T1"]), np.array(cols[label(c)]))})
            for c in conds[b]:
                per_seed = np.array([np.mean([seeds(c, *d, m)[i] for d in dirs]) for i in range(len(E2_SEEDS))])
                res["summary"].setdefault(m, {})[f"{b}/{label(c)}"] = {
                    "mean_over_directions": float(np.mean(cols[label(c)])), "std_over_seeds": float(per_seed.std(ddof=1)),
                    "per_direction": {dname(*d): [float(x) for x in seeds(c, *d, m)] for d in dirs}}
        for p, pa in zip(pw, holm([p["p"] for p in pw])):
            p["p_holm"] = pa
        res["pairwise"][m] = pw
    for f, pa in zip(res["friedman"], holm([f["p"] for f in res["friedman"]])):
        f["p_holm"] = pa
    res["answer"] = answer(res)
    table11(res, paper)
    fig8(res, paper)
    return res


def answer(res: dict) -> list[str]:
    out = []
    for m in ("macro_f1", "pr_auc"):
        t1 = res["summary"][m]["T3/T1"]["mean_over_directions"]
        for p in res["pairwise"][m]:
            mean = res["summary"][m][f"{p['method']}/lambda={p['lambda']:g}"]["mean_over_directions"]
            if mean > t1:
                out.append(f"{m}: {p['method']} lambda={p['lambda']:g} mean {mean:.4f} > T1 {t1:.4f}; Wilcoxon p {p['p']:.4f}, "
                           f"p_Holm {p['p_holm']:.4f} -> {'significant' if p['p_holm'] < 0.05 else 'not significant'}")
        if not any(r.startswith(m) for r in out):
            out.append(f"{m}: no lambda of T3 or T4 has a higher mean than T1 ({t1:.4f})")
    return out


def table11(res: dict, paper: Path):
    cols = ["T3/T1"] + [f"{b}/lambda={lam:g}" for b in ("T3", "T4") for lam in LAMBDAS]
    header = ["Metric", "Direction", "T1 (no adaptation)"] + [f"{NAME[c.split('/')[0]]}, λ = {c.split('=')[1]}" for c in cols[1:]]
    rows = []
    for m in ("macro_f1", "pr_auc"):
        s = res["summary"][m]
        for dn in s["T3/T1"]["per_direction"]:
            rows.append([m, dn] + [ms(s[c]["per_direction"][dn]) for c in cols])
        rows.append([m, "**mean over directions**"] + [f"**{s[c]['mean_over_directions']:.3f}** ± {s[c]['std_over_seeds']:.3f}"
                                                       for c in cols])
    fr = {(f["method"], f["metric"]): f for f in res["friedman"]}
    notes = ["Cross-domain test sets; mean ± std over seeds 0–2 (λ = 1 and T1: the existing runs, seeds 0–2 only). "
             "Mean rows: mean over directions ± std over seeds of that mean.",
             "Everything except λ is identical to the final T3/T4 runs (CE, d32/l2, per-config learning rate, 5-epoch "
             "warm-up, early stopping on source-val macro-F1). No λ is selected; this is a post-hoc sensitivity analysis "
             "(SPLIT_PLAN §11 E2), pre-registered before it was run.",
             "Friedman over {T1, λ = 0.1, 0.3, 1, 3}, Holm over the 4 tests: " + "; ".join(
                 f"{NAME[b]} {m}: p_Holm {fr[(b, m)]['p_holm']:.3f}" for b in ("T3", "T4") for m in ("macro_f1", "pr_auc")) + ".",
             "Does any λ beat T1? " + " ".join(res["answer"]),
             "With 6 binary directions, no pairwise PR-AUC Wilcoxon can survive Holm over 8 (minimum exact p = 0.031)."]
    write_table(paper, "table11_lambda_sensitivity", header, rows,
                "Table 11. Alignment-weight sensitivity of MMD (T3) and CORAL (T4), cross-domain", notes)


def fig8(res: dict, paper: Path):
    from .paper import save, style
    import matplotlib.pyplot as plt
    style()
    color = {"T3": "#D55E00", "T4": "#56B4E9"}           # checked: CVD dE >= 25 between them, >= 19 vs T1 blue
    marker = {"T3": "o", "T4": "s"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
    for ax, m, ylab, ttl in zip(axes, ("macro_f1", "pr_auc"), ("cross-domain macro-F1", "cross-domain PR-AUC"),
                                ("macro-F1, mean of 10 directions", "PR-AUC, mean of 6 binary directions")):
        s = res["summary"][m]
        t1 = s["T3/T1"]
        ax.axhline(t1["mean_over_directions"], color="#0072B2", ls="--", lw=1.4, zorder=1)
        ax.axhspan(t1["mean_over_directions"] - t1["std_over_seeds"], t1["mean_over_directions"] + t1["std_over_seeds"],
                   color="#0072B2", alpha=0.08, lw=0, zorder=0)
        ax.text(0.085, t1["mean_over_directions"], "T1", color="#333333", va="bottom", ha="left", fontsize=7)
        for b in ("T3", "T4"):
            y = np.array([s[f"{b}/lambda={lam:g}"]["mean_over_directions"] for lam in LAMBDAS])
            e = np.array([s[f"{b}/lambda={lam:g}"]["std_over_seeds"] for lam in LAMBDAS])
            ax.fill_between(LAMBDAS, y - e, y + e, color=color[b], alpha=0.15, lw=0, zorder=2)
            ax.plot(LAMBDAS, y, color=color[b], lw=2, marker=marker[b], ms=5, mec="white", mew=1, zorder=3,
                    label=NAME[b])
            ax.text(LAMBDAS[-1] * 1.08, y[-1], f" {b}", color="#333333", va="center", fontsize=7)
        ax.set_xscale("log")
        ax.set_xticks(LAMBDAS, [f"{lam:g}" for lam in LAMBDAS])
        ax.minorticks_off()
        ax.set_xlim(0.08, 5.0)
        ax.set_xlabel("alignment weight λ (log scale; λ = 1 as in the main runs)")
        ax.set_ylabel(ylab)
        ax.set_title(ttl)
    t1_handle = plt.Line2D([], [], color="#0072B2", ls="--", lw=1.4, label="T1 (no adaptation)")
    fig.legend(handles=[t1_handle] + [h for h in axes[0].get_lines() if h.get_label() in (NAME["T3"], NAME["T4"])],
               loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Fig. 8. MMD / CORAL alignment-weight sensitivity: mean over directions, ± std over seeds 0–2", fontsize=8)
    save(fig, paper, "fig8_lambda_sensitivity")


# --------------------------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    root = Path(ap.parse_args().out)
    paper, stats_dir = root / "paper", root / "stats"
    paper.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)
    doc = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "E1": e1(root, paper)}
    if (root / "e2" / "grid_summary.json").exists():
        doc["E2"] = e2(root, paper)
    (stats_dir / "e1_e2_stats_summary.json").write_text(json.dumps(doc, indent=1, default=float))
    for m in METRICS:
        print(f"E1 {m}: " + ", ".join(f"{w['model']} {w['mean_diff']:+.4f} (p_Holm {w['p_holm']:.3f})"
                                      for w in doc["E1"]["metrics"][m]["wilcoxon"]))
    if "E2" in doc:
        print("\n".join(doc["E2"]["answer"]))


if __name__ == "__main__":
    main()
