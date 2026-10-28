"""Paired statistical tests on the grid results (docs/SPLIT_PLAN.md section 8.1). Local CPU work.

    python -m nidsx.stats --summaries outputs/grid_w1/grid_summary.json outputs/grid_w2/grid_summary.json \
        --out outputs/stats
    python -m nidsx.stats --adapt outputs/adapt/adapt_summary.json --out outputs/stats     # section 10.5
    python -m nidsx.stats --summaries <w1> <w2> --dann outputs/grid_dann/grid_summary.json --out outputs/stats  # 10.8

Per cell: paired t-test over seeds (seed i with seed i). Across cells: Wilcoxon signed-rank on per-cell seed
means. Friedman omnibus tests. Holm-Bonferroni within each (metric, level) family.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats as st

METRICS = {"macro_f1": lambda t: t["argmax"]["macro_f1"], "balanced_acc": lambda t: t["argmax"]["balanced_acc"],
           "pr_auc": lambda t: t.get("pr_auc")}
CONFIGS = [("cic2017", "a_family", ["cic2018"]), ("cic2018", "a_family", ["cic2017"]),
           ("nf_unsw", "b_binary", ["nf_ton", "nf_cic2018"]), ("nf_ton", "b_binary", ["nf_unsw", "nf_cic2018"]),
           ("nf_cic2018", "b_binary", ["nf_unsw", "nf_ton"]), ("nf_ton", "b_family", ["nf_cic2018"]),
           ("nf_cic2018", "b_family", ["nf_ton"])]
DG_COMPARISONS = ["T2", "B1c", "B2c"]
DA_COMPARISONS = ["T3", "T4"]
DA_BLOCKS = {"T3", "T4", "T5"}       # trained per direction: cells are keyed by target


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


class Results:
    def __init__(self, runs: list[dict]):
        self.cells: dict = {}
        for r in runs:
            sp = r["spec"]
            if sp["phase"] != "final":
                continue
            for ds, t in r["tests"].items():
                self.cells.setdefault((sp["block"], sp["source"], sp["task"], sp.get("target"), ds), {})[sp["seed"]] = t

    def values(self, block, source, task, target, ds, metric) -> np.ndarray | None:
        c = self.cells[(block, source, task, target, ds)]
        v = [METRICS[metric](c[s]) for s in sorted(c)]
        if len(v) != 5:
            raise ValueError(f"{block} {source} {task} {target} {ds}: {len(v)} seeds")
        return None if v[0] is None else np.asarray(v, dtype=np.float64)


def cell_pairs(res: Results, metric: str, dg=DG_COMPARISONS, da=DA_COMPARISONS):
    """(comparison, setting, cell name, T1 values, B values) for every cell of section 8.1."""
    for b in dg:
        for s, task, targets in CONFIGS:
            for setting, tests in (("in-domain", [s]), ("cross-domain", targets)):
                for ds in tests:
                    a, v = res.values("T1", s, task, None, ds, metric), res.values(b, s, task, None, ds, metric)
                    if a is not None:
                        yield b, setting, f"{s}/{task} -> {ds}", a, v
    for b in da:
        for s, task, targets in CONFIGS:
            for t in targets:
                for setting, ds in (("in-domain", s), ("cross-domain", t)):
                    a, v = res.values("T1", s, task, None, ds, metric), res.values(b, s, task, t, ds, metric)
                    if a is not None:
                        yield b, setting, f"{s}/{task} -> {t}" + (" (source test)" if ds == s else ""), a, v


GROUPS = [("T1/T2/T3/T4", "cross-domain", ["T1", "T2", "T3", "T4"]),
          ("T1/B1c/B2c", "in-domain", ["T1", "B1c", "B2c"]), ("T1/B1c/B2c", "cross-domain", ["T1", "B1c", "B2c"])]


def tree_runs(paths: list[Path], rule_path: Path) -> list[dict]:
    """Tree runs in the grid-summary layout, reported variant only (section 8.2)."""
    rule = json.loads(rule_path.read_text())
    out = []
    for p in paths:
        for r in json.loads(p.read_text())["runs"]:
            v = rule[r["spec"]["model"]]["reported_rule"]
            out.append({"spec": {**r["spec"], "phase": "final"},
                        "tests": {ds: {"argmax": t[v]["argmax"], "pr_auc": t[v].get("pr_auc")} for ds, t in r["tests"].items()}})
    return out


def run(summaries: list[Path], out: Path, runs: list[dict] | None = None, dg=DG_COMPARISONS, da=DA_COMPARISONS,
        groups=GROUPS, name: str = "stats", extra_inputs: list[str] | None = None, **report):
    runs = [r for p in summaries for r in json.loads(p.read_text())["runs"]] + (runs or [])
    res = Results(runs)
    out.mkdir(parents=True, exist_ok=True)
    result = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "inputs": [str(p) for p in summaries] + (extra_inputs or []), "metrics": {}}
    for metric in METRICS:
        cells, agg = [], {}
        for b, setting, cell, a, v in cell_pairs(res, metric, dg, da):
            d = v - a
            if np.allclose(d, d[0], rtol=0, atol=0):
                p, tstat = None, None
            else:
                tt = st.ttest_rel(v, a)
                p, tstat = float(tt.pvalue), float(tt.statistic)
            cells.append({"comparison": b, "setting": setting, "cell": cell, "mean_t1": float(a.mean()),
                          "mean_b": float(v.mean()), "mean_diff": float(d.mean()), "seeds_b_better": int((d > 0).sum()),
                          "t": tstat, "p": p})
            agg.setdefault((b, setting), []).append((float(a.mean()), float(v.mean())))
        tested = [c for c in cells if c["p"] is not None]
        for c, pa in zip(tested, holm([c["p"] for c in tested])):
            c["p_holm"] = pa
        wil = []
        for (b, setting), pairs in agg.items():
            a, v = np.array(pairs).T
            d = v - a
            w = st.wilcoxon(v, a, method="exact") if np.any(d != 0) else None
            wil.append({"comparison": b, "setting": setting, "n_cells": len(d), "mean_diff": float(d.mean()),
                        "median_diff": float(np.median(d)), "cells_b_better": int((d > 0).sum()),
                        "statistic": float(w.statistic) if w else None, "p": float(w.pvalue) if w else 1.0})
        for wi, pa in zip(wil, holm([w["p"] for w in wil])):
            wi["p_holm"] = pa
        fried = []
        for label, setting, blocks in groups:
            cols = {b: [] for b in blocks}
            for s, task, targets in CONFIGS:
                for ds in ([s] if setting == "in-domain" else targets):
                    vals = {}
                    for b in blocks:
                        tgt = ds if b in DA_BLOCKS else None
                        x = res.values(b, s, task, tgt, ds, metric)
                        vals[b] = None if x is None else float(x.mean())
                    if all(x is not None for x in vals.values()):
                        for b in blocks:
                            cols[b].append(vals[b])
            n = len(cols[blocks[0]])
            if n < 3:
                continue
            f = st.friedmanchisquare(*[cols[b] for b in blocks])
            ranks = np.mean([st.rankdata([-cols[b][i] for b in blocks]) for i in range(n)], axis=0)
            fried.append({"blocks": label, "setting": setting, "n_cells": n, "chi2": float(f.statistic),
                          "p": float(f.pvalue), "mean_rank": dict(zip(blocks, ranks.tolist()))})
        for fi, pa in zip(fried, holm([f["p"] for f in fried])):
            fi["p_holm"] = pa
        result["metrics"][metric] = {"cells": cells, "wilcoxon": wil, "friedman": fried}
    if name == "trees_stats":
        result["below_prevalence"] = below_prevalence(res)
    elif name == "dann_stats":
        result["below_prevalence"] = below_prevalence(res, ("T1", "T3", "T4", "T5"))
    (out / f"{name}_summary.json").write_text(json.dumps(result, indent=1))
    write_report(result, out, name=f"{name}_report.txt", **report)
    return result


def below_prevalence(res: Results, blocks=("T1", "T3", "T4", "B1c", "B2c", "B3", "B4")) -> list[dict]:
    """Section 8.2 descriptive: binary cross-domain cells with PR-AUC below the target attack prevalence."""
    out = []
    for b in blocks:
        cells, runs_below, n_runs = [], 0, 0
        for s, task, targets in CONFIGS:
            for t in targets:
                c = res.cells.get((b, s, task, t if b in DA_BLOCKS else None, t))
                if c is None or c[0].get("pr_auc") is None:
                    continue
                sup = np.asarray(c[0]["argmax"]["per_class"]["support"], dtype=np.float64)
                prev = float(sup[1] / sup.sum())
                v = np.array([c[k]["pr_auc"] for k in sorted(c)])
                runs_below += int((v < prev).sum())
                n_runs += len(v)
                cells.append({"cell": f"{s}/{task} -> {t}", "prevalence": prev, "mean_pr_auc": float(v.mean()),
                              "below": bool(v.mean() < prev)})
        out.append({"block": b, "cells_below": sum(c["below"] for c in cells), "n_cells": len(cells),
                    "runs_below": runs_below, "n_runs": n_runs, "cells": cells})
    return out


def _p(p) -> str:
    return "n/a" if p is None else (f"{p:.2e}" if p < 1e-3 else f"{p:.4f}")


def write_report(result: dict, out: Path, name: str = "stats_report.txt",
                 title: str = "Paired tests on the grid results (docs/SPLIT_PLAN.md section 8.1)",
                 legend: str = "diff = B - T1; * = Holm-adjusted p < 0.05 within the (metric, level) family",
                 cols: tuple[str, str, str, str] = ("B vs T1", "T1", "B", "B better")):
    L = ["=" * 120, title, f"generated {result['generated_utc']} | inputs: {', '.join(result['inputs'])}", "=" * 120, legend]
    for metric, m in result["metrics"].items():
        L.append(f"\n##### {metric}")
        L.append(f"\n  Across cells: Wilcoxon signed-rank on per-cell seed means (Holm over {len(m['wilcoxon'])} tests)")
        L.append(f"    {cols[0]:<9}{'setting':<14}{'cells':>6}{'mean diff':>11}{'median':>9}{cols[3]:>10}{'p':>10}{'p Holm':>10}")
        for w in m["wilcoxon"]:
            L.append(f"    {w['comparison']:<9}{w['setting']:<14}{w['n_cells']:>6}{w['mean_diff']:>+11.4f}{w['median_diff']:>+9.4f}"
                     f"{str(w['cells_b_better']) + '/' + str(w['n_cells']):>10}{_p(w['p']):>10}{_p(w['p_holm']):>10}"
                     + (" *" if w["p_holm"] < 0.05 else ""))
        if m["friedman"]:
            L.append(f"\n  Friedman omnibus (Holm over {len(m['friedman'])} tests; mean rank, 1 = best)")
            for f in m["friedman"]:
                L.append(f"    {f['blocks']:<12}{f['setting']:<14} n={f['n_cells']:<3} chi2 {f['chi2']:7.3f}  p {_p(f['p']):>9}  "
                         f"p Holm {_p(f['p_holm']):>9}{' *' if f['p_holm'] < 0.05 else '  '}  ranks "
                         + ", ".join(f"{b} {r:.2f}" for b, r in f["mean_rank"].items()))
        n_t = sum(c["p"] is not None for c in m["cells"])
        L.append(f"\n  Per cell: paired t-test over 5 seeds (Holm over {n_t} tests; "
                 f"{len(m['cells']) - n_t} cells with zero-variance differences not tested)")
        L.append(f"    {cols[0]:<9}{'setting':<14}{'cell':<44}{cols[1]:>8}{cols[2]:>8}{'diff':>9}{'seeds':>6}{'p':>10}{'p Holm':>10}")
        for c in m["cells"]:
            L.append(f"    {c['comparison']:<9}{c['setting']:<14}{c['cell']:<44}{c['mean_t1']:>8.4f}{c['mean_b']:>8.4f}"
                     f"{c['mean_diff']:>+9.4f}{str(c['seeds_b_better']) + '/5':>6}{_p(c['p']):>10}{_p(c.get('p_holm')):>10}"
                     + (" *" if c.get("p_holm") is not None and c["p_holm"] < 0.05 else ""))
    if "below_prevalence" in result:
        L.append("\n##### Descriptive: binary cross-domain cells with seed-mean PR-AUC below the target attack prevalence")
        for x in result["below_prevalence"]:
            L.append(f"    {x['block']:<5} cells {x['cells_below']}/{x['n_cells']}   runs {x['runs_below']}/{x['n_runs']}   "
                     + ", ".join(f"{c['cell'].split('/')[0]}->{c['cell'].split(' -> ')[1]} {c['mean_pr_auc']:.3f}"
                                 f"{'<' if c['below'] else '>='}{c['prevalence']:.3f}" for c in x["cells"]))
    (out / name).write_text("\n".join(L) + "\n")


def run_friedman_t1_t3_t4(summaries: list[Path], out: Path, blocks=("T1", "T3", "T4"), name: str = "friedman_t1_t3_t4",
                          family: str = "Friedman T1/T3/T4 cross-domain (section 8.1 supplementary); Holm over these 2 tests",
                          title: str = "Friedman T1 / T3 / T4 (no adaptation / CE+MMD / CE+CORAL), cross-domain, per-direction seed means",
                          note: str = "Holm over these 2 tests (separate family, section 8.1)"):
    """Section 8.1 supplementary family: Friedman over T1/T3/T4, cross-domain, on PR-AUC and macro-F1; Holm over
    these 2 tests only. With blocks T1/T3/T4/T5: the section 10.8 family (A)."""
    res = Results([r for p in summaries for r in json.loads(p.read_text())["runs"]])
    tests = []
    for metric in ("pr_auc", "macro_f1"):
        cols = {b: [] for b in blocks}
        cells = []
        for s, task, targets in CONFIGS:
            for t in targets:
                a = res.values("T1", s, task, None, t, metric)
                if a is None:
                    continue
                cols["T1"].append(float(a.mean()))
                for b in blocks[1:]:
                    cols[b].append(float(res.values(b, s, task, t, t, metric).mean()))
                cells.append(f"{s}/{task} -> {t}")
        n = len(cells)
        f = st.friedmanchisquare(*cols.values())
        ranks = np.mean([st.rankdata([-cols[b][i] for b in cols]) for i in range(n)], axis=0)
        tests.append({"metric": metric, "n_cells": n, "cells": cells, "chi2": float(f.statistic), "p": float(f.pvalue),
                      "mean_rank": dict(zip(cols, ranks.tolist())), "means": {b: float(np.mean(v)) for b, v in cols.items()}})
    for t, pa in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = pa
    doc = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "inputs": [str(p) for p in summaries],
           "family": family, "tests": tests}
    (out / f"{name}.json").write_text(json.dumps(doc, indent=1))
    L = [title, f"generated {doc['generated_utc']}; {note}", ""]
    for t in tests:
        L.append(f"{t['metric']:<9} n={t['n_cells']:<3} chi2 {t['chi2']:7.3f}  p {_p(t['p']):>9}  p Holm {_p(t['p_holm']):>9}"
                 f"{' *' if t['p_holm'] < 0.05 else '  '}  mean rank (1 = best) "
                 + ", ".join(f"{b} {r:.2f}" for b, r in t["mean_rank"].items())
                 + "  | means " + ", ".join(f"{b} {m:.4f}" for b, m in t["means"].items()))
    (out / f"{name}.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def domain_accuracy(dann: Path) -> list[dict]:
    """Section 10.8 descriptive: domain-classifier training-batch accuracy at the best epoch, per T5 direction."""
    by: dict = {}
    for r in json.loads(dann.read_text())["runs"]:
        sp, f = r["spec"], r["fit"]
        h = next(e for e in f["history"] if e["epoch"] == f["best_epoch"])
        by.setdefault(f"{sp['source']}/{sp['task']} -> {sp['target']}", []).append(
            (h["domain_acc"], h["align_weight"], f["best_epoch"]))
    return [{"cell": c, "n_seeds": len(v), "mean_domain_acc": float(np.mean([x[0] for x in v])),
             "min_domain_acc": float(np.min([x[0] for x in v])), "max_domain_acc": float(np.max([x[0] for x in v])),
             "mean_grl_lambda": float(np.mean([x[1] for x in v])), "mean_best_epoch": float(np.mean([x[2] for x in v]))}
            for c, v in by.items()]


def run_dann(summaries: list[Path], dann: Path, out: Path):
    """Section 10.8: (A) Friedman T1/T3/T4/T5 cross-domain (Holm over its 2 tests); (B) T5 vs T1 paired family
    (per-cell t-tests, Wilcoxon across cells; Holm per (metric, level) within the section); descriptives."""
    allp = summaries + [dann]
    run_friedman_t1_t3_t4(allp, out, blocks=("T1", "T3", "T4", "T5"), name="friedman_t1_t3_t4_t5",
                          family="Friedman T1/T3/T4/T5 cross-domain (section 10.8 family A); Holm over these 2 tests",
                          title="Friedman T1 / T3 / T4 / T5 (no adaptation / CE+MMD / CE+CORAL / CE+DANN), cross-domain, "
                                "per-direction seed means",
                          note="Holm over these 2 tests (section 10.8 family A; the section 8.1 T1/T3/T4 test is unchanged)")
    result = run(allp, out, dg=[], da=["T5"], groups=[], name="dann_stats",
                 title="T5 (CE + DANN) vs T1 (docs/SPLIT_PLAN.md section 10.8 family B)",
                 legend="diff = T5 - T1; * = Holm-adjusted p < 0.05 within the (metric, level) family of section 10.8 only")
    dom = domain_accuracy(dann)
    result["domain_accuracy"] = dom
    (out / "dann_stats_summary.json").write_text(json.dumps(result, indent=1))
    L = ["\n##### Descriptive: T5 domain-classifier accuracy on training batches at the best epoch (0.5 = not separable)"]
    for d in dom:
        L.append(f"    {d['cell']:<38} acc mean {d['mean_domain_acc']:.3f} (min {d['min_domain_acc']:.3f}, "
                 f"max {d['max_domain_acc']:.3f})  GRL lambda {d['mean_grl_lambda']:.3f}  best epoch {d['mean_best_epoch']:.1f}")
    with open(out / "dann_stats_report.txt", "a") as fh:
        fh.write("\n".join(L) + "\n")


def run_adapt(summary: Path, out: Path):
    """Section 10.5: target-std vs source-std of the same saved models. Per (model, direction): paired t-test over
    seeds; per model: Wilcoxon over the directions' seed means; Holm within each (metric, level) family."""
    recs = json.loads(summary.read_text())["records"]
    groups: dict = {}
    for r in recs:
        groups.setdefault((r["block"], r["source"], r["task"], r["target"]), {})[r["seed"]] = r
    result = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "input": str(summary), "metrics": {}}
    for metric, f in METRICS.items():
        cells, per_model = [], {}
        for (b, s, task, t), by_seed in sorted(groups.items()):
            if len(by_seed) != 5:
                raise ValueError(f"{b} {s} {task} -> {t}: {len(by_seed)} seeds")
            rs = [by_seed[k] for k in sorted(by_seed)]
            if f(rs[0]["source_std"]) is None:
                continue
            a = np.array([f(r["source_std"]) for r in rs])
            v = np.array([f(r["target_std"]) for r in rs])
            d = v - a
            tt = None if np.allclose(d, d[0], rtol=0, atol=0) else st.ttest_rel(v, a)
            cells.append({"comparison": b, "setting": "cross-domain", "cell": f"{s}/{task} -> {t}",
                          "mean_t1": float(a.mean()), "mean_b": float(v.mean()), "mean_diff": float(d.mean()),
                          "seeds_b_better": int((d > 0).sum()), "t": float(tt.statistic) if tt else None,
                          "p": float(tt.pvalue) if tt else None})
            per_model.setdefault(b, []).append((float(a.mean()), float(v.mean())))
        tested = [c for c in cells if c["p"] is not None]
        for c, pa in zip(tested, holm([c["p"] for c in tested])):
            c["p_holm"] = pa
        wil = []
        for b, pairs in per_model.items():
            a, v = np.array(pairs).T
            d = v - a
            w = st.wilcoxon(v, a, method="exact") if np.any(d != 0) else None
            wil.append({"comparison": b, "setting": "cross-domain", "n_cells": len(d), "mean_diff": float(d.mean()),
                        "median_diff": float(np.median(d)), "cells_b_better": int((d > 0).sum()),
                        "statistic": float(w.statistic) if w else None, "p": float(w.pvalue) if w else 1.0})
        for wi, pa in zip(wil, holm([w["p"] for w in wil])):
            wi["p_holm"] = pa
        result["metrics"][metric] = {"cells": cells, "wilcoxon": wil, "friedman": []}
    (out / "adapt_stats_summary.json").write_text(json.dumps(result, indent=1))
    result["inputs"] = [result["input"]]
    write_report(result, out, name="adapt_stats_report.txt",
                 title="Target-std vs source-std, same saved models (docs/SPLIT_PLAN.md section 10.5)",
                 legend="diff = target-std - source-std; seeds/cells = how many have target-std > source-std; "
                        "* = Holm-adjusted p < 0.05 within the (metric, level) family",
                 cols=("model", "src-std", "tgt-std", "T better"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", nargs="+")
    ap.add_argument("--adapt")
    ap.add_argument("--friedman-t1-t3-t4", action="store_true")
    ap.add_argument("--trees", nargs="+", help="trees_summary.json files: section 8.2 family T1 vs B3/B4")
    ap.add_argument("--dann", help="grid_summary.json of nids-xdomain-grid-dann: section 10.8 families")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.dann:
        run_dann([Path(p) for p in a.summaries], Path(a.dann), Path(a.out))
    elif a.friedman_t1_t3_t4:
        run_friedman_t1_t3_t4([Path(p) for p in a.summaries], Path(a.out))
    elif a.trees:
        tr = [Path(p) for p in a.trees]
        run([Path(p) for p in a.summaries], Path(a.out), runs=tree_runs(tr, tr[0].parent.parent / "trees_loss_rule.json"),
            dg=["B3", "B4"], da=[], groups=[("T1/B3/B4", "in-domain", ["T1", "B3", "B4"]),
                                            ("T1/B3/B4", "cross-domain", ["T1", "B3", "B4"])],
            name="trees_stats", extra_inputs=[str(p) for p in tr], title="T1 vs tree baselines B3 (RF) / B4 (XGBoost), reported variants (docs/SPLIT_PLAN.md "
                                      "section 8.2)",
            legend="diff = B - T1; * = Holm-adjusted p < 0.05 within the (metric, level) family of section 8.2 only")
    elif a.adapt:
        run_adapt(Path(a.adapt), Path(a.out))
    else:
        run([Path(p) for p in a.summaries], Path(a.out))


if __name__ == "__main__":
    main()
