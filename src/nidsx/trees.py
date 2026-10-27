"""Tree baselines B3 (Random Forest) and B4 (XGBoost) with TreeSHAP (docs/SPLIT_PLAN.md section 10.6). CPU.

    python -m nidsx.trees all --shard 1/4 --out DIR      # this shard's runs, resumable, budgeted
    python -m nidsx.trees run --spec FILE --out DIR      # one run (spawned by `all`)
    python -m nidsx.trees report --summaries S1 S2 ... --out DIR   # merge shards (local): report + loss rule

Each run fits one model on the source train sample, scores two decision rules from the same fit (argmax and
post-hoc logit adjustment) on source val and on every test set, computes TreeSHAP on the shared attribution rows
(nidsx.rows), and writes result.json last (atomically). Test sets never feed back into any choice.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

from . import data, evaluate
from .common import INPUT, ckey, log
from .common import load_cfg as _load_cfg
from .grid_report import reference_levels
from .rows import attribution_rows

T0 = time.time()
RULES = ("argmax", "la")
EPS = 1e-12


def load_cfg() -> dict:
    cfg = _load_cfg()
    if os.environ.get("NIDSX_SMOKE") == "1":
        t = cfg["trees"]
        t["models"]["rf"]["n_estimators"] = 20
        t["models"]["xgb"]["n_estimators"] = 20
        t["shap"]["rf_trees"] = 3
    return cfg


# --------------------------------------------------------------------------------------------- specs


def est_seconds(spec: dict) -> float:
    """Rough CPU cost (4 cores) for ordering, sharding and the budget check."""
    rows = {"cic2017": 698_480, "cic2018": 866_426, "nf_unsw": 566_180, "nf_ton": 768_060, "nf_cic2018": 743_833}
    scale = rows[spec["source"]] / 800_000
    if spec["model"] == "rf":
        return 120 + 1500 * scale
    return 60 + 360 * scale * (1.0 if spec["task"] != "b_binary" else 0.4)


def all_specs(cfg: dict) -> list[dict]:
    g, t = cfg["grid"], cfg["trees"]
    specs, first_of_shape = [], set()
    for block, model in (("B3", "rf"), ("B4", "xgb")):
        for c in g["configs"]:
            shape = (c["source"].startswith("nf_"), c["task"])
            for seed in g["seeds"]:
                eff = seed == g["seeds"][0] and (model, shape) not in first_of_shape
                if eff:
                    first_of_shape.add((model, shape))
                specs.append({"id": f"{block}__{model}__{ckey(c)}__s{seed}", "block": block, "model": model,
                              "params": t["models"][model], "source": c["source"], "task": c["task"],
                              "tests": c["tests"], "seed": seed, "efficiency": eff})
    return specs


def shard_specs(specs: list[dict], shard: int, n_shards: int) -> list[dict]:
    """Fixed greedy longest-first assignment on estimated cost."""
    load = [0.0] * n_shards
    out: list[list[dict]] = [[] for _ in range(n_shards)]
    for s in sorted(specs, key=lambda s: (-est_seconds(s), s["id"])):
        i = int(np.argmin(load))
        load[i] += est_seconds(s)
        out[i].append(s)
    return out[shard - 1]


# --------------------------------------------------------------------------------------------- one run


def build(spec: dict, k: int, n_jobs: int | None = None):
    p = dict(spec["params"])
    if n_jobs is not None:
        p["n_jobs"] = n_jobs
    if spec["model"] == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(random_state=spec["seed"], **p)
    from xgboost import XGBClassifier
    return XGBClassifier(objective="multi:softprob", num_class=k, eval_metric="mlogloss", random_state=spec["seed"], **p)


def model_classes(model) -> np.ndarray:
    """Original class indices of the model's output columns (XGBoost is trained on encoded present classes)."""
    return getattr(model, "present_", None) if hasattr(model, "present_") else model.classes_


def proba(model, x: np.ndarray, k: int) -> np.ndarray:
    p = model.predict_proba(x)
    cls = model_classes(model)
    if p.shape[1] == k and np.array_equal(cls, np.arange(k)):
        return p.astype(np.float64)
    full = np.zeros((len(x), k))
    full[:, cls] = p
    return full


def rule_logits(p: np.ndarray, prior: np.ndarray, tau: float) -> dict[str, np.ndarray]:
    lp = np.log(p + EPS)
    return {"argmax": lp, "la": lp - tau * np.log(prior)}


def tree_shap(spec: dict, model, x: np.ndarray, y: np.ndarray, cfg: dict) -> np.ndarray:
    """Per-row attributions (n, F) towards each row's true class."""
    if spec["model"] == "xgb":
        import xgboost as xgb
        booster = model.get_booster()
        contrib = booster.predict(xgb.DMatrix(x), pred_contribs=True,
                                  iteration_range=(0, model.best_iteration + 1))     # (n, k', F + 1)
        col = {c: j for j, c in enumerate(model.present_)}
        out = np.zeros((len(y), x.shape[1]))
        for i, c in enumerate(y):
            if c in col:
                out[i] = contrib[i, col[c], :-1]
        return out
    import shap
    t = cfg["trees"]["shap"]
    rng = np.random.default_rng([spec["seed"], zlib.crc32(spec["id"].encode())])
    sub = copy.copy(model)
    sub.estimators_ = [model.estimators_[i] for i in sorted(rng.choice(len(model.estimators_), t["rf_trees"], replace=False))]
    sub.n_estimators = len(sub.estimators_)
    sv = shap.TreeExplainer(sub).shap_values(x, check_additivity=False)
    sv = np.stack(sv, -1) if isinstance(sv, list) else np.asarray(sv)    # (n, F, n_model_classes)
    if sv.ndim == 2:
        sv = sv[..., None]
    col = {c: j for j, c in enumerate(model.classes_)}
    out = np.zeros((len(y), x.shape[1]))
    for i, c in enumerate(y):           # a class the forest never saw gets zero attribution
        if c in col:
            out[i] = sv[i, :, col[c]]
    return out


def comparisons_per_flow(spec: dict, model, x: np.ndarray) -> float:
    """Mean number of split comparisons per flow, summed over the trees used."""
    if spec["model"] == "rf":
        return float(model.decision_path(x)[0].sum(axis=1).mean() - len(model.estimators_))
    booster = model.get_booster()
    leaves = booster.predict(__import__("xgboost").DMatrix(x), pred_leaf=True,
                             iteration_range=(0, model.best_iteration + 1)).reshape(len(x), -1)
    depth_tables = []
    for dump in booster.get_dump(dump_format="json")[: leaves.shape[1]]:
        depths, stack = {}, [(json.loads(dump), 0)]
        while stack:
            node, d = stack.pop()
            if "leaf" in node:
                depths[node["nodeid"]] = d
            else:
                stack += [(c, d + 1) for c in node["children"]]
        depth_tables.append(depths)
    return float(np.mean([sum(depth_tables[j][leaves[i, j]] for j in range(leaves.shape[1])) for i in range(len(x))]))


def efficiency(spec: dict, model, x: np.ndarray, k: int) -> dict:
    out: dict = {}
    if spec["model"] == "rf":
        out["nodes"] = int(sum(e.tree_.node_count for e in model.estimators_))
        out["leaves"] = int(sum(e.tree_.n_leaves for e in model.estimators_))
    else:
        df = model.get_booster().trees_to_dataframe()
        df = df[df["Tree"] < (model.best_iteration + 1) * len(model.present_)]   # multi:softprob: one tree per class per round
        out["nodes"], out["leaves"] = int(len(df)), int((df["Feature"] == "Leaf").sum())
    out["comparisons_per_flow"] = comparisons_per_flow(spec, model, x[:10_000])
    with tempfile.TemporaryDirectory() as d:
        if spec["model"] == "rf":
            import joblib
            path = Path(d) / "m.joblib"
            joblib.dump(model, path)
        else:
            path = Path(d) / "m.ubj"
            model.save_model(path)
        out["size_bytes"] = path.stat().st_size
    reps = 5
    xb = x[:1000]
    for label, jobs in (("cpu1", 1), ("cpu_all", -1)):
        model.set_params(n_jobs=jobs)
        model.predict_proba(xb)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            model.predict_proba(xb)
            ts.append(time.perf_counter() - t0)
        out[f"{label}_batch_ms_per_1k"] = float(np.median(ts) * 1000 * 1000 / len(xb))
    model.set_params(n_jobs=1)
    n_single = 1000 if os.environ.get("NIDSX_SMOKE") != "1" else 20
    t0 = time.perf_counter()
    for i in range(n_single):
        model.predict_proba(x[i:i + 1])
    out["cpu1_single_ms_per_1k"] = (time.perf_counter() - t0) * 1000 * 1000 / n_single
    model.set_params(n_jobs=spec["params"].get("n_jobs", -1))
    return out


def run_one(spec: dict, out: Path):
    cfg = load_cfg()
    rdir = out / "runs" / spec["id"]
    rdir.mkdir(parents=True, exist_ok=True)
    log(f"run {spec['id']}")
    t_all = time.perf_counter()
    k = len(cfg["targets"][spec["task"]]["classes"])
    src, feats = data.load_parts(cfg, spec["source"], spec["task"], ("train", "val", "test"))
    tests = {spec["source"]: src["test"]}
    for ds in spec["tests"]:
        if ds not in tests:
            tests[ds] = data.load_parts(cfg, ds, spec["task"], ("test",))[0]["test"]
    pre = data.Preprocessor(cfg).fit(src["train"].x)
    xs, xv = pre.transform(src["train"].x), pre.transform(src["val"].x)
    ys, yv = src["train"].y, src["val"].y
    prior = data.class_prior(ys, k)
    tau = cfg["loss"]["logit_adjustment_tau"]
    t0 = time.perf_counter()
    if spec["model"] == "xgb":
        # Train on the classes present in the source train sample, encoded 0..k'-1 (all k on the real data; the
        # smoke data lacks classes). Val rows of absent classes are left out of the early-stopping eval set only.
        present = np.unique(ys)
        enc = np.full(k, -1)
        enc[present] = np.arange(len(present))
        model = build(spec, len(present))
        keep = enc[yv] >= 0
        model.fit(xs, enc[ys], eval_set=[(xv[keep], enc[yv[keep]])], verbose=False)
        model.present_ = present
        fit_info = {"best_iteration": int(model.best_iteration),
                    "val_mlogloss": [float(v) for v in model.evals_result()["validation_0"]["mlogloss"]]}
    else:
        model = build(spec, k)
        model.fit(xs, ys)
        fit_info = {}
    fit_s = time.perf_counter() - t0
    log(f"  fit {fit_s:.0f}s")
    rec = {"spec": spec, "n_features": len(feats), "n_classes": k, "n_train": int(len(xs)), "n_val": int(len(xv)),
           "prior": prior.tolist(), "fit_seconds": fit_s, "fit": fit_info, "val": {}, "val_threshold": {}, "tests": {},
           "shap": {}}
    val_logits = rule_logits(proba(model, xv, k), prior, tau)
    for r in RULES:
        m = evaluate.from_predictions(yv, val_logits[r].argmax(1), k)
        rec["val"][r] = {"macro_f1": m["macro_f1"], "balanced_acc": m["balanced_acc"]}
        rec["val_threshold"][r] = (evaluate.val_threshold(yv, evaluate.softmax(val_logits[r])[:, 1]) if k == 2 else None)
    for ds, part in tests.items():
        xt = pre.transform(part.x)
        p = proba(model, xt, k)
        lg = rule_logits(p, prior, tau)
        rec["tests"][ds] = {"in_domain": ds == spec["source"],
                            **{r: evaluate.score(part.y, lg[r], k, rec["val_threshold"][r]) for r in RULES}}
        np.savez_compressed(rdir / f"pred_{ds}.npz", proba=p.astype(np.float16), y=part.y.astype(np.int8))
        rows = attribution_rows(part.y, spec["task"], ds, cfg["trees"]["shap"]["rows"])
        if spec["model"] == "rf":
            rows = rows[: cfg["trees"]["shap"]["rf_rows"]]
        t1 = time.perf_counter()
        att = tree_shap(spec, model, xt[rows], part.y[rows], cfg)
        imp = np.abs(att).mean(0)
        rec["shap"][ds] = {"n_rows": int(len(rows)), "rows_sha256": hashlib.sha256(np.sort(rows).tobytes()).hexdigest(),
                           "importance": (imp / imp.sum()).tolist() if imp.sum() > 0 else imp.tolist(),
                           "mean_signed": att.mean(0).tolist(), "seconds": time.perf_counter() - t1}
        log(f"  {ds}: macro-F1 argmax {rec['tests'][ds]['argmax']['argmax']['macro_f1']:.4f} / "
            f"LA {rec['tests'][ds]['la']['argmax']['macro_f1']:.4f}; SHAP {len(rows)} rows "
            f"{rec['shap'][ds]['seconds']:.0f}s")
    rec["features"] = feats
    if spec["efficiency"]:
        rec["efficiency"] = efficiency(spec, model, pre.transform(tests[spec["source"]].x), k)
    if spec["model"] == "xgb":
        model.save_model(rdir / "model.ubj")
    np.savez(rdir / "preprocessor.npz", mean=pre.mean, std=pre.std, features=np.array(feats))
    rec["wall_seconds"] = time.perf_counter() - t_all
    tmp = rdir / "result.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    tmp.replace(rdir / "result.json")
    log(f"  done {spec['id']}: val macro-F1 argmax {rec['val']['argmax']['macro_f1']:.4f} / "
        f"LA {rec['val']['la']['macro_f1']:.4f}, {rec['wall_seconds']:.0f}s")


# --------------------------------------------------------------------------------------------- orchestration


def run_shard(out: Path, shard: int, n_shards: int):
    cfg = load_cfg()
    out.mkdir(parents=True, exist_ok=True)
    budget = cfg["trees"]["session_budget_hours"] * 3600
    specs = shard_specs(all_specs(cfg), shard, n_shards)
    ids = {s["id"] for s in specs}
    n_imp = 0
    for res in INPUT.rglob("runs/*/result.json"):
        if res.parent.name in ids and not (out / "runs" / res.parent.name / "result.json").exists():
            shutil.copytree(res.parent, out / "runs" / res.parent.name, dirs_exist_ok=True)
            n_imp += 1
    todo = [s for s in specs if not (out / "runs" / s["id"] / "result.json").exists()]
    log(f"trees shard {shard}/{n_shards}: {len(specs)} runs, {len(specs) - len(todo)} already complete "
        f"({n_imp} resumed); est {sum(est_seconds(s) for s in todo) / 3600:.1f} h; budget {budget / 3600:.1f} h")
    left = []
    for spec in todo:
        if time.time() - T0 + est_seconds(spec) > budget:
            left.append(spec["id"])
            continue
        sp = out / "specs" / f"{spec['id']}.json"
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(spec))
        (out / "runs" / spec["id"]).mkdir(parents=True, exist_ok=True)
        with open(out / "runs" / spec["id"] / "log.txt", "w") as logf:
            code = subprocess.call([sys.executable, "-m", "nidsx.trees", "run", "--spec", str(sp), "--out", str(out)],
                                   stdout=logf, stderr=subprocess.STDOUT)
        lines = (out / "runs" / spec["id"] / "log.txt").read_text().splitlines()
        if code != 0 or not (out / "runs" / spec["id"] / "result.json").exists():
            left.append(spec["id"])
            log(f"FAILED {spec['id']} (exit {code}):\n" + "\n".join(lines[-25:]))
        else:
            log(lines[-1].split("] ", 1)[-1].strip() if lines else spec["id"])
        gc.collect()
    runs = [json.loads(p.read_text()) for p in sorted((out / "runs").glob("*/result.json"))]
    summary = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "shard": f"{shard}/{n_shards}",
               "session_seconds": time.time() - T0, "expected_ids": sorted(ids), "left": left, "runs": runs}
    (out / "trees_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    write_report(cfg, runs, out / "trees_report.txt", f"Tree baselines, shard {shard}/{n_shards}", left)


def _ms(v) -> str:
    v = np.asarray([x for x in v if x is not None], dtype=np.float64)
    if not len(v):
        return "-"
    return f"{v.mean():.4f}±{v.std(ddof=1):.4f}" if len(v) > 1 else f"{v.mean():.4f}"


def loss_rule(runs: list[dict], cfg: dict) -> dict:
    n_exp = len(cfg["grid"]["configs"]) * len(cfg["grid"]["seeds"])
    out = {}
    for model in ("rf", "xgb"):
        rs = [r for r in runs if r["spec"]["model"] == model]
        if len(rs) != n_exp:
            out[model] = {"complete": False, "n_runs": len(rs), "expected": n_exp}
            continue
        m = {r: float(np.mean([x["val"][r]["macro_f1"] for x in rs])) for r in RULES}
        out[model] = {"complete": True, "mean_val_macro_f1": m, "n_runs": len(rs),
                      "reported_rule": "argmax" if m["argmax"] >= m["la"] else "la"}
    return out


def write_report(cfg: dict, runs: list[dict], path: Path, title: str, left: list[str], rule: dict | None = None):
    L = ["=" * 120, title, f"generated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} | runs {len(runs)} | "
         f"not done: {len(left)}", "=" * 120]
    if left:
        L.append("not done: " + ", ".join(left))
    if rule:
        L.append("\nLOSS RULE (pre-registered: rule with the higher mean source-val macro-F1 over 7 configs x 5 seeds)")
        for m, r in rule.items():
            L.append(f"    {m:<4} " + (f"argmax {r['mean_val_macro_f1']['argmax']:.4f}, LA {r['mean_val_macro_f1']['la']:.4f}"
                                     f" -> reported {r['reported_rule']}" if r["complete"] else f"incomplete ({r['n_runs']}/{r['expected']})"))
    groups: dict = {}
    for r in runs:
        groups.setdefault((r["spec"]["block"], r["spec"]["model"], ckey(r["spec"])), []).append(r)
    L.append("\nSOURCE VAL (mean±std over seeds) and fit time")
    for (b, m, key), rs in sorted(groups.items()):
        L.append(f"    {b} {m:<4} {key:<24} seeds {len(rs)}  argmax {_ms([r['val']['argmax']['macro_f1'] for r in rs])}"
                 f"  LA {_ms([r['val']['la']['macro_f1'] for r in rs])}  fit {np.mean([r['fit_seconds'] for r in rs]) / 60:.1f} min"
                 + (f"  best iter {np.mean([r['fit']['best_iteration'] for r in rs]):.0f}" if m == "xgb" else ""))
    L.append("\nTEST (macro-F1 / balanced accuracy / accuracy; binary + PR-AUC [prevalence]; family [chance]); ID = in-domain")
    for (b, m, key), rs in sorted(groups.items()):
        for rule_name in RULES:
            parts = []
            for ds, t0 in rs[0]["tests"].items():
                ref = reference_levels(t0[rule_name])
                g = lambda f: _ms([f(r["tests"][ds][rule_name]) for r in rs])  # noqa: E731
                s = (f"{ds}{' (ID)' if t0['in_domain'] else ''}: {g(lambda t: t['argmax']['macro_f1'])} / "
                     f"{g(lambda t: t['argmax']['balanced_acc'])} / {g(lambda t: t['argmax']['accuracy'])}")
                s += (f", PR-AUC {g(lambda t: t['pr_auc'])} [prev {ref['prevalence']:.4f}]" if "pr_auc" in t0[rule_name]
                      else f" [chance {ref['chance_macro_f1']:.4f}]")
                parts.append(s)
            L.append(f"    {b} {m:<4} {rule_name:<6} {key:<24} " + " | ".join(parts))
    eff = [r for r in runs if "efficiency" in r]
    if eff:
        L.append("\nEFFICIENCY (seed 0, first config per input shape; latency = ms per 1,000 flows)")
        for r in eff:
            e = r["efficiency"]
            L.append(f"    {r['spec']['model']:<4} {r['n_features']}/{r['n_classes']}  nodes {e['nodes']:,}  leaves {e['leaves']:,}  "
                     f"comparisons/flow {e['comparisons_per_flow']:.1f}  size {e['size_bytes'] / 2**20:.1f} MiB  "
                     f"CPU1 batch {e['cpu1_batch_ms_per_1k']:.1f}  CPU all batch {e['cpu_all_batch_ms_per_1k']:.1f}  "
                     f"CPU1 single {e['cpu1_single_ms_per_1k']:.1f}  fit {r['fit_seconds'] / 60:.1f} min")
    sh = [(r["spec"]["model"], d["seconds"]) for r in runs for d in r["shap"].values()]
    if sh:
        L.append("\nTreeSHAP time per test set: " + ", ".join(
            f"{m} mean {np.mean([s for mm, s in sh if mm == m]):.0f}s" for m in sorted({m for m, _ in sh})))
    path.write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def merge(summaries: list[Path], out: Path):
    cfg = load_cfg()
    runs, left = {}, []
    for p in summaries:
        s = json.loads(p.read_text())
        left += s["left"]
        for r in s["runs"]:
            runs[r["spec"]["id"]] = r
    runs = [runs[k] for k in sorted(runs)]
    rule = loss_rule(runs, cfg)
    out.mkdir(parents=True, exist_ok=True)
    (out / "trees_loss_rule.json").write_text(json.dumps(rule, indent=1))
    write_report(cfg, runs, out / "trees_report.txt", "Tree baselines B3 (RF) / B4 (XGBoost), all shards", left, rule)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["all", "run", "report"])
    ap.add_argument("--spec")
    ap.add_argument("--shard", default="1/1")
    ap.add_argument("--summaries", nargs="*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "run":
        run_one(json.loads(Path(a.spec).read_text()), Path(a.out))
    elif a.cmd == "report":
        merge([Path(p) for p in a.summaries], Path(a.out))
    else:
        i, n = map(int, a.shard.split("/"))
        run_shard(Path(a.out), i, n)


if __name__ == "__main__":
    main()
