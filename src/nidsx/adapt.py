"""Target-statistics standardization (docs/SPLIT_PLAN.md section 10.5), training-free.

For every saved DG model of the configured blocks (T1, B1c, B2c), each cross-domain test set is scored twice:
with the source standardization the model was trained with (reproduces the saved results) and with the mean/std
of the signed-log1p features computed on the unlabeled target DA pool. No retraining, no target labels; the
binary threshold is the source-val one stored with the run.

    python -m nidsx.adapt --out DIR

Inputs under /kaggle/input: clean + splits (SHA-256 checked) and the week-1/week-2 grid outputs (runs/<id>/).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import data, evaluate, models, train
from .grid import INPUT, load_cfg, log
from .grid_report import reference_levels

MODES = ("source_std", "target_std")


def find_runs(cfg: dict) -> dict[str, Path]:
    """Final DG runs of the configured blocks, by run id; each must have model.pt and preprocessor.npz."""
    blocks = set(cfg["adapt"]["blocks"])
    runs = {}
    for res in sorted(INPUT.rglob("runs/*/result.json")):
        rid = res.parent.name
        if rid.split("__")[0] in blocks and "__to_" not in rid and rid not in runs:
            runs[rid] = res.parent
    g = cfg["grid"]
    expected = len(blocks) * len(g["configs"]) * len(g["seeds"])
    if len(runs) != expected:
        raise ValueError(f"found {len(runs)} runs of {sorted(blocks)}, expected {expected}")
    missing = [r for r, d in runs.items() if not ((d / "model.pt").exists() and (d / "preprocessor.npz").exists())]
    if missing:
        raise FileNotFoundError(f"runs without model.pt / preprocessor.npz: {missing[:5]}")
    return runs


def prep(cfg: dict, mean: np.ndarray, std: np.ndarray) -> data.Preprocessor:
    p = data.Preprocessor(cfg)
    p.mean, p.std = mean, std
    return p


def run(out: Path):
    cfg = load_cfg()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    amp, eb = cfg["training"]["amp"], cfg["training"]["eval_batch_size"]
    runs = find_runs(cfg)
    log(f"adapt: {len(runs)} runs on {dev}")

    tests: dict[tuple[str, str], data.Part] = {}       # (task, dataset) -> target test
    target_pre: dict[str, data.Preprocessor] = {}      # dataset -> preprocessor fitted on its DA pool
    feats_of: dict[str, list[str]] = {}
    records, flagged = [], []
    for rid, rdir in runs.items():
        res = json.loads((rdir / "result.json").read_text())
        spec = res["spec"]
        k = res["n_classes"]
        pz = np.load(rdir / "preprocessor.npz")
        src_pre = prep(cfg, pz["mean"], pz["std"])
        model = models.build(spec["model"], res["n_features"], k, cfg, spec["overrides"]).to(dev)
        model.load_state_dict(torch.load(rdir / "model.pt", map_location=dev))
        model.eval()
        for ds in spec["tests"]:
            if ds == spec["source"]:
                continue
            key = (spec["task"], ds)
            if key not in tests:
                parts, feats = data.load_parts(cfg, ds, spec["task"], ("test",))
                tests[key], feats_of[ds] = parts["test"], feats
                log(f"  loaded {ds}/{spec['task']} test: {parts['test'].n:,} rows")
            if ds not in target_pre:
                pool, feats = data.load_parts(cfg, ds, spec["task"], ("da_pool",))
                target_pre[ds] = data.Preprocessor(cfg).fit(pool["da_pool"].x)
                log(f"  {ds} DA pool: {pool['da_pool'].n:,} rows -> target statistics")
            if list(pz["features"]) != feats_of[ds]:
                raise ValueError(f"{rid}: feature order of {ds} differs from the source preprocessor")
            part = tests[key]
            rec = {"id": rid, "block": spec["block"], "model": spec["model"], "source": spec["source"],
                   "task": spec["task"], "target": ds, "seed": spec["seed"], "n": part.n,
                   "reference": reference_levels({"argmax": evaluate.from_predictions(part.y, part.y, k)})}
            for mode, pre in (("source_std", src_pre), ("target_std", target_pre[ds])):
                x = torch.as_tensor(pre.transform(part.x), device=dev)
                logits = train.predict_logits(model, x, eb, amp).cpu().numpy()
                rec[mode] = evaluate.score(part.y, logits, k, res.get("val_threshold"))
                if mode == "source_std":
                    saved = np.load(rdir / f"pred_{ds}.npz")
                    agree = float((saved["logits"].astype(np.float32).argmax(1) == logits.argmax(1)).mean())
                    old = res["tests"][ds]
                    d_f1 = abs(rec[mode]["argmax"]["macro_f1"] - old["argmax"]["macro_f1"])
                    d_pr = abs(rec[mode].get("pr_auc", 0.0) - old.get("pr_auc", 0.0))
                    rec["reproduction"] = {"argmax_agreement": agree, "abs_diff_macro_f1": d_f1, "abs_diff_pr_auc": d_pr}
                    if d_f1 > 1e-3 or d_pr > 1e-3:
                        flagged.append(rid + " -> " + ds)
                del x
            records.append(rec)
            log(f"  {rid} -> {ds}: macro-F1 {rec['source_std']['argmax']['macro_f1']:.4f} (source std) / "
                f"{rec['target_std']['argmax']['macro_f1']:.4f} (target std)")
    summary = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runtime_s": time.time() - t0,
               "device": str(dev), "n_models": len(runs), "n_evaluations": len(records), "flagged": flagged,
               "target_stats": {ds: {"mean": p.mean.tolist(), "std": p.std.tolist()} for ds, p in target_pre.items()},
               "records": records}
    (out / "adapt_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    write_report(summary, out)


def _ms(v) -> str:
    v = np.asarray(v, dtype=np.float64)
    return f"{v.mean():.4f}±{v.std(ddof=1):.4f}" if len(v) > 1 else f"{v.mean():.4f}"


def write_report(summary: dict, out: Path):
    recs = summary["records"]
    L = ["=" * 120, "Target-statistics standardization (training-free; docs/SPLIT_PLAN.md section 10.5)",
         f"generated {summary['generated_utc']} | {summary['runtime_s'] / 60:.1f} min on {summary['device']} | "
         f"{summary['n_models']} models, {summary['n_evaluations']} cross-domain evaluations", "=" * 120]
    rep = [r["reproduction"] for r in recs]
    L.append(f"reproduction of the saved source-std results: min argmax agreement {min(r['argmax_agreement'] for r in rep):.6f}, "
             f"max |d macro-F1| {max(r['abs_diff_macro_f1'] for r in rep):.2e}, max |d PR-AUC| {max(r['abs_diff_pr_auc'] for r in rep):.2e}; "
             f"flagged (> 1e-3): {len(summary['flagged'])}" + (f" {summary['flagged'][:10]}" if summary["flagged"] else ""))
    L.append("\nmean±std over seeds; S = source standardization (as trained), T = target-pool standardization; "
             "binary: PR-AUC [attack prevalence]; family: [chance macro-F1]")
    L.append(f"    {'block':<5}{'direction':<34}{'macro-F1 S':>16}{'macro-F1 T':>16}{'bal-acc S':>16}{'bal-acc T':>16}"
             f"{'PR-AUC S':>16}{'PR-AUC T':>16}  ref")
    groups: dict = {}
    for r in recs:
        groups.setdefault((r["block"], r["source"], r["task"], r["target"]), []).append(r)
    for (b, s, task, t), rs in sorted(groups.items()):
        g = lambda m, f: [f(r[m]) for r in rs]  # noqa: E731
        ref = rs[0]["reference"]
        pr = "pr_auc" in rs[0]["source_std"]
        L.append(f"    {b:<5}{s + '__' + task + ' -> ' + t:<34}"
                 f"{_ms(g('source_std', lambda x: x['argmax']['macro_f1'])):>16}{_ms(g('target_std', lambda x: x['argmax']['macro_f1'])):>16}"
                 f"{_ms(g('source_std', lambda x: x['argmax']['balanced_acc'])):>16}{_ms(g('target_std', lambda x: x['argmax']['balanced_acc'])):>16}"
                 + (f"{_ms(g('source_std', lambda x: x['pr_auc'])):>16}{_ms(g('target_std', lambda x: x['pr_auc'])):>16}" if pr else f"{'-':>16}{'-':>16}")
                 + (f"  prev {ref['prevalence']:.4f}" if pr else f"  chance {ref['chance_macro_f1']:.4f}"))
    (out / "adapt_report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    run(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
