"""grid_report.txt / grid_summary.json for the week-1 and week-2 grids."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def _load(out: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((out / "runs").glob("*/result.json"))]


def _ms(v: list[float]) -> str:
    v = [x for x in v if x == x]
    if not v:
        return "-"
    return f"{np.mean(v):.4f}±{np.std(v, ddof=1):.4f}" if len(v) > 1 else f"{v[0]:.4f}"


def reference_levels(test: dict) -> dict:
    """Score of an uninformed predictor on this test set, from its class counts (docs/SPLIT_PLAN.md section 4).

    prevalence: share of the attack class = PR-AUC of a random classifier (binary tasks).
    chance_macro_f1: stratified random predictor drawing labels from this test set's class distribution; with
    expected counts F1_j = p_j, so macro-F1 = 1/K over the K classes present.
    """
    support = np.asarray(test["argmax"]["per_class"]["support"], dtype=np.float64)
    out = {"chance_macro_f1": 1.0 / int((support > 0).sum())}
    if len(support) == 2:
        out["prevalence"] = float(support[1] / support.sum())
    return out


def _key(spec: dict) -> str:
    """Config key of a run: source__task, plus __to_<target> for DA runs and __lam<lambda> for E2 runs."""
    return (f"{spec['source']}__{spec['task']}" + (f"__to_{spec['target']}" if spec.get("target") else "")
            + (f"__lam{spec['lambda']:g}" if spec.get("lambda") is not None else ""))


def write_report(cfg: dict, out: Path, status: dict, runtime: float, runs: list[dict] | None = None,
                 dest: Path | None = None, title: str = "Week-1 grid report (H1, H2, T1, T2, B1, B2)",
                 loss_rule: dict | None = None):
    """Writes grid_summary.json and grid_report.txt to `dest` (default `out`). `runs` defaults to out/runs/*;
    passing them (e.g. from a downloaded grid_summary.json) re-renders a report without the run folders."""
    runs = _load(out) if runs is None else runs
    dest = out if dest is None else dest
    sel = json.loads((out / "selection.json").read_text()) if (out / "selection.json").exists() else {}
    eff = json.loads((out / "efficiency.json").read_text()) if (out / "efficiency.json").exists() else []
    gpu_s = sum(r["wall_seconds"] for r in runs)
    summary = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "session_seconds": runtime,
               "status": status, "selection": sel, "loss_rule": loss_rule, "efficiency": eff, "gpu_run_seconds": gpu_s,
               "runs": [{k: v for k, v in r.items() if k != "fit"} | {"fit": {k: v for k, v in r["fit"].items()}}
                        for r in runs]}
    (dest / "grid_summary.json").write_text(json.dumps(summary, indent=1, default=float))

    L = ["=" * 120, title,
         f"generated {summary['generated_utc']} | session {runtime / 3600:.2f} h | sum of run wall time {gpu_s / 3600:.2f} GPU-h",
         f"status: tuning {status['tuning']}, final {status['final']}, efficiency {status['efficiency']}; "
         f"runs not done in this session: {len(status['left'])}", "=" * 120]
    add = L.append
    if status["left"]:
        add("not done: " + ", ".join(status["left"][:20]) + (" ..." if len(status["left"]) > 20 else ""))

    tune = [r for r in runs if r["spec"]["phase"] == "tune"]
    for block in (cfg["grid"]["tuning"] if tune else []):
        add(f"\n{'1' if block == 'H1' else '2'}. {block} TUNING (source val only; * = selected)")
        add(f"    {'config':<24}{'setting':<26}{'params':>9}{'FLOPs/flow':>13}{'val macro-F1':>13}{'val bal-acc':>12}"
            f"{'best ep':>8}{'epochs':>7}{'s/epoch':>8}")
        for c in cfg["grid"]["configs"]:
            key = f"{c['source']}__{c['task']}"
            rows = sorted((r for r in tune if r["spec"]["block"] == block and f"{r['spec']['source']}__{r['spec']['task']}" == key),
                          key=lambda r: (r["flops"], r["spec"]["lr"]))
            chosen = sel.get(block, {}).get(key, {}).get("setting")
            for r in rows:
                f, h = r["fit"], r["fit"]["history"]
                spe = float(np.median([e["train_s"] for e in h])) if h else float("nan")
                mark = " *" if r["spec"]["setting"] == chosen else ""
                add(f"    {key:<24}{r['spec']['setting']:<26}{r['params']:>9,}{r['flops']:>13,}{f['best_val']:>13.4f}"
                    f"{f.get('best_val_balanced_acc', float('nan')):>12.4f}{f['best_epoch']:>8}{f['epochs_run']:>7}{spe:>8.1f}{mark}")
            if chosen:
                s = sel[block][key]
                add(f"    {'':<24}-> {chosen} (val {s['val']:.4f}; best setting {s['best_val']:.4f}; FLOPs {s['flops']:,})")

    for block, ss in sel.get("size_selection", {}).items():
        add(f"\n   {block} SIZE SELECTION ({ss['rule']}, tolerance {ss['tolerance']:.3f}; mean over all DG configs of the "
            f"per-config best val macro-F1 over learning rates; * = selected, + = within tolerance)")
        add(f"    {'size':<46}{'FLOPs/flow (mean)':>18}{'params (mean)':>15}{'mean val':>10}")
        for s in ss["sizes"]:
            mark = " *" if s["selected"] else (" +" if s["within_tolerance"] else "")
            add(f"    {s['size']:<46}{s['flops_mean']:>18,.0f}{s['params_mean']:>15,.0f}{s['mean_val']:>10.4f}{mark}")
        add(f"    -> {ss['selected']} (best mean {ss['best_mean_val']:.4f})")

    final = [r for r in runs if r["spec"]["phase"] == "final"]
    add("\n3. FINAL RUNS (mean±std over seeds; selection/early stopping on source val; test sets never used for choices;")
    add("   DA runs: config = source__task__to_target, alignment on the unlabeled target pool; mem = peak GPU memory in training)")
    add(f"    {'block':<6}{'model':<12}{'config':<38}{'seeds':>6}{'val macro-F1':>18}{'val bal-acc':>18}{'epochs':>7}"
        f"{'min/run':>8}{'mem MB':>8}")
    groups = {}
    for r in final:
        groups.setdefault((r["spec"]["block"], r["spec"]["model"], _key(r["spec"])), []).append(r)
    for (b, m, key), rs in sorted(groups.items()):
        add(f"    {b:<6}{m:<12}{key:<38}{len(rs):>6}{_ms([r['fit']['best_val'] for r in rs]):>18}"
            f"{_ms([r['fit'].get('best_val_balanced_acc', float('nan')) for r in rs]):>18}"
            f"{np.mean([r['fit']['epochs_run'] for r in rs]):>7.1f}{np.mean([r['wall_seconds'] for r in rs]) / 60:>8.1f}"
            f"{np.mean([r['fit'].get('peak_train_mem_mb', float('nan')) for r in rs]):>8.0f}")
    if loss_rule:
        add("\n   LOSS RULE (pre-registered: per model, the loss with the higher mean source-val macro-F1 over all DG")
        add("   configs x seeds is reported in the main tables; both are reported in the appendix)")
        for model, lr in loss_rule.items():
            if not lr["complete"]:
                add(f"    {model:<12} incomplete: runs {lr['n_runs']} (expected {lr['expected']} each)")
                continue
            vals = ", ".join(f"{b} {v:.4f}" for b, v in lr["mean_val_macro_f1"].items())
            add(f"    {model:<12} {vals} -> reported loss {lr['reported_loss'].upper()} ({lr['reported_block']})")
    add("\n4. TEST RESULTS (macro-F1 / balanced accuracy, mean±std over seeds; ID = in-domain test, others cross-domain;")
    add("   binary: PR-AUC [attack prevalence = random-classifier PR-AUC]; family tasks: [chance = macro-F1 of a stratified")
    add("   random predictor using the test set's class distribution = 1/K])")
    for (b, m, key), rs in sorted(groups.items()):
        tests = rs[0].get("tests", {})
        parts = []
        for ds in tests:
            mf = _ms([r["tests"][ds]["argmax"]["macro_f1"] for r in rs if ds in r.get("tests", {})])
            ba = _ms([r["tests"][ds]["argmax"]["balanced_acc"] for r in rs if ds in r.get("tests", {})])
            ref = reference_levels(tests[ds])
            extra = ""
            if "pr_auc" in tests[ds]:
                extra = f", PR-AUC {_ms([r['tests'][ds]['pr_auc'] for r in rs])} [prev {ref['prevalence']:.4f}]"
            elif cfg["targets"][key.split("__")[1]]["column"] == "family":
                extra = f" [chance {ref['chance_macro_f1']:.4f}]"
            parts.append(f"{ds}{' (ID)' if tests[ds]['in_domain'] else ''}: {mf} / {ba}{extra}")
        add(f"    {b:<3} {m:<11} {key:<38} " + " | ".join(parts))

    if eff:
        add("\n5. EFFICIENCY (every size tried; latency = ms per 1,000 flows, median)")
        add(f"    {'model':<12}{'size':<26}{'F/C':>6}{'params':>9}{'FLOPs/flow':>13}{'KiB':>6}{'GPU b32':>8}{'GPU bAMP':>9}"
            f"{'GPU s32':>8}{'CPU1 b':>8}{'CPU1 s':>8}{'mem b16k':>9}")
        for e in eff:
            size = ",".join(f"{k}={v}" for k, v in e["overrides"].items() if k != "d_ff") or "default"
            g = lambda k: f"{e[k]:>8.1f}" if k in e else f"{'-':>8}"  # noqa: E731
            add(f"    {e['model']:<12}{size[:25]:<26}{str(e['n_features']) + '/' + str(e['n_classes']):>6}{e['params']:>9,}"
                f"{e['flops']:>13,}{e['size_bytes'] / 1024:>6.0f}" + g("gpu_fp32_batch_ms") + g("gpu_amp_batch_ms").rjust(9)
                + g("gpu_fp32_single_ms") + g("cpu1_batch_ms") + g("cpu1_single_ms")
                + (f"{e['gpu_infer_mem_mb_b16384']:>9.0f}" if "gpu_infer_mem_mb_b16384" in e else f"{'-':>9}"))
    (dest / "grid_report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def main():
    """Re-render a report from a downloaded grid_summary.json (no run folders needed)."""
    import argparse

    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    summ = json.loads(Path(a.summary).read_text())
    src, dest = Path(a.summary).parent, Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    write_report(yaml.safe_load(Path(a.config).read_text()), src, summ["status"], summ["session_seconds"],
                 runs=summ["runs"], dest=dest)


if __name__ == "__main__":
    main()
