"""Pilot: measure training/inference speed, convergence and efficiency before the grid (SPLIT_PLAN section 7/9).

    python -m nidsx.pilot all --out DIR          # everything (spawns the steps below as subprocesses)
    python -m nidsx.pilot task NAME --out DIR    # one task from configs/train.yaml `pilot.tasks` (or parallel_check)
    python -m nidsx.pilot efficiency --out DIR   # efficiency measurements for every model and input shape

Only source-val metrics are computed. Target and test sets are passed through the model for timing only and
are never scored, so the pilot cannot influence any later choice through test results.
Environment: NIDSX_CONFIG (train.yaml), NIDSX_INPUT, NIDSX_SMOKE=1 (tiny epochs/repeats for local tests).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from . import data, efficiency, models, train

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


def load_cfg() -> dict:
    cfg = yaml.safe_load(Path(os.environ["NIDSX_CONFIG"]).read_text())
    if os.environ.get("NIDSX_SMOKE") == "1":
        cfg["training"]["max_epochs"] = 2
        cfg["training"]["patience"] = 1
        cfg["efficiency"].update(repeats=2, single_repeats=1, warmup=1, latency_flows=50)
    return cfg


def device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def all_tasks(cfg: dict) -> dict:
    tasks = {t["name"]: t for t in cfg["pilot"]["tasks"]}
    tasks[cfg["pilot"]["parallel_check"]["name"]] = cfg["pilot"]["parallel_check"]
    return tasks


def run_task(name: str, out: Path):
    cfg, dev = load_cfg(), device()
    t = all_tasks(cfg)[name]
    log(f"task {name} on {dev}" + (f" ({torch.cuda.get_device_name(dev)})" if dev.type == "cuda" else ""))
    torch.manual_seed(0)
    np.random.seed(0)
    t_load = time.perf_counter()
    src, feats = data.load_parts(cfg, t["source"], t["task"], ("train", "val"))
    pool = data.load_parts(cfg, t["target"], t["task"], ("da_pool",))[0]["da_pool"] if t.get("align") else None
    timing_sets = {ds: data.load_parts(cfg, ds, t["task"], ("test",))[0]["test"] for ds in t.get("time_inference_on", [])}
    t_load = time.perf_counter() - t_load
    t_pre = time.perf_counter()
    pre = data.Preprocessor(cfg).fit(src["train"].x)
    to = lambda a: torch.as_tensor(pre.transform(a), device=dev)  # noqa: E731
    xs, xv = to(src["train"].x), to(src["val"].x)
    ys, yv = (torch.as_tensor(p.y, device=dev) for p in (src["train"], src["val"]))
    xt = to(pool.x) if pool is not None else None
    t_pre = time.perf_counter() - t_pre
    n_classes = len(cfg["targets"][t["task"]]["classes"])
    prior = data.class_prior(src["train"].y, n_classes)
    model = models.build(t["model"], len(feats), n_classes, cfg).to(dev)
    log(f"  {t['model']}: {efficiency.n_params(model):,} params; train {xs.shape[0]:,} x {len(feats)}, val {xv.shape[0]:,}"
        + (f", DA pool {xt.shape[0]:,}" if xt is not None else "") + f"; load {t_load:.1f}s, preprocess {t_pre:.1f}s")
    max_epochs = None if t["epochs"] == "full" else int(t["epochs"])
    if os.environ.get("NIDSX_SMOKE") == "1":
        max_epochs = min(max_epochs or 2, 2)
    res = train.fit(model, xs, ys, xv, yv, n_classes, prior, cfg, loss=t["loss"], align=t.get("align"),
                    xt_pool=xt, max_epochs=max_epochs, seed=0, log=log)
    log(f"  done: {res.epochs_run} epochs ({res.stopped}), best val macro-F1 {res.best_val:.4f} at epoch {res.best_epoch}, "
        f"peak train memory {res.peak_train_mem_mb:.0f} MiB")
    infer = {}
    for ds, part in timing_sets.items():
        x = to(part.x)
        train.sync(dev)
        t1 = time.perf_counter()
        train.predict_logits(model, x, cfg["training"]["eval_batch_size"], cfg["training"]["amp"])
        train.sync(dev)
        infer[ds] = {"rows": part.n, "seconds": time.perf_counter() - t1}
        log(f"  inference timing on {ds} test ({part.n:,} rows): {infer[ds]['seconds']:.2f}s (not scored)")
    rec = {"task": t, "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
           "n_features": len(feats), "n_classes": n_classes, "n_train": int(xs.shape[0]), "n_val": int(xv.shape[0]),
           "n_pool": int(xt.shape[0]) if xt is not None else 0, "params": efficiency.n_params(model),
           "load_s": t_load, "preprocess_s": t_pre, "fit": res.__dict__, "inference_timing": infer,
           "model_size_bytes": efficiency.model_size_bytes(model)}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"task_{name}.json").write_text(json.dumps(rec, indent=1, default=float))


def run_efficiency(out: Path):
    cfg, dev = load_cfg(), device()
    gpu = dev if dev.type == "cuda" else None
    res = []
    for name in ("transformer", "mlp", "cnn_lstm"):
        for n_features, n_classes in cfg["efficiency"]["shapes"]:
            log(f"efficiency: {name} ({n_features} features, {n_classes} classes)")
            torch.manual_seed(0)
            m = models.build(name, n_features, n_classes, cfg)
            res.append({"model": name, "n_features": n_features, "n_classes": n_classes,
                        **efficiency.measure(m, n_features, cfg, gpu, log=log)})
    out.mkdir(parents=True, exist_ok=True)
    (out / "efficiency.json").write_text(json.dumps(res, indent=1))


def spawn(args: list[str], gpu: int | None, out: Path, tag: str) -> subprocess.Popen:
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    logf = open(out / f"log_{tag}.txt", "w")
    return subprocess.Popen([sys.executable, "-m", "nidsx.pilot", *args, "--out", str(out)], env=env,
                            stdout=logf, stderr=subprocess.STDOUT)


def wait(procs: list[tuple[subprocess.Popen, str]], out: Path) -> list[str]:
    failed = []
    for p, tag in procs:
        code = p.wait()
        text = (out / f"log_{tag}.txt").read_text()
        print(text, end="", flush=True)
        if code != 0:
            failed.append(f"{tag} (exit {code})")
    return failed


def run_all(out: Path):
    cfg = load_cfg()
    out.mkdir(parents=True, exist_ok=True)
    n_gpu = torch.cuda.device_count()
    log(f"pilot: {n_gpu} GPU(s): {[torch.cuda.get_device_name(i) for i in range(n_gpu)]}")
    failed = []
    # Phase 1: every task alone on GPU 0 (isolated timings).
    for t in cfg["pilot"]["tasks"]:
        failed += wait([(spawn(["task", t["name"]], 0 if n_gpu else None, out, t["name"]), t["name"])], out)
    # Phase 2: the same task on both GPUs at once (does running two jobs per T4 x2 session slow each one down?).
    pc = cfg["pilot"]["parallel_check"]["name"]
    if n_gpu >= 2:
        procs = []
        for g in (0, 1):
            sub = out / f"parallel_gpu{g}"
            sub.mkdir(exist_ok=True)
            procs.append((spawn(["task", pc], g, sub, pc), f"{pc}"))
        for (p, tag), g in zip(procs, (0, 1)):
            code = p.wait()
            print((out / f"parallel_gpu{g}" / f"log_{tag}.txt").read_text(), end="", flush=True)
            if code:
                failed.append(f"parallel gpu{g} (exit {code})")
    else:
        log("phase 2 skipped: fewer than 2 GPUs")
    # Phase 3: efficiency.
    failed += wait([(spawn(["efficiency"], 0 if n_gpu else None, out, "efficiency"), "efficiency")], out)
    write_report(out, cfg, failed)
    if failed:
        raise SystemExit(f"pilot steps failed: {failed}")


def write_report(out: Path, cfg: dict, failed: list[str]):
    tasks = {}
    for t in cfg["pilot"]["tasks"]:
        f = out / f"task_{t['name']}.json"
        if f.exists():
            tasks[t["name"]] = json.loads(f.read_text())
    par = {g: json.loads((out / f"parallel_gpu{g}" / f"task_{cfg['pilot']['parallel_check']['name']}.json").read_text())
           for g in (0, 1) if (out / f"parallel_gpu{g}" / f"task_{cfg['pilot']['parallel_check']['name']}.json").exists()}
    eff = json.loads((out / "efficiency.json").read_text()) if (out / "efficiency.json").exists() else []
    summary = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runtime_seconds": time.time() - T0,
               "torch": torch.__version__, "failed": failed, "tasks": tasks, "parallel": par, "efficiency": eff}
    (out / "pilot_summary.json").write_text(json.dumps(summary, indent=1, default=float))

    L = ["=" * 110, "Pilot report (source-val metrics only; target/test sets timed, never scored)",
         f"generated {summary['generated_utc']} | torch {torch.__version__} | runtime {summary['runtime_seconds']:.0f} s",
         "=" * 110]
    add = L.append
    if failed:
        add(f"FAILED STEPS: {failed}")
    add("\n1. TRAINING SPEED AND CONVERGENCE (one task at a time on GPU 0)")
    add(f"{'task':<30}{'model':<12}{'mode':<11}{'train rows':>11}{'epochs':>7}{'best ep':>8}{'best val F1':>12}"
        f"{'s/epoch':>9}{'rows/s':>10}{'val s/ep':>9}{'peak MiB':>9}{'load s':>8}")
    for name, r in tasks.items():
        h, fit = r["fit"]["history"], r["fit"]
        tr = float(np.median([e["train_s"] for e in h]))
        vs = float(np.median([e["val_s"] for e in h]))
        mode = f"DA-{r['task']['align']}" if r["task"].get("align") else f"DG-{r['task']['loss']}"
        add(f"{name:<30}{r['task']['model']:<12}{mode:<11}{r['n_train']:>11,}{fit['epochs_run']:>7}{fit['best_epoch']:>8}"
            f"{fit['best_val']:>12.4f}{tr:>9.1f}{r['n_train'] / tr:>10,.0f}{vs:>9.2f}{fit['peak_train_mem_mb']:>9.0f}{r['load_s']:>8.1f}")
    add("(s/epoch = median training time per epoch; rows/s = source rows per second of training)")
    for name, r in tasks.items():
        add(f"\n  {name}: stopped by {r['fit']['stopped']}; val macro-F1 per epoch: "
            + ", ".join(f"{e['val_macro_f1']:.3f}" for e in r["fit"]["history"]))
        for ds, v in r["inference_timing"].items():
            add(f"    inference on {ds} test: {v['rows']:,} rows in {v['seconds']:.2f}s ({v['rows'] / v['seconds']:,.0f} rows/s)")
    add("\n2. TWO RUNS AT ONCE (T4 x2: same task on GPU 0 and GPU 1 simultaneously)")
    iso = tasks.get(cfg["pilot"]["tasks"][0]["name"])
    if par and iso:
        base = float(np.median([e["train_s"] for e in iso["fit"]["history"][:3]]))
        add(f"  isolated (phase 1, first 3 epochs): {base:.1f} s/epoch")
        for g, r in par.items():
            s = float(np.median([e["train_s"] for e in r["fit"]["history"]]))
            add(f"  GPU {g} while the other GPU is busy: {s:.1f} s/epoch  (x{s / base:.2f} vs isolated)")
    else:
        add("  not measured")
    add("\n3. EFFICIENCY (per model and input shape; latency = ms per 1,000 flows, median)")
    add(f"{'model':<12}{'F/C':>7}{'params':>10}{'FLOPs/flow':>12}{'size KiB':>9}{'GPU b32':>9}{'GPU bAMP':>9}{'GPU s32':>9}"
        f"{'GPU sAMP':>9}{'CPU1 b':>9}{'CPU1 s':>9}{'CPUall b':>9}{'CPUall s':>9}{'mem b1k':>8}{'mem b16k':>9}")
    for e in eff:
        g = lambda k: f"{e[k]:>9.2f}" if k in e else f"{'-':>9}"  # noqa: E731
        m = lambda k: f"{e[k]:>8.0f}" if k in e else f"{'-':>8}"  # noqa: E731
        add(f"{e['model']:<12}{str(e['n_features']) + '/' + str(e['n_classes']):>7}{e['params']:>10,}{e['flops']:>12,}"
            f"{e['size_bytes'] / 1024:>9.0f}" + g("gpu_fp32_batch_ms") + g("gpu_amp_batch_ms") + g("gpu_fp32_single_ms")
            + g("gpu_amp_single_ms") + g("cpu1_batch_ms") + g("cpu1_single_ms") + g("cpu_all_batch_ms") + g("cpu_all_single_ms")
            + m("gpu_infer_mem_mb_b1000") + m("gpu_infer_mem_mb_b16384").rjust(9))
    if eff:
        add(f"(b = one batch of 1,000; s = 1,000 single-flow calls; 32 = FP32, AMP = FP16 autocast; CPU1 = 1 thread, "
            f"CPUall = {eff[0].get('cpu_threads_all')} threads; mem = peak GPU MiB for batch 1,000 / 16,384; "
            f"CNN-LSTM FLOPs include the LSTM, counted or analytic depending on the torch version)")
    (out / "pilot_report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["all", "task", "efficiency"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if a.cmd == "task":
        run_task(a.name, out)
    elif a.cmd == "efficiency":
        run_efficiency(out)
    else:
        run_all(out)


if __name__ == "__main__":
    main()
