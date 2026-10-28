"""P2 feature attribution and P3 near-duplicate leakage (docs/SPLIT_PLAN.md section 10.6). GPU, inference only.

    python -m nidsx.posthoc all --out DIR         # P2 on GPU 0 and P3 on GPU 1 in parallel, then the report
    python -m nidsx.posthoc attrib --out DIR      # P2: expected gradients (T1, B1c, B2c) + attention rollout (T1)
    python -m nidsx.posthoc neardup --out DIR     # P3: near-duplicate rate per class, scores with / without them

Saved week-1/week-2 models, preprocessing statistics and predictions are read from the attached grid outputs.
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
from scipy import stats as st

from . import data, evaluate, models
from .common import INPUT, ckey, load_cfg, log
from .rows import attribution_rows

BLOCKS = {"T1": "transformer", "B1c": "mlp", "B2c": "cnn_lstm"}


def run_dir(rid: str) -> Path:
    hits = sorted({p.parent for p in INPUT.rglob(f"runs/{rid}/result.json")})
    if not hits:
        raise FileNotFoundError(f"run {rid} not found under {INPUT}")
    return hits[0]


def load_model(rid: str, dev) -> tuple[torch.nn.Module, dict, dict]:
    rdir = run_dir(rid)
    res = json.loads((rdir / "result.json").read_text())
    cfg = load_cfg()
    m = models.build(res["spec"]["model"], res["n_features"], res["n_classes"], cfg, res["spec"]["overrides"]).to(dev)
    m.load_state_dict(torch.load(rdir / "model.pt", map_location=dev))
    m.eval()
    pz = np.load(rdir / "preprocessor.npz")
    return m, res, {"mean": pz["mean"], "std": pz["std"], "features": list(pz["features"]), "dir": rdir}


def check_pre(pre: data.Preprocessor, saved: dict, feats: list[str], rid: str):
    if saved["features"] != feats or not (np.allclose(pre.mean, saved["mean"], rtol=0, atol=1e-9)
                                          and np.allclose(pre.std, saved["std"], rtol=0, atol=1e-9)):
        raise ValueError(f"{rid}: refitted preprocessing differs from the saved preprocessor.npz")


# --------------------------------------------------------------------------------------------- P2


def expected_gradients(model, x: torch.Tensor, y: torch.Tensor, bg: torch.Tensor, samples: int,
                       gen: torch.Generator, chunk_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-row attributions (n, F) of the true-class logit, and the completeness error per row."""
    attrs, errs = [], []
    with torch.no_grad():
        f_bg = model(bg).float()                                   # (B, C)
    for i in range(0, len(x), chunk_rows):
        xc, yc = x[i:i + chunk_rows], y[i:i + chunk_rows]
        n = len(xc)
        xr = xc.repeat_interleave(samples, 0)
        yr = yc.repeat_interleave(samples, 0)
        b = bg[torch.randint(0, len(bg), (n * samples,), device=x.device, generator=gen)]
        a = torch.rand(n * samples, 1, device=x.device, generator=gen)
        xi = (b + a * (xr - b)).requires_grad_(True)
        out = model(xi).float().gather(1, yr[:, None]).sum()
        g, = torch.autograd.grad(out, xi)
        at = (g * (xr - b)).view(n, samples, -1).mean(1)
        with torch.no_grad():
            fx = model(xc).float().gather(1, yc[:, None])[:, 0]
        target = fx - f_bg.mean(0).gather(0, yc)                 # f(x) - E_b f(b), true class
        errs.append(((at.sum(1) - target).abs() / target.abs().clamp_min(1e-6)).detach().cpu().numpy())
        attrs.append(at.detach().cpu().numpy())
    return np.concatenate(attrs), np.concatenate(errs)


def rollout(model: models.TabTransformer, x: torch.Tensor, chunk: int = 512) -> np.ndarray:
    """CLS-row attention rollout over the feature tokens, mean over rows, normalized to sum 1."""
    for blk in model.blocks:
        blk.attn.record = True
    acc = None
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            model(x[i:i + chunk])
            r = None
            for blk in model.blocks:
                a = blk.attn.last.float().mean(1)                       # (B, T, T), heads averaged
                a = 0.5 * a + 0.5 * torch.eye(a.shape[-1], device=a.device)
                a = a / a.sum(-1, keepdim=True)
                r = a if r is None else a @ r
            cls = r[:, 0, 1:].sum(0)
            acc = cls if acc is None else acc + cls
    for blk in model.blocks:
        blk.attn.record = False
        blk.attn.__dict__.pop("last", None)
    v = acc.cpu().numpy()
    return v / v.sum()


def run_attrib(out: Path, part: int = 1, n_parts: int = 1, recheck: bool = False):
    """P2 for the configs of this part (config i goes to part i % n_parts + 1). Each model's records are saved to
    attrib_parts/<run id>.json as soon as it finishes; existing files are skipped (resume within a session)."""
    cfg = load_cfg()
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    pc = dict(cfg["posthoc"])
    seeds = cfg["grid"]["seeds"]
    pdir = out / "attrib_parts"
    if recheck:                               # section 10.7: same rows and background, more samples, seed subset
        pc["samples"], seeds, pdir = pc["recheck"]["samples"], pc["recheck"]["seeds"], out / "attrib_recheck_parts"
    t0 = time.time()
    pdir.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(cfg["grid"]["configs"]):
        if i % n_parts != part - 1:
            continue
        key = ckey(c)
        if all((pdir / f"{b}__{m}__{key}__s{sd}.json").exists() for b, m in BLOCKS.items() for sd in seeds):
            continue
        src, feats = data.load_parts(cfg, c["source"], c["task"], ("train", "test"))
        tests = {c["source"]: src["test"]}
        for ds in c["tests"]:
            if ds not in tests:
                tests[ds] = data.load_parts(cfg, ds, c["task"], ("test",))[0]["test"]
        pre = data.Preprocessor(cfg).fit(src["train"].x)
        rng = np.random.default_rng([pc["seed"], 1])
        bg_idx = rng.choice(src["train"].n, pc["background"], replace=False)
        bg = torch.as_tensor(pre.transform(src["train"].x[bg_idx]), device=dev)
        rows = {ds: attribution_rows(p.y, c["task"], ds, pc["rows"]) for ds, p in tests.items()}
        xs = {ds: torch.as_tensor(pre.transform(p.x[rows[ds]]), device=dev) for ds, p in tests.items()}
        ys = {ds: torch.as_tensor(p.y[rows[ds]], device=dev) for ds, p in tests.items()}
        log(f"P2 {key}: background {len(bg)}, rows " + ", ".join(f"{d} {len(r)}" for d, r in rows.items()))
        for block, model_name in BLOCKS.items():
            for seed in seeds:
                rid = f"{block}__{model_name}__{key}__s{seed}"
                if (pdir / f"{rid}.json").exists():
                    continue
                model, res, saved = load_model(rid, dev)
                check_pre(pre, saved, feats, rid)
                # interpolated inputs per forward/backward batch: the cuDNN LSTM keeps backward state for the whole
                # batch (v1 ran out of memory at 51,200 on a 14.6 GiB T4), so the CNN-LSTM gets a smaller batch
                chunk_rows = max(1, pc["eg_batch"][model_name] // pc["samples"])
                recs = []
                for m in model.modules():      # cuDNN LSTM backward needs train mode; a 1-layer LSTM has no dropout,
                    if isinstance(m, torch.nn.LSTM):     # so its output is unchanged (BatchNorm/Dropout stay in eval)
                        assert m.num_layers == 1
                        m.train()
                for ds in tests:
                    gen = torch.Generator(device=dev).manual_seed(int(seed) * 1000 + list(tests).index(ds))
                    att, err = expected_gradients(model, xs[ds], ys[ds], bg, pc["samples"], gen, chunk_rows)
                    imp = np.abs(att).mean(0)
                    rec = {"block": block, "model": model_name, "source": c["source"], "task": c["task"], "test": ds,
                           "in_domain": ds == c["source"], "seed": seed, "n_rows": int(len(att)),
                           "importance": (imp / imp.sum()).tolist(), "mean_signed": att.mean(0).tolist(),
                           "completeness_rel_err_median": float(np.median(err))}
                    if block == "T1":
                        rec["rollout"] = rollout(model, xs[ds]).tolist()
                    recs.append(rec)
                tmp = pdir / f"{rid}.json.tmp"
                tmp.write_text(json.dumps(recs))
                tmp.replace(pdir / f"{rid}.json")
                log(f"  {rid}: done ({time.time() - t0:.0f}s)")
                del model
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
    log(f"P2 part {part}/{n_parts} done: {(time.time() - t0) / 60:.1f} min")


def merge_attrib(out: Path, runtime_s: float, recheck: bool = False):
    cfg = load_cfg()
    pdir = out / ("attrib_recheck_parts" if recheck else "attrib_parts")
    seeds = cfg["posthoc"]["recheck"]["seeds"] if recheck else cfg["grid"]["seeds"]
    records, missing = [], []
    for c in cfg["grid"]["configs"]:
        for b, m in BLOCKS.items():
            for sd in seeds:
                f = pdir / f"{b}__{m}__{ckey(c)}__s{sd}.json"
                if f.exists():
                    records += json.loads(f.read_text())
                else:
                    missing.append(f.stem)
    if missing:
        raise RuntimeError(f"P2 incomplete: {len(missing)} models missing, e.g. {missing[:5]}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    summary = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runtime_s": runtime_s,
               "device": dev, "features": {ckey(c): None for c in cfg["grid"]["configs"]}, "records": records}
    for c in cfg["grid"]["configs"]:
        summary["features"][ckey(c)] = data.feature_columns(data.find("clean", c["source"]))
    if recheck:
        summary["samples"] = cfg["posthoc"]["recheck"]["samples"]
    (out / ("attrib_recheck_summary.json" if recheck else "attrib_summary.json")).write_text(json.dumps(summary, indent=1))
    log(f"P2 merged: {len(records)} records")


# --------------------------------------------------------------------------------------------- P3


def nn_dist(q: torch.Tensor, ref: torch.Tensor, exclude: torch.Tensor | None = None, k: int = 8,
            q_chunk: int = 2048, r_chunk: int = 131072) -> torch.Tensor:
    """Exact L2 distance of each query row to its nearest reference row: matmul top-k candidates, then the exact
    distance recomputed for the candidates. `exclude` (per query, a reference index) removes the row itself."""
    rn = (ref * ref).sum(1)
    out = torch.empty(len(q), device=q.device)
    for i in range(0, len(q), q_chunk):
        qc = q[i:i + q_chunk]
        qn = (qc * qc).sum(1)
        best_d, best_i = None, None
        for j in range(0, len(ref), r_chunk):
            d2 = qn[:, None] + rn[None, j:j + r_chunk] - 2 * qc @ ref[j:j + r_chunk].T
            if exclude is not None:
                ex = exclude[i:i + q_chunk] - j
                ok = (ex >= 0) & (ex < d2.shape[1])
                d2[ok.nonzero()[:, 0], ex[ok]] = float("inf")
            v, ix = torch.topk(d2, min(k, d2.shape[1]), dim=1, largest=False)
            ix = ix + j
            if best_d is None:
                best_d, best_i = v, ix
            else:
                cd, ci = torch.cat([best_d, v], 1), torch.cat([best_i, ix], 1)
                best_d, o = torch.topk(cd, k, dim=1, largest=False)
                best_i = ci.gather(1, o)
        exact = (ref[best_i] - qc[:, None, :]).pow(2).sum(-1).sqrt()       # (q, k)
        if exclude is not None:
            exact[best_i == exclude[i:i + q_chunk, None]] = float("inf")
        out[i:i + q_chunk] = exact.min(1).values
    return out


def run_neardup(out: Path):
    cfg = load_cfg()
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    pc = cfg["posthoc"]
    t0 = time.time()
    res = []
    for c in cfg["grid"]["configs"]:
        key = ckey(c)
        k = len(cfg["targets"][c["task"]]["classes"])
        src, feats = data.load_parts(cfg, c["source"], c["task"], ("train", "test"))
        tr, te = src["train"], src["test"]
        pre = data.Preprocessor(cfg).fit(tr.x)
        _, _, saved = load_model(f"T1__transformer__{key}__s{cfg['grid']['seeds'][0]}", "cpu")
        check_pre(pre, saved, feats, key)
        xtr = torch.as_tensor(pre.transform(tr.x), device=dev)
        xte = torch.as_tensor(pre.transform(te.x), device=dev)
        rng = np.random.default_rng([pc["seed"], 2])
        sub = np.sort(rng.choice(tr.n, min(pc["eps_rows"], tr.n), replace=False))
        sub_t = torch.as_tensor(sub, device=dev)
        d_tr = nn_dist(xtr[sub_t], xtr, exclude=sub_t).cpu().numpy()
        eps = float(np.percentile(d_tr, pc["eps_percentile"]))
        d_te = nn_dist(xte, xtr).cpu().numpy()
        near = d_te <= eps
        train_rows = {r.tobytes() for r in np.ascontiguousarray(tr.x)}
        exact = np.fromiter((r.tobytes() in train_rows for r in np.ascontiguousarray(te.x)), bool, count=te.n)
        del train_rows, xtr, xte
        per_class = []
        for ci, name in enumerate(cfg["targets"][c["task"]]["classes"]):
            m = te.y == ci
            per_class.append({"class": str(name), "n_test": int(m.sum()), "n_near": int(near[m].sum()),
                              "n_exact": int(exact[m].sum()), "rate_near": float(near[m].mean()) if m.any() else None})
        scores = {}
        for block, model_name in BLOCKS.items():
            for seed in cfg["grid"]["seeds"]:
                rid = f"{block}__{model_name}__{key}__s{seed}"
                pz = np.load(run_dir(rid) / f"pred_{c['source']}.npz")
                if not np.array_equal(pz["y"].astype(np.int64), te.y):
                    raise ValueError(f"{rid}: saved predictions are not aligned with the test rows")
                lg = pz["logits"].astype(np.float32)
                scores.setdefault(block, []).append({"seed": seed, "all": evaluate.score(te.y, lg, k),
                                                     "no_near_dup": evaluate.score(te.y[~near], lg[~near], k)})
        res.append({"config": key, "n_train": int(tr.n), "n_test": int(te.n), "eps": eps,
                    "eps_sample": int(len(sub)), "train_nn_dist_percentiles": {str(q): float(np.percentile(d_tr, q))
                                                                                for q in (0, 1, 5, 25, 50)},
                    "n_near": int(near.sum()), "n_exact": int(exact.sum()), "per_class": per_class, "scores": scores})
        log(f"P3 {key}: eps {eps:.4g}, near-duplicates {near.sum():,}/{te.n:,} ({near.mean():.2%}), "
            f"exact {exact.sum():,} ({time.time() - t0:.0f}s)")
    summary = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runtime_s": time.time() - t0,
               "device": str(dev), "configs": res}
    (out / "neardup_summary.json").write_text(json.dumps(summary, indent=1))
    log(f"P3 done: {summary['runtime_s'] / 60:.1f} min")


# --------------------------------------------------------------------------------------------- report


def _ms(v) -> str:
    v = np.asarray(v, dtype=np.float64)
    return f"{v.mean():.4f}±{v.std(ddof=1):.4f}" if len(v) > 1 else f"{v.mean():.4f}"


def write_report(out: Path):
    cfg = load_cfg()
    L = ["=" * 120, "Post-hoc analyses P2 (attribution) and P3 (near-duplicate leakage) (docs/SPLIT_PLAN.md section 10.6)",
         f"generated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", "=" * 120]
    a = json.loads((out / "attrib_summary.json").read_text())
    L.append(f"\nP2 ATTRIBUTION (expected gradients, true-class logit; {a['runtime_s'] / 60:.1f} min on {a['device']}; "
             f"importance = mean |attribution|, normalized per model, averaged over seeds)")
    L.append(f"    completeness: median relative error per (model, seed, test set), max over records "
             f"{max(r['completeness_rel_err_median'] for r in a['records']):.3f}")
    L.append(f"    {'model':<5}{'direction':<36}{'Spearman':>9}{'Kendall':>9}{'top-10 overlap':>15}  top-5 in-domain | top-5 cross-domain")
    imp = {}
    for r in a["records"]:
        imp.setdefault((r["block"], r["source"], r["task"], r["test"]), []).append(r)
    rows = []
    for c in cfg["grid"]["configs"]:
        feats = a["features"][ckey(c)]
        for block in BLOCKS:
            idv = np.mean([r["importance"] for r in imp[(block, c["source"], c["task"], c["source"])]], 0)
            for t in c["tests"]:
                if t == c["source"]:
                    continue
                cdv = np.mean([r["importance"] for r in imp[(block, c["source"], c["task"], t)]], 0)
                sp, kd = st.spearmanr(idv, cdv).statistic, st.kendalltau(idv, cdv).statistic
                ov = len(set(np.argsort(-idv)[:10]) & set(np.argsort(-cdv)[:10]))
                rows.append({"block": block, "source": c["source"], "task": c["task"], "target": t, "spearman": float(sp),
                             "kendall": float(kd), "top10_overlap": ov,
                             "top10_in_domain": [feats[j] for j in np.argsort(-idv)[:10]],
                             "top10_cross": [feats[j] for j in np.argsort(-cdv)[:10]]})
                L.append(f"    {block:<5}{c['source'] + '/' + c['task'] + ' -> ' + t:<36}{sp:>9.3f}{kd:>9.3f}{ov:>12}/10  "
                         + ", ".join(rows[-1]["top10_in_domain"][:5]) + " | " + ", ".join(rows[-1]["top10_cross"][:5]))
    roll = []
    for (block, s, task, t), rs in imp.items():
        if block == "T1":
            eg, ro = np.mean([r["importance"] for r in rs], 0), np.mean([r["rollout"] for r in rs], 0)
            roll.append(float(st.spearmanr(eg, ro).statistic))
    L.append(f"    T1 attention rollout vs expected gradients (Spearman over features, per config and test set): "
             f"median {np.median(roll):.3f}, range {min(roll):.3f} to {max(roll):.3f} (n = {len(roll)})")
    if not (out / "neardup_summary.json").exists():
        L.append("\nP3 NEAR-DUPLICATES: not part of this run (see the run that produced neardup_summary.json)")
        (out / "posthoc_report.txt").write_text("\n".join(L) + "\n")
        (out / "attrib_comparison.json").write_text(json.dumps({"rows": rows, "rollout_vs_eg_spearman": roll}, indent=1))
        print("\n".join(L), flush=True)
        return
    n = json.loads((out / "neardup_summary.json").read_text())
    L.append(f"\nP3 NEAR-DUPLICATES (test rows vs train sample, source-standardized L2; eps = 1st percentile of "
             f"within-train NN distance; {n['runtime_s'] / 60:.1f} min on {n['device']})")
    for r in n["configs"]:
        L.append(f"    {r['config']:<24} eps {r['eps']:.4g}  near-dup {r['n_near']:,}/{r['n_test']:,} "
                 f"({r['n_near'] / r['n_test']:.2%})  exact {r['n_exact']:,}")
        L.append("        per class: " + ", ".join(f"{p['class']} {p['n_near']}/{p['n_test']}"
                                               + (f" ({p['rate_near']:.1%})" if p["rate_near"] is not None else "")
                                               for p in r["per_class"]))
        for block, ss in r["scores"].items():
            g = lambda part, f: _ms([f(x[part]) for x in ss])  # noqa: E731
            extra = ""
            if "pr_auc" in ss[0]["all"]:
                extra = f" | PR-AUC {g('all', lambda t: t['pr_auc'])} -> {g('no_near_dup', lambda t: t['pr_auc'])}"
            L.append(f"        {block:<4} macro-F1 all {g('all', lambda t: t['argmax']['macro_f1'])} -> without near-dup "
                     f"{g('no_near_dup', lambda t: t['argmax']['macro_f1'])} | bal-acc "
                     f"{g('all', lambda t: t['argmax']['balanced_acc'])} -> {g('no_near_dup', lambda t: t['argmax']['balanced_acc'])}"
                     + extra)
    (out / "posthoc_report.txt").write_text("\n".join(L) + "\n")
    (out / "attrib_comparison.json").write_text(json.dumps({"rows": rows, "rollout_vs_eg_spearman": roll}, indent=1))
    print("\n".join(L), flush=True)


def run_all(out: Path):
    """posthoc.parts selects the analyses. With P3: P2 on GPU 0 and P3 on GPU 1. P2 only: P2 split over all GPUs."""
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg()
    t0 = time.time()
    n_gpu = torch.cuda.device_count()
    with_nd = "neardup" in cfg["posthoc"]["parts"]
    recheck = cfg["posthoc"]["parts"] == ["recheck"]
    n_attrib = 1 if with_nd else max(1, n_gpu, int(os.environ.get("NIDSX_ATTRIB_SPLIT", "1")))
    cmd = "recheck" if recheck else "attrib"
    jobs = [(f"{cmd}_{i}", [cmd, "--part", f"{i}/{n_attrib}"], i - 1) for i in range(1, n_attrib + 1)]
    if with_nd:
        jobs.append(("neardup", ["neardup"], 1))
    procs = []
    for name, args, gpu in jobs:
        env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        if n_gpu:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu % n_gpu)
        logf = open(out / f"{name}.log", "w")
        procs.append((name, subprocess.Popen([sys.executable, "-m", "nidsx.posthoc", *args, "--out", str(out)],
                                             env=env, stdout=logf, stderr=subprocess.STDOUT), logf))
    failed = []
    for cmd, p, logf in procs:
        code = p.wait()
        logf.close()
        print((out / f"{cmd}.log").read_text()[-3000:], flush=True)
        if code:
            failed.append(cmd)
    if failed:
        sys.exit(f"failed: {failed}")
    merge_attrib(out, time.time() - t0, recheck=recheck)
    if not recheck:
        write_report(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["all", "attrib", "recheck", "neardup", "report"])
    ap.add_argument("--part", default="1/1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd in ("attrib", "recheck"):
        i, n = map(int, a.part.split("/"))
        run_attrib(out, i, n, recheck=a.cmd == "recheck")
    else:
        {"all": run_all, "neardup": run_neardup, "report": write_report}[a.cmd](out)


if __name__ == "__main__":
    main()
