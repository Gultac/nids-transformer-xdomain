"""E1: black-box shift estimation (BBSE; Lipton, Wang & Smola, ICML 2018), training-free (docs/SPLIT_PLAN.md
section 11). For each saved final model and cross-domain direction:

  C[i, j] = P_S(yhat = i, y = j) on source val (reported decision rule), mu[i] = P_T(yhat = i) on the unlabeled
  target DA pool, w = C^-1 mu (least squares, clipped >= 0, sum_j w_j pi_S,j = 1; RLLS-style ridge towards w = 1
  if cond(C) > cond_max), corrected target posteriors p_T(y|x) ~ w_y p_S(y|x).

Also the oracle-prior diagnostic (true target-test prior; uses target labels, never a method) and the prior
L1 error. Decision rule: argmax for family tasks, the stored source-val threshold on P(attack) for binary tasks
(primary); binary with plain argmax is a secondary, descriptive variant.

    python -m nidsx.bbse nn --out DIR      # T1, B1c, B2c from the attached grid outputs (GPU)
    python -m nidsx.bbse trees --out DIR   # B3 (RF refit, same seed) and B4 (saved model.ubj) (CPU; no torch)

Each model writes DIR/records/<run id>.json when done (resumable; records of a previous version attached under
/kaggle/input are reused); `all` parts finish with DIR/bbse_<part>_summary.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from . import data, evaluate
from .common import INPUT, load_cfg, log

EPS = 1e-12


# --------------------------------------------------------------------------------------------- BBSE core (numpy)


def decide(p: np.ndarray, thr: float | None) -> np.ndarray:
    """Argmax, or for binary with a threshold: P(attack) >= thr."""
    return (p[:, 1] >= thr).astype(np.int64) if thr is not None else p.argmax(1)


def joint_confusion(pred: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """C[i, j] = P(yhat = i, y = j); rows = predicted, columns = true."""
    return np.bincount(pred * k + y, minlength=k * k).reshape(k, k) / len(y)


def estimate_w(C: np.ndarray, mu: np.ndarray, prior: np.ndarray, cond_max: float, ridge: float) -> dict:
    k = len(mu)
    try:
        cond = float(np.linalg.cond(C))
    except np.linalg.LinAlgError:
        cond = float("inf")
    if not np.isfinite(cond) or cond > cond_max:
        # RLLS-style (Azizzadenesheli et al., 2019): w = 1 + theta, ridge on theta, i.e. shrinkage towards w = 1
        b = mu - C @ np.ones(k)
        theta = np.linalg.solve(C.T @ C + ridge * np.eye(k), C.T @ b)
        w_raw, method = 1.0 + theta, "ridge"
    else:
        w_raw, method = np.linalg.lstsq(C, mu, rcond=None)[0], "lstsq"
    w = np.clip(w_raw, 0.0, None)
    s = float((w * prior).sum())
    degenerate = s <= 0
    w = np.ones(k) if degenerate else w / s
    return {"w": w, "w_raw": w_raw, "cond": cond, "method": method, "n_clipped": int((w_raw < 0).sum()),
            "degenerate": degenerate}


def correct(p: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, int]:
    """p_T(y|x) ~ w_y p_S(y|x); rows whose weighted mass is 0 keep p_S (count returned)."""
    q = p * w
    s = q.sum(1, keepdims=True)
    zero = (s[:, 0] <= 0)
    q = np.where(zero[:, None], p, q / np.where(s > 0, s, 1.0))
    return q, int(zero.sum())


def metrics(y: np.ndarray, p: np.ndarray, k: int, thr: float | None) -> dict:
    m = evaluate.from_predictions(y, decide(p, thr), k)
    out = {"macro_f1": m["macro_f1"], "balanced_acc": m["balanced_acc"]}
    if k == 2:
        out["pr_auc"] = evaluate.average_precision(y, p[:, 1])
    return out


def analyse(p_val, y_val, p_pool, p_test, y_test, prior, k: int, thr: float | None, cfg: dict) -> dict:
    """All E1 quantities for one (model, direction) under one decision rule."""
    e1 = cfg["e1"]
    C = joint_confusion(decide(p_val, thr), y_val, k)
    mu = np.bincount(decide(p_pool, thr), minlength=k) / len(p_pool)
    est = estimate_w(C, mu, prior, float(e1["cond_max"]), float(e1["ridge"]))
    q_true = np.bincount(y_test, minlength=k) / len(y_test)
    w_or = np.where(prior > 0, q_true / np.where(prior > 0, prior, 1.0), 0.0)
    p_bbse, n_fb = correct(p_test, est["w"])
    p_or, n_fb_or = correct(p_test, w_or)
    q_hat = est["w"] * prior
    return {"threshold": thr, "C": C.tolist(), "mu_pool": mu.tolist(), "cond": est["cond"], "method": est["method"],
            "w_raw": est["w_raw"].tolist(), "w": est["w"].tolist(), "n_clipped": est["n_clipped"],
            "degenerate": est["degenerate"], "w_oracle": w_or.tolist(), "prior_source_train": prior.tolist(),
            "prior_hat": q_hat.tolist(), "prior_true": q_true.tolist(), "l1_prior_error": float(np.abs(q_hat - q_true).sum()),
            "rows_fallback": {"bbse": n_fb, "oracle": n_fb_or},
            "uncorrected": metrics(y_test, p_test, k, thr), "bbse": metrics(y_test, p_bbse, k, thr),
            "oracle_prior": metrics(y_test, p_or, k, thr)}


def analyse_rules(p_val, y_val, p_pool, p_test, y_test, prior, k, thr, cfg) -> dict:
    """Primary rule (argmax; binary: source-val threshold) and, for binary, the secondary plain-argmax rule."""
    out = {"primary": analyse(p_val, y_val, p_pool, p_test, y_test, prior, k, thr if k == 2 else None, cfg)}
    if k == 2:
        out["argmax"] = analyse(p_val, y_val, p_pool, p_test, y_test, prior, k, None, cfg)
    return out


# --------------------------------------------------------------------------------------------- shared driver


class Cache:
    """Source val, target DA pools and target tests, loaded once per (dataset, task)."""

    def __init__(self, cfg: dict):
        self.cfg, self.parts, self.feats = cfg, {}, {}

    def get(self, ds: str, task: str, part: str) -> data.Part:
        key = (ds, task if part != "da_pool" else "*", part)       # the DA pool is task-independent (unfiltered)
        if key not in self.parts:
            parts, feats = data.load_parts(self.cfg, ds, task, (part,))
            self.parts[key], self.feats[ds] = parts[part], feats
            log(f"  loaded {ds}/{task} {part}: {parts[part].n:,} rows")
        return self.parts[key]


def resume(out: Path, ids: set[str]):
    n = 0
    for f in INPUT.rglob("records/*.json"):
        if f.stem in ids and not (out / "records" / f.name).exists():
            (out / "records").mkdir(parents=True, exist_ok=True)
            shutil.copy(f, out / "records" / f.name)
            n += 1
    if n:
        log(f"resumed {n} records from a previous version's output")


def record_for(rid: str, res: dict, probs, cache: Cache, cfg: dict, saved_check) -> dict:
    """probs(x) -> source-model posteriors; saved_check(ds, p_test, y) -> reproduction dict."""
    spec, k = res["spec"], res["n_classes"]
    prior = np.asarray(res["prior"], dtype=np.float64)
    thr = res["val_threshold"] if not isinstance(res["val_threshold"], dict) else res["val_threshold"].get("argmax")
    val = cache.get(spec["source"], spec["task"], "val")
    p_val = probs(val.x)
    rec = {"id": rid, "block": spec["block"], "model": spec["model"], "source": spec["source"], "task": spec["task"],
           "seed": spec["seed"], "n_classes": k, "n_val": int(val.n), "directions": {}}
    for ds in spec["tests"]:
        if ds == spec["source"]:
            continue
        pool, test = cache.get(ds, spec["task"], "da_pool"), cache.get(ds, spec["task"], "test")
        if cache.feats[ds] != cache.feats[spec["source"]]:
            raise ValueError(f"{rid}: feature order of {ds} differs from {spec['source']}")
        p_test = probs(test.x)
        d = analyse_rules(p_val, val.y, probs(pool.x), p_test, test.y, prior, k, thr, cfg)
        d["n_pool"], d["n_test"] = int(pool.n), int(test.n)
        d["reproduction"] = saved_check(ds, p_test, test.y)
        rec["directions"][ds] = d
        pr = d["primary"]
        log(f"  {rid} -> {ds}: macro-F1 {pr['uncorrected']['macro_f1']:.4f} -> BBSE {pr['bbse']['macro_f1']:.4f} "
            f"(oracle {pr['oracle_prior']['macro_f1']:.4f}); L1 prior error {pr['l1_prior_error']:.3f}; "
            f"cond {pr['cond']:.1f} ({pr['method']}); repro {d['reproduction']}")
    return rec


def write_record(out: Path, rec: dict):
    (out / "records").mkdir(parents=True, exist_ok=True)
    tmp = out / "records" / f"{rec['id']}.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    tmp.replace(out / "records" / f"{rec['id']}.json")


def finish(out: Path, part: str, ids: list[str], t0: float):
    recs = [json.loads((out / "records" / f"{i}.json").read_text()) for i in ids if (out / "records" / f"{i}.json").exists()]
    flagged = [f"{r['id']} -> {ds}" for r in recs for ds, d in r["directions"].items() if d["reproduction"]["flag"]]
    summary = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "part": part,
               "runtime_s": time.time() - t0, "expected": len(ids), "complete": len(recs),
               "missing": sorted(set(ids) - {r["id"] for r in recs}), "reproduction_flagged": flagged, "records": recs}
    (out / f"bbse_{part}_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    log(f"bbse {part}: {len(recs)}/{len(ids)} models; reproduction flagged: {len(flagged)} {flagged[:5]}")


def repro(saved_logits_or_proba: np.ndarray, p_test: np.ndarray, y: np.ndarray, old: dict, k: int, thr) -> dict:
    """Agreement of recomputed test posteriors with the saved predictions and committed metrics (section 10.5 rule)."""
    agree = float((saved_logits_or_proba.argmax(1) == p_test.argmax(1)).mean())
    m = metrics(y, p_test, k, None)
    d_f1 = abs(m["macro_f1"] - old["argmax"]["macro_f1"])
    d_pr = abs(m.get("pr_auc", 0.0) - (old.get("pr_auc") or 0.0))
    return {"argmax_agreement": agree, "abs_diff_macro_f1": d_f1, "abs_diff_pr_auc": d_pr, "flag": bool(d_f1 > 1e-3 or d_pr > 1e-3)}


# --------------------------------------------------------------------------------------------- NN models (GPU)


def run_nn(out: Path):
    import torch

    from . import models, train
    cfg = load_cfg()
    t0 = time.time()
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    amp, eb = cfg["training"]["amp"], cfg["training"]["eval_batch_size"]
    blocks, g = set(cfg["e1"]["nn_blocks"]), cfg["grid"]
    runs = {}
    for res in sorted(INPUT.rglob("runs/*/result.json")):
        rid = res.parent.name
        if rid.split("__")[0] in blocks and "__to_" not in rid and rid not in runs:
            runs[rid] = res.parent
    expected = len(blocks) * len(g["configs"]) * len(g["seeds"])
    if len(runs) != expected:
        raise ValueError(f"found {len(runs)} runs of {sorted(blocks)}, expected {expected}")
    out.mkdir(parents=True, exist_ok=True)
    resume(out, set(runs))
    cache = Cache(cfg)
    log(f"bbse nn: {len(runs)} models on {dev}")
    for rid, rdir in runs.items():
        if (out / "records" / f"{rid}.json").exists():
            continue
        res = json.loads((rdir / "result.json").read_text())
        spec, k = res["spec"], res["n_classes"]
        pz = np.load(rdir / "preprocessor.npz")
        pre = data.Preprocessor(cfg)
        pre.mean, pre.std = pz["mean"], pz["std"]
        model = models.build(spec["model"], res["n_features"], k, cfg, spec["overrides"]).to(dev)
        model.load_state_dict(torch.load(rdir / "model.pt", map_location=dev))
        model.eval()

        def probs(x, model=model, pre=pre):
            logits = train.predict_logits(model, torch.as_tensor(pre.transform(x), device=dev), eb, amp).cpu().numpy()
            return evaluate.softmax(logits.astype(np.float64))

        def saved_check(ds, p_test, y, rdir=rdir, res=res, k=k):
            return repro(np.load(rdir / f"pred_{ds}.npz")["logits"].astype(np.float32), p_test, y, res["tests"][ds], k, None)

        write_record(out, record_for(rid, res, probs, cache, cfg, saved_check))
        del model
    finish(out, "nn", list(runs), t0)


# --------------------------------------------------------------------------------------------- trees (CPU, no torch)


def run_trees(out: Path):
    from .trees import build, proba, rule_logits
    cfg = load_cfg()
    t0 = time.time()
    blocks = set(cfg["e1"]["tree_blocks"])
    runs = {}
    for res in sorted(INPUT.rglob("runs/*/result.json")):
        rid = res.parent.name
        if rid.split("__")[0] in blocks and rid not in runs:
            runs[rid] = res.parent
    g = cfg["grid"]
    expected = len(blocks) * len(g["configs"]) * len(g["seeds"])
    if len(runs) != expected:
        raise ValueError(f"found {len(runs)} tree runs of {sorted(blocks)}, expected {expected}")
    out.mkdir(parents=True, exist_ok=True)
    resume(out, set(runs))
    cache = Cache(cfg)
    tau = cfg["loss"]["logit_adjustment_tau"]
    log(f"bbse trees: {len(runs)} models")
    for rid, rdir in sorted(runs.items(), key=lambda kv: kv[0]):
        if (out / "records" / f"{rid}.json").exists():
            continue
        res = json.loads((rdir / "result.json").read_text())
        spec, k = res["spec"], res["n_classes"]
        prior = np.asarray(res["prior"], dtype=np.float64)
        pz = np.load(rdir / "preprocessor.npz")
        pre = data.Preprocessor(cfg)
        pre.mean, pre.std = pz["mean"], pz["std"]
        t1 = time.perf_counter()
        if spec["model"] == "rf":                     # not saved (size): deterministic refit, same data and seed
            train_part = cache.get(spec["source"], spec["task"], "train")
            model = build(spec, k)
            model.fit(pre.transform(train_part.x), train_part.y)
            how = "refit"
        else:
            from xgboost import XGBClassifier
            model = XGBClassifier()
            model.load_model(rdir / "model.ubj")
            model.present_ = np.arange(k) if model.n_classes_ == k else \
                np.unique(cache.get(spec["source"], spec["task"], "train").y)
            how = "loaded model.ubj"
        log(f"  {rid}: {how} ({time.perf_counter() - t1:.0f}s)")

        def probs(x, model=model, pre=pre):
            # the argmax rule's posteriors, exactly as scored by nidsx.trees: softmax(log(p + eps))
            return evaluate.softmax(rule_logits(proba(model, pre.transform(x), k), prior, tau)["argmax"])

        def saved_check(ds, p_test, y, rdir=rdir, res=res, k=k):
            return repro(np.load(rdir / f"pred_{ds}.npz")["proba"].astype(np.float32), p_test, y, res["tests"][ds]["argmax"], k, None)

        rec = record_for(rid, res, probs, cache, cfg, saved_check)
        rec["model_source"] = how
        write_record(out, rec)
        del model
    finish(out, "trees", list(runs), t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["nn", "trees"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (run_nn if a.part == "nn" else run_trees)(Path(a.out))


if __name__ == "__main__":
    main()
