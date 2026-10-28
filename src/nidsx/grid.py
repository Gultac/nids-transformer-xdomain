"""Experiment grid (docs/SPLIT_PLAN.md section 7).

Week 1: H1/H2 tuning, selection, then T1, T2, B1, B2 with 5 seeds.
Week 2: B1c, B2c (CE baselines, DG) and T3, T4 (transformer, CE + MMD / CORAL, DA per direction), using the
week-1 selection (attached kernel output, SHA-256 checked); then the pre-registered loss rule.
DANN: T5 (transformer, CE + DANN, section 10.8), the week-2 DA directions with the same selection.
E2: T3/T4 with other alignment weights (section 11), the week-2 DA directions with the same selection.

    python -m nidsx.grid all --out DIR            # week 1: orchestrate everything (one worker per GPU), resumable
    python -m nidsx.grid week2 --out DIR          # week 2, same mechanics
    python -m nidsx.grid dann --out DIR           # T5, same mechanics
    python -m nidsx.grid e2 --out DIR             # E2 lambda sensitivity, same mechanics
    python -m nidsx.grid run --spec FILE --out DIR   # one run (spawned by `all`)

Each run writes DIR/runs/<run id>/result.json last (atomically), so a run directory with result.json is
complete. `all` skips completed runs, also those found in a previous kernel version's output attached under
/kaggle/input, and stops starting new runs when the session budget would be exceeded.
Tuning runs are scored on source val only. Final runs are also scored on the test sets; nothing on a test
set feeds back into any choice (selection uses tuning runs, i.e. source val).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from . import data, efficiency, evaluate, models, train
from .losses import DomainClassifier

from .common import INPUT, T0, ckey, load_cfg, log  # noqa: F401  (re-exported for adapt/posthoc)


# --------------------------------------------------------------------------------------------- run specs


def settings(tcfg: dict) -> list[dict]:
    """All settings of a tuning grid: model overrides + learning rate + a short tag."""
    grid = tcfg["grid"]
    keys = [k for k in grid if k != "lr"]
    out = []
    for combo in itertools.product(*(grid[k] for k in keys), grid["lr"]):
        ov = dict(zip(keys, combo[:-1]))
        lr = combo[-1]
        if tcfg["model"] == "transformer":
            ov["d_ff"] = tcfg["d_ff_factor"] * ov["d_model"]
            tag = f"d{ov['d_model']}_l{ov['n_layers']}_lr{lr:g}"
        else:
            tag = "h" + "-".join(map(str, ov["hidden"])) + f"_lr{lr:g}"
        out.append({"tag": tag, "overrides": ov, "lr": lr})
    return out


def tuning_specs(cfg: dict) -> list[dict]:
    g = cfg["grid"]
    specs = []
    for block, t in g["tuning"].items():
        for c in g["configs"]:
            for st in settings(t):
                specs.append({"id": f"{block}__{t['model']}__{st['tag']}__{ckey(c)}__s{g['tuning_seed']}",
                              "phase": "tune", "block": block, "model": t["model"], "loss": t["loss"],
                              "setting": st["tag"], "overrides": st["overrides"], "lr": st["lr"],
                              "source": c["source"], "task": c["task"], "tests": [], "seed": g["tuning_seed"],
                              "max_epochs": g["tuning_max_epochs"]})
    return specs


def _chosen(cfg: dict, f: dict, selection: dict, key: str) -> dict:
    if f.get("settings_from"):
        return selection[f["settings_from"]][key]
    return {"setting": "default", "overrides": {}, "lr": cfg["training"]["lr"]}


def week2_specs(cfg: dict, selection: dict, dg: list[dict] | None = None, da: list[dict] | None = None) -> list[dict]:
    """B1c/B2c: DG like the week-1 final runs (7 configs x seeds). T3/T4: DA, one model per direction, tested on
    the source test and the target test; settings of the direction's source config. `dg` / `da` replace the
    week-2 block lists (T5 uses da = grid.dann.da, dg = [])."""
    g, w = cfg["grid"], cfg["grid"]["week2"]
    dg, da = (w["dg"] if dg is None else dg), (w["da"] if da is None else da)
    specs = []
    for f in dg:
        for c in g["configs"]:
            sel = _chosen(cfg, f, selection, ckey(c))
            for seed in g["seeds"]:
                specs.append({"id": f"{f['block']}__{f['model']}__{ckey(c)}__s{seed}", "phase": "final",
                              "block": f["block"], "model": f["model"], "loss": f["loss"], "setting": sel["setting"],
                              "overrides": sel["overrides"], "lr": sel["lr"], "source": c["source"],
                              "task": c["task"], "tests": c["tests"], "seed": seed, "max_epochs": None})
    for f in da:
        for d in w["directions"]:
            sel = _chosen(cfg, f, selection, ckey(d))
            for seed in g["seeds"]:
                specs.append({"id": f"{f['block']}__{f['model']}__{ckey(d)}__to_{d['target']}__s{seed}",
                              "phase": "final", "block": f["block"], "model": f["model"], "loss": f["loss"],
                              "align": f["align"], "target": d["target"], "setting": sel["setting"],
                              "overrides": sel["overrides"], "lr": sel["lr"], "source": d["source"],
                              "task": d["task"], "tests": [d["source"], d["target"]], "seed": seed, "max_epochs": None})
    return specs


def final_specs(cfg: dict, selection: dict) -> list[dict]:
    g = cfg["grid"]
    specs = []
    for f in g["final"]:
        for c in g["configs"]:
            sel = selection[f["settings_from"]][ckey(c)] if f.get("settings_from") else \
                {"setting": "default", "overrides": {}, "lr": cfg["training"]["lr"]}
            for seed in g["seeds"]:
                specs.append({"id": f"{f['block']}__{f['model']}__{ckey(c)}__s{seed}", "phase": "final",
                              "block": f["block"], "model": f["model"], "loss": f["loss"], "setting": sel["setting"],
                              "overrides": sel["overrides"], "lr": sel["lr"], "source": c["source"],
                              "task": c["task"], "tests": c["tests"], "seed": seed, "max_epochs": None})
    return specs


# --------------------------------------------------------------------------------------------- one run


def run_one(spec: dict, out: Path):
    cfg = load_cfg()
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    rdir = out / "runs" / spec["id"]
    rdir.mkdir(parents=True, exist_ok=True)
    log(f"run {spec['id']} on {torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'}")
    t_all = time.perf_counter()
    torch.manual_seed(spec["seed"])
    np.random.seed(spec["seed"])
    src_parts = ("train", "val", "test") if spec["source"] in spec["tests"] else ("train", "val")
    src, feats = data.load_parts(cfg, spec["source"], spec["task"], src_parts)
    tests = {spec["source"]: src["test"]} if "test" in src else {}
    for ds in spec["tests"]:
        if ds not in tests:
            tests[ds] = data.load_parts(cfg, ds, spec["task"], ("test",))[0]["test"]
    pre = data.Preprocessor(cfg).fit(src["train"].x)
    to = lambda a: torch.as_tensor(pre.transform(a), device=dev)  # noqa: E731
    xt = None
    if spec.get("align"):                  # unlabeled target pool, preprocessed with the source statistics
        xt = to(data.load_parts(cfg, spec["target"], spec["task"], ("da_pool",))[0]["da_pool"].x)
    xs, xv = to(src["train"].x), to(src["val"].x)
    ys, yv = (torch.as_tensor(p.y, device=dev) for p in (src["train"], src["val"]))
    k = len(cfg["targets"][spec["task"]]["classes"])
    prior = data.class_prior(src["train"].y, k)
    model = models.build(spec["model"], len(feats), k, cfg, spec["overrides"]).to(dev)
    fl = efficiency.flops_per_flow(model, len(feats))
    dom = None
    if spec.get("align") == "dann":         # training-time only; inference and model size are unchanged
        dom = DomainClassifier(model.head.in_features, cfg["da"]["dann_hidden"]).to(dev)
    res = train.fit(model, xs, ys, xv, yv, k, prior, cfg, loss=spec["loss"], align=spec.get("align"), xt_pool=xt,
                    max_epochs=spec["max_epochs"], seed=spec["seed"], lr=spec["lr"], domain_clf=dom,
                    lam=spec.get("lambda"), log=log)
    rec = {"spec": spec, "n_features": len(feats), "n_classes": k, "n_train": int(xs.shape[0]),
           "n_val": int(xv.shape[0]), "n_da_pool": int(xt.shape[0]) if xt is not None else 0, "params": efficiency.n_params(model), "flops": fl["flops"],
           "fit": res.__dict__, "prior": prior.tolist(), "device": str(dev)}
    if spec["phase"] == "final":
        amp, eb = cfg["training"]["amp"], cfg["training"]["eval_batch_size"]
        val_logits = train.predict_logits(model, xv, eb, amp).cpu().numpy()
        thr = evaluate.val_threshold(src["val"].y, evaluate.softmax(val_logits.astype(np.float64))[:, 1]) if k == 2 else None
        rec["val_threshold"] = thr
        rec["tests"] = {}
        for ds, part in tests.items():
            logits = train.predict_logits(model, to(part.x), eb, amp).cpu().numpy()
            rec["tests"][ds] = {"in_domain": ds == spec["source"], **evaluate.score(part.y, logits, k, thr)}
            np.savez_compressed(rdir / f"pred_{ds}.npz", logits=logits.astype(np.float16), y=part.y.astype(np.int8))
        torch.save({kk: v.detach().cpu() for kk, v in model.state_dict().items()}, rdir / "model.pt")
        np.savez(rdir / "preprocessor.npz", mean=pre.mean, std=pre.std, features=np.array(feats))
        if dom is not None:
            torch.save({kk: v.detach().cpu() for kk, v in dom.state_dict().items()}, rdir / "domain_clf.pt")
    rec["wall_seconds"] = time.perf_counter() - t_all
    tmp = rdir / "result.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    tmp.replace(rdir / "result.json")
    log(f"  done {spec['id']}: {res.epochs_run} epochs, best val macro-F1 {res.best_val:.4f} "
        f"(bal-acc {res.best_val_balanced_acc:.4f}), {rec['wall_seconds']:.0f}s")


# --------------------------------------------------------------------------------------------- orchestration


def done(out: Path, rid: str) -> bool:
    return (out / "runs" / rid / "result.json").exists()


def import_previous(out: Path, ids: set[str]):
    """Copy completed runs of this grid (`ids`) from a previous version's output attached under /kaggle/input.
    Other attached outputs (e.g. week 1 attached to week 2) are not copied."""
    n = 0
    for res in INPUT.rglob("runs/*/result.json"):
        rid = res.parent.name
        if rid in ids and not done(out, rid):
            shutil.copytree(res.parent, out / "runs" / rid, dirs_exist_ok=True)
            n += 1
    if n:
        log(f"resumed {n} completed runs from a previous version's output")


def est_seconds(spec: dict, cfg: dict) -> float:
    """Rough cost for ordering and the budget check, from the pilot speeds (rows/s on a T4)."""
    rows = {"cic2017": 698_480, "cic2018": 866_426, "nf_unsw": 566_180, "nf_ton": 768_060, "nf_cic2018": 743_833}
    rate = {"transformer": 34_000, "mlp": 500_000, "cnn_lstm": 86_000}[spec["model"]]
    if spec["model"] == "transformer":
        ov = spec["overrides"]
        rate *= (64 / ov.get("d_model", 64)) ** 0.5 * (3 / ov.get("n_layers", 3))
    rate /= {None: 1.0, "mmd": 2.6, "coral": 2.0, "dann": 2.0}[spec.get("align")]   # pilot: DA time per epoch vs DG
                                                                                  # (DANN: assumed = CORAL)
    epochs = spec["max_epochs"] or 15
    return 60 + epochs * (rows[spec["source"]] / rate + 1.5)


def execute(specs: list[dict], out: Path, cfg: dict, budget_s: float) -> list[str]:
    """Run specs on all GPUs (one worker each), longest first; returns ids deferred by the budget or failed."""
    n_gpu = torch.cuda.device_count()
    workers = list(range(n_gpu)) if n_gpu else [None]
    queue = sorted((s for s in specs if not done(out, s["id"])), key=lambda s: -est_seconds(s, cfg))
    log(f"{len(queue)} runs to do ({len(specs) - len(queue)} already complete) on {len(workers)} worker(s)")
    running: dict = {}
    deferred, failed = [], []
    while queue or running:
        for w in workers:
            if w in running or not queue:
                continue
            spec = queue.pop(0)
            if time.time() - T0 + est_seconds(spec, cfg) > budget_s:
                deferred.append(spec["id"])
                continue
            sp = out / "specs" / f"{spec['id']}.json"
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(json.dumps(spec))
            env = dict(os.environ)
            if w is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(w)
            (out / "runs" / spec["id"]).mkdir(parents=True, exist_ok=True)
            logf = open(out / "runs" / spec["id"] / "log.txt", "w")
            running[w] = (subprocess.Popen([sys.executable, "-m", "nidsx.grid", "run", "--spec", str(sp), "--out", str(out)],
                                           env=env, stdout=logf, stderr=subprocess.STDOUT), spec, logf)
        for w, (p, spec, logf) in list(running.items()):
            if p.poll() is not None:
                logf.close()
                lines = (out / "runs" / spec["id"] / "log.txt").read_text().splitlines()
                if p.returncode != 0 or not done(out, spec["id"]):
                    failed.append(spec["id"])
                    log(f"FAILED {spec['id']} (exit {p.returncode}):\n" + "\n".join(lines[-25:]))
                else:
                    log(f"[gpu {w}] {lines[-1].split('] ', 1)[-1].strip() if lines else spec['id']}")
                del running[w]
        time.sleep(2)
    return deferred + failed


def _size_key(st: dict) -> str:
    return json.dumps(st["overrides"], sort_keys=True)


def select(cfg: dict, out: Path) -> dict:
    """Settings chosen by each tuning block's rule (source-val macro-F1 of the tuning runs only).

    best: per DG config, the setting with the highest val macro-F1.
    smallest_within_mean: ONE model size for all DG configs. Per config and size, the best learning rate is
    taken; each size is scored by the mean of those values over all configs; the size with the fewest
    FLOPs/flow (then params) among sizes within `tolerance` of the best mean is chosen. The learning rate is
    then chosen per config for that size (highest val; exact ties go to grid order).
    """
    g, sel = cfg["grid"], {"size_selection": {}}
    for block, t in g["tuning"].items():
        rows = {}
        for c in g["configs"]:
            rows[ckey(c)] = []
            for st in settings(t):
                rid = f"{block}__{t['model']}__{st['tag']}__{ckey(c)}__s{g['tuning_seed']}"
                r = json.loads((out / "runs" / rid / "result.json").read_text())
                rows[ckey(c)].append({**st, "setting": st["tag"], "size": _size_key(st), "val": r["fit"]["best_val"],
                                      "flops": r["flops"], "params": r["params"]})
        rule = t["select"]["rule"]
        if rule == "smallest_within_mean":
            sizes = list(dict.fromkeys(_size_key(st) for st in settings(t)))
            table = []
            for sz in sizes:
                per = {k: max(r["val"] for r in rs if r["size"] == sz) for k, rs in rows.items()}
                any_rows = [r for rs in rows.values() for r in rs if r["size"] == sz]
                table.append({"size": sz, "overrides": json.loads(sz), "mean_val": float(np.mean(list(per.values()))),
                              "per_config_val": per, "flops_mean": float(np.mean([r["flops"] for r in any_rows])),
                              "params_mean": float(np.mean([r["params"] for r in any_rows]))})
            best_mean = max(s["mean_val"] for s in table)
            cands = [s for s in table if s["mean_val"] >= best_mean - t["select"]["tolerance"]]
            size = min(cands, key=lambda s: (s["flops_mean"], s["params_mean"], -s["mean_val"]))
            for s in table:
                s["within_tolerance"] = s in cands
                s["selected"] = s is size
            sel["size_selection"][block] = {"rule": rule, "tolerance": t["select"]["tolerance"],
                                            "best_mean_val": best_mean, "selected": size["size"], "sizes": table}
        sel[block] = {}
        for c in g["configs"]:
            rs = rows[ckey(c)]
            best = max(r["val"] for r in rs)
            if rule == "smallest_within_mean":
                chosen = max((r for r in rs if r["size"] == size["size"]), key=lambda r: r["val"])
            elif rule == "best":
                chosen = max(rs, key=lambda r: (r["val"], -r["flops"]))
            else:
                raise ValueError(f"unknown selection rule {rule}")
            sel[block][ckey(c)] = {"setting": chosen["setting"], "overrides": chosen["overrides"], "lr": chosen["lr"],
                                   "val": chosen["val"], "best_val": best, "flops": chosen["flops"], "params": chosen["params"]}
    return sel


def run_efficiency(cfg: dict, out: Path):
    """Params, FLOPs, latency and memory for every model size tried (all H1/H2 sizes, CNN-LSTM)."""
    gpu = torch.device("cuda") if torch.cuda.is_available() else None
    sizes = [("transformer", st["overrides"]) for st in settings(cfg["grid"]["tuning"]["H1"])]
    sizes += [("mlp", st["overrides"]) for st in settings(cfg["grid"]["tuning"]["H2"])]
    sizes += [("cnn_lstm", {})]
    seen, res = set(), []
    for name, ov in sizes:
        key = (name, json.dumps(ov, sort_keys=True))
        if key in seen:             # learning rate is not a size
            continue
        seen.add(key)
        for nf, nc in cfg["efficiency"]["shapes"]:
            log(f"efficiency: {name} {ov} ({nf} features, {nc} classes)")
            torch.manual_seed(0)
            m = models.build(name, nf, nc, cfg, ov)
            res.append({"model": name, "overrides": ov, "n_features": nf, "n_classes": nc,
                        **efficiency.measure(m, nf, cfg, gpu, log=log)})
    (out / "efficiency.json").write_text(json.dumps(res, indent=1))


def run_all(out: Path):
    cfg = load_cfg()
    out.mkdir(parents=True, exist_ok=True)
    budget = cfg["grid"]["session_budget_hours"] * 3600
    log(f"grid: {torch.cuda.device_count()} GPU(s); budget {budget / 3600:.1f} h")
    import_previous(out, {s["id"] for s in tuning_specs(cfg)} | {
        f"{f['block']}__{f['model']}__{ckey(c)}__s{seed}" for f in cfg["grid"]["final"]
        for c in cfg["grid"]["configs"] for seed in cfg["grid"]["seeds"]})
    status = {"tuning": "incomplete", "final": "not started", "efficiency": "not started", "left": []}
    left = execute(tuning_specs(cfg), out, cfg, budget)
    if not left:
        status["tuning"] = "complete"
        selection = select(cfg, out)
        (out / "selection.json").write_text(json.dumps(selection, indent=1))
        left = execute(final_specs(cfg, selection), out, cfg, budget)
        status["final"] = "complete" if not left else "incomplete"
    status["left"] = left
    if not (out / "efficiency.json").exists() and time.time() - T0 < budget:
        sub = subprocess.run([sys.executable, "-m", "nidsx.grid", "efficiency", "--out", str(out)],
                             env=dict(os.environ, CUDA_VISIBLE_DEVICES="0") if torch.cuda.device_count() else None)
        status["efficiency"] = "complete" if sub.returncode == 0 else f"failed (exit {sub.returncode})"
    else:
        status["efficiency"] = "complete" if (out / "efficiency.json").exists() else "skipped (budget)"
    from .grid_report import write_report
    write_report(cfg, out, status, time.time() - T0)
    if left:
        log(f"{len(left)} runs not done in this session (deferred or failed); push a new version with this "
            f"output attached to resume")


def load_week1_selection(cfg: dict) -> tuple[dict, Path]:
    hits = sorted(INPUT.rglob("selection.json"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one week-1 selection.json under {INPUT}, found {[str(h) for h in hits]}")
    got = data.sha256_file(hits[0])
    if os.environ.get("NIDSX_SKIP_SHA") != "1" and got != cfg["grid"]["week2"]["selection_sha256"]:
        raise ValueError(f"{hits[0]}: sha256 {got} != expected {cfg['grid']['week2']['selection_sha256']}")
    return json.loads(hits[0].read_text()), hits[0]


def loss_rule(cfg: dict, out: Path) -> dict:
    """Pre-registered (docs/SPLIT_PLAN.md section 8): per model, the loss with the higher mean source-val
    macro-F1 over the 7 DG configs x seeds. Week-1 blocks come from the attached week-1 output."""
    g = cfg["grid"]
    vals: dict[str, list[float]] = {}
    paths = list(INPUT.rglob("runs/*/result.json")) + list((out / "runs").glob("*/result.json"))
    want = {b for pair in g["week2"]["loss_rule"].values() for b in pair}
    seen = set()
    for pth in paths:
        rid = pth.parent.name
        block = rid.split("__")[0]
        if block not in want or rid in seen or "__to_" in rid:
            continue
        r = json.loads(pth.read_text())
        if r["spec"]["phase"] != "final":
            continue
        seen.add(rid)
        vals.setdefault(block, []).append(r["fit"]["best_val"])
    n_exp = len(g["configs"]) * len(g["seeds"])
    res = {}
    for model, (ce, la) in g["week2"]["loss_rule"].items():
        n = {b: len(vals.get(b, [])) for b in (ce, la)}
        if any(v != n_exp for v in n.values()):
            res[model] = {"complete": False, "n_runs": n, "expected": n_exp}
            continue
        m = {b: float(np.mean(vals[b])) for b in (ce, la)}
        res[model] = {"complete": True, "mean_val_macro_f1": m, "n_runs": n,
                      "reported_loss": "ce" if m[ce] >= m[la] else "la", "reported_block": ce if m[ce] >= m[la] else la}
    return res


def run_week2(out: Path):
    cfg = load_cfg()
    out.mkdir(parents=True, exist_ok=True)
    budget = cfg["grid"]["session_budget_hours"] * 3600
    log(f"grid week 2: {torch.cuda.device_count()} GPU(s); budget {budget / 3600:.1f} h")
    selection, path = load_week1_selection(cfg)
    log(f"week-1 selection: {path} (sha256 checked)")
    (out / "selection_w1.json").write_text(json.dumps(selection, indent=1))
    specs = week2_specs(cfg, selection)
    import_previous(out, {s["id"] for s in specs})
    left = execute(specs, out, cfg, budget)
    rule = loss_rule(cfg, out)
    (out / "loss_rule.json").write_text(json.dumps(rule, indent=1))
    status = {"tuning": "n/a (week 1)", "final": "complete" if not left else "incomplete",
              "efficiency": "n/a (inference cost of T3/T4 = T1; training memory per run in section 3)", "left": left}
    from .grid_report import write_report
    write_report(cfg, out, status, time.time() - T0, title="Week-2 grid report (B1c, B2c, T3, T4)", loss_rule=rule)
    if left:
        log(f"{len(left)} runs not done in this session (deferred or failed); push a new version with this "
            f"output attached to resume")


def run_dann(out: Path):
    """T5 (section 10.8): the grid.dann DA blocks over the week-2 directions, week-1 selection; no loss rule."""
    cfg = load_cfg()
    out.mkdir(parents=True, exist_ok=True)
    budget = cfg["grid"]["session_budget_hours"] * 3600
    log(f"grid DANN: {torch.cuda.device_count()} GPU(s); budget {budget / 3600:.1f} h")
    selection, path = load_week1_selection(cfg)
    log(f"week-1 selection: {path} (sha256 checked)")
    (out / "selection_w1.json").write_text(json.dumps(selection, indent=1))
    specs = week2_specs(cfg, selection, dg=[], da=cfg["grid"]["dann"]["da"])
    import_previous(out, {s["id"] for s in specs})
    left = execute(specs, out, cfg, budget)
    status = {"tuning": "n/a (week 1)", "final": "complete" if not left else "incomplete",
              "efficiency": "n/a (inference cost of T5 = T1; training memory per run in section 3)", "left": left}
    from .grid_report import write_report
    write_report(cfg, out, status, time.time() - T0, title="DANN grid report (T5, SPLIT_PLAN section 10.8)")
    if left:
        log(f"{len(left)} runs not done in this session (deferred or failed); push a new version with this "
            f"output attached to resume")


def e2_specs(cfg: dict, selection: dict) -> list[dict]:
    """Section 11 E2: each grid.e2 DA block x lambda x week-2 direction x e2 seed; otherwise the T3/T4 specs."""
    e2 = cfg["e2"]
    specs = []
    for s in week2_specs(cfg, selection, dg=[], da=e2["da"]):
        if s["seed"] not in e2["seeds"]:
            continue
        for lam in e2["lambdas"]:
            specs.append({**s, "id": f"E2__{s['align']}__lam{lam:g}__{s['source']}__{s['task']}__to_{s['target']}__s{s['seed']}",
                          "block": f"E2_{s['block']}", "lambda": float(lam)})
    return specs


def run_e2(out: Path):
    """Section 11 E2: T3/T4 alignment-weight sensitivity; week-1 selection; resumable; own session budget."""
    cfg = load_cfg()
    out.mkdir(parents=True, exist_ok=True)
    budget = cfg["e2"]["session_budget_hours"] * 3600
    log(f"grid E2: {torch.cuda.device_count()} GPU(s); budget {budget / 3600:.1f} h")
    selection, path = load_week1_selection(cfg)
    log(f"week-1 selection: {path} (sha256 checked)")
    (out / "selection_w1.json").write_text(json.dumps(selection, indent=1))
    specs = e2_specs(cfg, selection)
    import_previous(out, {s["id"] for s in specs})
    left = execute(specs, out, cfg, budget)
    status = {"tuning": "n/a (week 1)", "final": "complete" if not left else "incomplete",
              "efficiency": "n/a (sensitivity runs)", "left": left}
    from .grid_report import write_report
    write_report(cfg, out, status, time.time() - T0, title="E2 lambda-sensitivity grid report (SPLIT_PLAN section 11)")
    if left:
        log(f"{len(left)} runs not done in this session (deferred or failed); push a new version with this "
            f"output attached to resume")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["all", "week2", "dann", "e2", "run", "efficiency"])
    ap.add_argument("--spec")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if a.cmd == "run":
        run_one(json.loads(Path(a.spec).read_text()), out)
    elif a.cmd == "efficiency":
        run_efficiency(load_cfg(), out)
    elif a.cmd == "week2":
        run_week2(out)
    elif a.cmd == "dann":
        run_dann(out)
    elif a.cmd == "e2":
        run_e2(out)
    else:
        run_all(out)


if __name__ == "__main__":
    main()
