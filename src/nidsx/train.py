"""Training (DG and DA) with early stopping on the source-val metric, batched inference and metrics.

All arrays live on the device for the whole run; batches are index slices of a per-epoch permutation.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .losses import ALIGN, LogitAdjustedCE, grad_reverse, grl_lambda


def sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def macro_f1(y: torch.Tensor, pred: torch.Tensor, n_classes: int) -> tuple[float, list[float]]:
    """Macro-F1 over classes present in y (absent classes would be undefined)."""
    cm = torch.bincount(y * n_classes + pred, minlength=n_classes * n_classes).view(n_classes, n_classes).double()
    tp, support, predicted = cm.diag(), cm.sum(1), cm.sum(0)
    f1 = torch.where(support + predicted > 0, 2 * tp / (support + predicted).clamp_min(1), torch.zeros_like(tp))
    present = support > 0
    return float(f1[present].mean()), [float(v) for v in f1]


def balanced_accuracy(y: torch.Tensor, pred: torch.Tensor, n_classes: int) -> float:
    """Mean per-class recall over classes present in y."""
    cm = torch.bincount(y * n_classes + pred, minlength=n_classes * n_classes).view(n_classes, n_classes).double()
    support = cm.sum(1)
    present = support > 0
    return float((cm.diag()[present] / support[present]).mean())


@torch.no_grad()
def predict_logits(model, x: torch.Tensor, batch: int, amp: bool) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, x.shape[0], batch):
        with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=amp and x.device.type == "cuda"):
            out.append(model(x[i:i + batch]).float())
    return torch.cat(out) if out else torch.empty(0)


@dataclass
class RunResult:
    epochs_run: int = 0
    best_epoch: int = 0
    best_val: float = float("nan")
    best_val_balanced_acc: float = float("nan")
    history: list = field(default_factory=list)       # per epoch: train loss, align loss, val metric, times
    train_seconds: float = 0.0
    peak_train_mem_mb: float = 0.0
    stopped: str = ""


def fit(model, xs, ys, xv, yv, n_classes: int, prior: np.ndarray, cfg: dict, *, loss: str, align: str | None = None,
        xt_pool: torch.Tensor | None = None, max_epochs: int | None = None, seed: int = 0, lr: float | None = None,
        domain_clf: torch.nn.Module | None = None, lam: float | None = None, log=print) -> RunResult:
    """align: None (DG), "mmd" / "coral" (loss weight lambda with linear warm-up), or "dann" (needs `domain_clf`:
    domain BCE through a gradient reversal layer with coefficient grl_lambda(p), p = step / (max_epochs x steps per
    epoch); the domain classifier is trained by the same optimizer and restored to its best-epoch state).
    `lam` overrides cfg da.lambda for MMD/CORAL (E2 sensitivity runs, SPLIT_PLAN section 11)."""
    tc, device = cfg["training"], xs.device
    amp = tc["amp"] and device.type == "cuda"
    tau = cfg["loss"]["logit_adjustment_tau"] if loss == "la" else 0.0
    crit = LogitAdjustedCE(prior, tau).to(device)
    dann = align == "dann"
    params = list(model.parameters()) + (list(domain_clf.parameters()) if dann else [])
    opt = torch.optim.AdamW(params, lr=lr or tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=tc["lr_factor"], patience=tc["lr_patience"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gen = torch.Generator(device=device).manual_seed(seed)
    bs, n = tc["batch_size"], xs.shape[0]
    da = align is not None
    if da:
        tbs, mult = cfg["da"]["target_batch_size"], cfg["da"]["mmd_bandwidth_multipliers"]
        if dann:
            dom = torch.cat([torch.zeros(bs, device=device), torch.ones(tbs, device=device)])
        else:
            align_fn, warm = ALIGN[align], cfg["da"]["warmup_epochs"]
            lam = cfg["da"]["lambda"] if lam is None else lam
    max_epochs = max_epochs or tc["max_epochs"]
    total_steps, step = max_epochs * math.ceil(n / bs), 0
    res, best_state, best_dom, bad = RunResult(), None, None, 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, max_epochs + 1):
        model.train()
        if dann:
            domain_clf.train()
        sync(device)
        t0 = time.perf_counter()
        perm = torch.randperm(n, device=device, generator=gen)
        tot, tot_al, tot_dacc, steps = 0.0, 0.0, 0.0, 0
        if not dann:
            w = lam * min(1.0, (epoch - 1) / warm) if da and warm > 0 else (lam if da else 0.0)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                if da:
                    tidx = torch.randint(0, xt_pool.shape[0], (tbs,), device=device, generator=gen)
                    emb = model.embed(torch.cat([xs[idx], xt_pool[tidx]]))
                    logits = model.head(emb[: idx.numel()])
                    with torch.autocast(device_type=device.type, enabled=False):   # alignment in FP32
                        if dann:
                            w = grl_lambda(step / total_steps, cfg["da"]["dann_gamma"])
                            dl = domain_clf(grad_reverse(emb.float(), w))
                            dy = dom[bs - idx.numel():]          # last batch: fewer source rows
                            la = F.binary_cross_entropy_with_logits(dl, dy)
                            tot_dacc += float(((dl.detach() > 0).float() == dy).float().mean())
                        else:
                            es, et = emb[: idx.numel()].float(), emb[idx.numel():].float()
                            la = align_fn(es, et, mult) if align == "mmd" else align_fn(es, et)
                    l = crit(logits, ys[idx]) + (la if dann else w * la)
                    tot_al += float(la.detach())
                else:
                    l = crit(model(xs[idx]), ys[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(l).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, tc["grad_clip"])
            scaler.step(opt)
            scaler.update()
            tot += float(l.detach())
            steps += 1
            step += 1
        sync(device)
        t_train = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = predict_logits(model, xv, tc["eval_batch_size"], amp).argmax(1)
        val, _ = macro_f1(yv, pred, n_classes)
        val_bacc = balanced_accuracy(yv, pred, n_classes)
        sync(device)
        t_val = time.perf_counter() - t1
        sched.step(val)
        res.history.append({"epoch": epoch, "loss": tot / steps, "align_loss": tot_al / steps if da else None,
                            "align_weight": w, "domain_acc": tot_dacc / steps if dann else None, "val_macro_f1": val, "val_balanced_acc": val_bacc, "train_s": t_train, "val_s": t_val,
                            "lr": opt.param_groups[0]["lr"]})
        res.train_seconds += t_train + t_val
        log(f"    epoch {epoch:>2}: loss {tot / steps:.4f}" + (f" align {tot_al / steps:.4f} (w {w:.2f})" if da else "")
            + (f" dom-acc {tot_dacc / steps:.3f}" if dann else "")
            + f" | val macro-F1 {val:.4f} bal-acc {val_bacc:.4f} | train {t_train:.1f}s val {t_val:.1f}s")
        res.epochs_run = epoch
        if val > res.best_val or np.isnan(res.best_val):
            res.best_val, res.best_epoch, bad = val, epoch, 0
            res.best_val_balanced_acc = val_bacc
            best_state = copy.deepcopy(model.state_dict())
            if dann:
                best_dom = copy.deepcopy(domain_clf.state_dict())
        else:
            bad += 1
            if bad >= tc["patience"]:
                res.stopped = f"early stop (no improvement for {bad} epochs)"
                break
    else:
        res.stopped = f"max epochs ({max_epochs})"
    if best_state is not None:
        model.load_state_dict(best_state)
    if best_dom is not None:
        domain_clf.load_state_dict(best_dom)
    if device.type == "cuda":
        res.peak_train_mem_mb = torch.cuda.max_memory_allocated(device) / 2**20
    return res
