"""Efficiency measurements (docs/SPLIT_PLAN.md section 9): parameters, FLOPs per flow, latency per 1,000
flows (one batch / sequential single flows), peak GPU memory for inference, saved model size."""
from __future__ import annotations

import copy
import io
import statistics
import time

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

from .models import SelfAttention


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def flops_per_flow(model: nn.Module, n_features: int) -> dict:
    """Forward FLOPs for one flow (multiply-add = 2). LSTM layers are added analytically:
    per step and layer 2 * 4 * (in * h + h * h) for the gate matmuls (elementwise ops ignored)."""
    m = copy.deepcopy(model).cpu().eval()
    SelfAttention.use_sdpa = False      # explicit matmuls, visible to the counter
    lstm_steps = []
    hooks = [mod.register_forward_hook(lambda mod, inp, out: lstm_steps.append((mod, inp[0].shape[1])))
             for mod in m.modules() if isinstance(mod, nn.LSTM)]
    try:
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            m(torch.zeros(1, n_features))
        counted = int(fc.get_total_flops())
    finally:
        SelfAttention.use_sdpa = True
        for h in hooks:
            h.remove()
    lstm = sum(2 * 4 * (mod.input_size * mod.hidden_size + mod.hidden_size ** 2) * steps * mod.num_layers
               for mod, steps in lstm_steps)
    # Newer torch versions count LSTM ops themselves; add the analytic term only when the counter does not.
    if lstm_steps and _counter_sees_lstm():
        lstm = 0
    return {"flops": counted + lstm, "counted": counted, "lstm_analytic": lstm}


def _counter_sees_lstm() -> bool:
    probe = nn.LSTM(4, 4, batch_first=True).eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        probe(torch.zeros(1, 3, 4))
    return fc.get_total_flops() > 0


def _time(fn, device, repeats: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


@torch.no_grad()
def latency_ms_per_1k(model: nn.Module, n_features: int, device: torch.device, cfg: dict, *, single: bool,
                      amp: bool = False) -> float:
    e = cfg["efficiency"]
    n = e["latency_flows"]
    m = copy.deepcopy(model).to(device).eval()
    x = torch.randn(n, n_features, device=device)
    ctx = lambda: torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp)  # noqa: E731

    if single:
        def fn():
            with ctx():
                for i in range(n):
                    m(x[i:i + 1])
        sec = _time(fn, device, e["single_repeats"], 1)
    else:
        def fn():
            with ctx():
                m(x)
        sec = _time(fn, device, e["repeats"], e["warmup"])
    return sec * 1000 * 1000 / n


@torch.no_grad()
def peak_inference_mem_mb(model: nn.Module, n_features: int, device: torch.device, batch: int) -> float:
    m = copy.deepcopy(model).to(device).eval()
    x = torch.randn(batch, n_features, device=device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    m(x)
    torch.cuda.synchronize(device)
    return torch.cuda.max_memory_allocated(device) / 2**20


def model_size_bytes(model: nn.Module) -> int:
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu().float() if v.is_floating_point() else v.cpu()
                for k, v in model.state_dict().items()}, buf)
    return buf.getbuffer().nbytes


def measure(model: nn.Module, n_features: int, cfg: dict, gpu: torch.device | None, log=print) -> dict:
    out = {"params": n_params(model), **flops_per_flow(model, n_features), "size_bytes": model_size_bytes(model)}
    cpu = torch.device("cpu")
    threads = torch.get_num_threads()
    for label, nt in (("cpu1", 1), ("cpu_all", threads)):
        torch.set_num_threads(nt)
        out[f"{label}_batch_ms"] = latency_ms_per_1k(model, n_features, cpu, cfg, single=False)
        out[f"{label}_single_ms"] = latency_ms_per_1k(model, n_features, cpu, cfg, single=True)
    torch.set_num_threads(threads)
    out["cpu_threads_all"] = threads
    if gpu is not None:
        for label, amp in (("gpu_fp32", False), ("gpu_amp", True)):
            out[f"{label}_batch_ms"] = latency_ms_per_1k(model, n_features, gpu, cfg, single=False, amp=amp)
            out[f"{label}_single_ms"] = latency_ms_per_1k(model, n_features, gpu, cfg, single=True, amp=amp)
        for b in cfg["efficiency"]["memory_batches"]:
            out[f"gpu_infer_mem_mb_b{b}"] = peak_inference_mem_mb(model, n_features, gpu, b)
    log("    " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v:,}" for k, v in out.items()))
    return out
