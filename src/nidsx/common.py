"""Helpers shared by the kernels that must not import torch (the CPU tree kernels: on macOS, torch and XGBoost
bundle conflicting OpenMP runtimes)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import yaml

T0 = time.time()
INPUT = Path(os.environ.get("NIDSX_INPUT", "/kaggle/input"))


def log(msg):
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


def load_cfg() -> dict:
    cfg = yaml.safe_load(Path(os.environ["NIDSX_CONFIG"]).read_text())
    if os.environ.get("NIDSX_SMOKE") == "1":
        g = cfg["grid"]
        g["seeds"] = g["seeds"][:2]
        g["tuning_max_epochs"] = 2
        cfg["training"]["max_epochs"] = 2
        cfg["efficiency"].update(repeats=2, single_repeats=1, warmup=1, latency_flows=20)
        if "posthoc" in cfg:
            cfg["posthoc"].update(samples=8, rows=200, background=50,
                                  eg_batch={"transformer": 512, "mlp": 512, "cnn_lstm": 64})   # many chunks
            cfg["posthoc"]["recheck"] = {"seeds": [0], "samples": 32}
    return cfg


def ckey(c: dict) -> str:
    return f"{c['source']}__{c['task']}"
