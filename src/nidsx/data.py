"""Loading the cleaned datasets with their split assignments, and source-fitted preprocessing.

Inputs are the kernel outputs of nids-xdomain-clean (`clean/<ds>.parquet`) and nids-xdomain-splits
(`splits/<ds>.parquet`), both checked against the SHA-256 values in configs/train.yaml.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

INPUT = Path(os.environ.get("NIDSX_INPUT", "/kaggle/input"))
NON_FEATURES = {"label", "attack", "family"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def find(kind: str, ds: str) -> Path:
    """kind = 'clean' or 'splits': the kernel writes to /kaggle/working/<kind>/<ds>.parquet."""
    hits = sorted(p for p in INPUT.rglob(f"{ds}.parquet") if p.parent.name == kind)
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one {kind}/{ds}.parquet under {INPUT}, found {[str(h) for h in hits]}")
    return hits[0]


_VERIFIED: set[Path] = set()


def verified(kind: str, ds: str, expected: str) -> Path:
    path = find(kind, ds)
    if path not in _VERIFIED:
        got = sha256_file(path)
        if os.environ.get("NIDSX_SKIP_SHA") != "1" and got != expected:
            raise ValueError(f"{path}: sha256 {got} != expected {expected}")
        _VERIFIED.add(path)
    return path


def feature_columns(path: Path) -> list[str]:
    names = pl.scan_parquet(path).collect_schema().names()
    return [c for c in names if c not in NON_FEATURES and not c.startswith("meta_")]


@dataclass
class Part:
    x: np.ndarray          # float32 (n, F), raw features
    y: np.ndarray | None   # int64 class index (None for the label-agnostic DA pool)
    n: int


def load_parts(cfg: dict, ds: str, task: str, parts: tuple[str, ...]) -> tuple[dict[str, Part], list[str]]:
    """Rows of `ds` for the requested parts: train / val / test (the *_used samples) and da_pool."""
    spec = cfg["inputs"]["datasets"][ds]
    clean = verified("clean", ds, spec["clean_sha256"])
    split = verified("splits", ds, spec["split_sha256"])
    feats = feature_columns(clean)
    tgt = cfg["targets"][task]
    df = pl.read_parquet(clean, columns=feats + [tgt["column"]]).with_row_index("row")
    sp = pl.read_parquet(split)
    if sp.height != df.height or not (sp["row"] == df["row"].cast(pl.UInt32)).all():
        raise ValueError(f"{ds}: split file is not row-aligned with the cleaned file")
    df = pl.concat([df, sp.drop("row")], how="horizontal")
    classes = tgt["classes"]
    index = {str(c): i for i, c in enumerate(classes)}
    out = {}
    for part in parts:
        flag = "in_da_pool" if part == "da_pool" else f"in_{part}_used"
        sub = df.filter(pl.col(flag))
        if part != "da_pool":
            sub = sub.filter(~pl.col(tgt["column"]).cast(pl.String).is_in([str(v) for v in tgt.get("drop", [])]))
            yv = sub[tgt["column"]].cast(pl.String).to_list()
            unknown = sorted(set(yv) - set(index))
            if unknown:
                raise ValueError(f"{ds}/{task}: target values not in the class list: {unknown}")
            y = np.fromiter((index[v] for v in yv), dtype=np.int64, count=len(yv))
        else:
            y = None
        x = sub.select(feats).to_numpy().astype(np.float32, copy=False)
        if os.environ.get("NIDSX_SMOKE_ROWS"):          # local smoke tests only: keep the first k rows
            k = int(os.environ["NIDSX_SMOKE_ROWS"])
            x, y = x[:k], (y[:k] if y is not None else None)
        out[part] = Part(x=x, y=y, n=len(x))
    return out, feats


class Preprocessor:
    """Signed log1p + standardisation, fitted on the source train sample only."""

    def __init__(self, cfg: dict):
        self.log = cfg["preprocessing"]["signed_log1p"]
        self.floor = cfg["preprocessing"]["std_floor"]

    def _tf(self, x: np.ndarray) -> np.ndarray:
        return np.sign(x) * np.log1p(np.abs(x)) if self.log else x

    def fit(self, x: np.ndarray) -> "Preprocessor":
        z = self._tf(x.astype(np.float64))
        self.mean = z.mean(axis=0)
        std = z.std(axis=0)
        self.std = np.where(std < self.floor, 1.0, std)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((self._tf(x.astype(np.float64)) - self.mean) / self.std).astype(np.float32)


def class_prior(y: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    if (counts == 0).any():
        # A class absent from the source sample would get log(0); give it one pseudo-count.
        counts = counts + (counts == 0)
    return counts / counts.sum()
