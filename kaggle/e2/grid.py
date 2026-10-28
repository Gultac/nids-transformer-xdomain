"""E2 lambda-sensitivity kernel (GPU T4 x2; docs/SPLIT_PLAN.md section 11): unpacks the embedded nidsx package and config, then runs
`python -m nidsx.grid e2` (T3/T4 with lambda 0.1, 0.3, 3; seeds 0-2). Needs the week-1 output (nids-xdomain-grid-w1) attached for
selection.json. Outputs in /kaggle/working/grid/ (grid_report.txt, grid_summary.json,
selection_w1.json, runs/<id>/ with result.json, predictions and models). Run locally without the embedded copies, the package comes from src/ and the config
from configs/train.yaml."""
import os
import subprocess
import sys
from pathlib import Path

CONFIG_YAML = None  # @@EMBED_CONFIG@@ (replaced by scripts/build_kernel.py)
EMBEDDED_PACKAGE = None  # @@EMBED_PACKAGE@@ (replaced by scripts/build_kernel.py)

OUT = Path(os.environ.get("GRID_OUT", "/kaggle/working/grid"))
if EMBEDDED_PACKAGE is not None:
    root = Path("/tmp/nidsx_pkg")
    for rel, src in EMBEDDED_PACKAGE.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src)
    (root / "train.yaml").write_text(CONFIG_YAML)
    pkg_path, cfg_path = root, root / "train.yaml"
else:
    repo = Path(__file__).resolve().parents[2]
    pkg_path, cfg_path = repo / "src", Path(os.environ.get("NIDSX_CONFIG", repo / "configs" / "train.yaml"))
OUT.mkdir(parents=True, exist_ok=True)
if CONFIG_YAML is not None:
    (OUT / "train.yaml").write_text(CONFIG_YAML)
env = dict(os.environ, PYTHONPATH=str(pkg_path), NIDSX_CONFIG=str(cfg_path), PYTHONUNBUFFERED="1")
code = subprocess.call([sys.executable, "-m", "nidsx.grid", "e2", "--out", str(OUT)], env=env)
if code:
    sys.exit(code)
