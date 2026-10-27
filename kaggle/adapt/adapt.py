"""Target-statistics standardization kernel (GPU): unpacks the embedded nidsx package and config, then runs
`python -m nidsx.adapt` (docs/SPLIT_PLAN.md section 10.5). Needs clean, splits and both grid outputs attached
(saved models and preprocessing statistics). Outputs in /kaggle/working/adapt/ (adapt_report.txt,
adapt_summary.json). Run locally without the embedded copies, the package comes from src/ and the config
from configs/train.yaml."""
import os
import subprocess
import sys
from pathlib import Path

CONFIG_YAML = None  # @@EMBED_CONFIG@@ (replaced by scripts/build_kernel.py)
EMBEDDED_PACKAGE = None  # @@EMBED_PACKAGE@@ (replaced by scripts/build_kernel.py)

OUT = Path(os.environ.get("ADAPT_OUT", "/kaggle/working/adapt"))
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
code = subprocess.call([sys.executable, "-m", "nidsx.adapt", "--out", str(OUT)], env=env)
if code:
    sys.exit(code)
