"""Build the pushable copy of a kernel: <kernel dir>/build/ with the config embedded in the script.

usage: python scripts/build_kernel.py kaggle/clean configs/harmonization.yaml
The script must contain the line `CONFIG_YAML = None  # @@EMBED_CONFIG@@`; it is replaced by the config text.
"""
import json
import shutil
import sys
from pathlib import Path

kdir, config = Path(sys.argv[1]), Path(sys.argv[2])
meta = json.loads((kdir / "kernel-metadata.json").read_text())
src = (kdir / meta["code_file"]).read_text()
marker = "CONFIG_YAML = None  # @@EMBED_CONFIG@@ (replaced by scripts/build_kernel.py)"
if src.count(marker) != 1:
    sys.exit(f"{kdir / meta['code_file']}: embed marker not found exactly once")
build = kdir / "build"
if build.exists():
    shutil.rmtree(build)
build.mkdir()
text = config.read_text()
(build / meta["code_file"]).write_text(src.replace(marker, f"CONFIG_YAML = {text!r}  # embedded from {config}"))
shutil.copy(kdir / "kernel-metadata.json", build / "kernel-metadata.json")
print(f"built {build / meta['code_file']} with {config} embedded")
