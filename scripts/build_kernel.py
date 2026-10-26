"""Build the pushable copy of a kernel: <kernel dir>/build/ with the config embedded in the script.

usage: python scripts/build_kernel.py <kernel dir> <config.yaml> [<package dir>]
The script must contain the line `CONFIG_YAML = None  # @@EMBED_CONFIG@@ ...`; it is replaced by the config text.
With a package dir (e.g. src/nidsx), the line `EMBEDDED_PACKAGE = None  # @@EMBED_PACKAGE@@ ...` is replaced by
{relative path: source} for every .py file in it, so the single-file kernel carries the package.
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
src = src.replace(marker, f"CONFIG_YAML = {text!r}  # embedded from {config}")
if len(sys.argv) > 3:
    pkg = Path(sys.argv[3])
    pmarker = "EMBEDDED_PACKAGE = None  # @@EMBED_PACKAGE@@ (replaced by scripts/build_kernel.py)"
    if src.count(pmarker) != 1:
        sys.exit(f"{kdir / meta['code_file']}: package marker not found exactly once")
    files = {str(Path(pkg.name) / f.relative_to(pkg)): f.read_text() for f in sorted(pkg.rglob("*.py"))
             if "__pycache__" not in f.parts}
    src = src.replace(pmarker, f"EMBEDDED_PACKAGE = {files!r}  # embedded from {pkg} ({len(files)} files)")
(build / meta["code_file"]).write_text(src)
shutil.copy(kdir / "kernel-metadata.json", build / "kernel-metadata.json")
print(f"built {build / meta['code_file']} with {config} embedded")
