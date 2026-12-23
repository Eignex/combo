#!/usr/bin/env bash
# Package the pinned Linux x86-64 interpreter and wheels once, during lab preparation.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cd "$stage"
cp "$root/build/vizier/uv.zip" .
echo "fa8d26e08e34c29c0c4e820cf3181757086d547240b4f4d31ff1d8bd810ca946  uv.zip" | sha256sum --check
jar xf uv.zip uv-0.13.5.data/scripts/uv
uv=$stage/uv-0.13.5.data/scripts/uv
chmod +x "$uv"
"$uv" python install --no-bin --install-dir "$stage/runtime" 3.11.17
python=runtime/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11
"$uv" pip install --python "$python" --target packages --only-binary :all: --no-deps -r "$root/search/vizier-linux.lock"
cp "$root/search/"{categorical,vizier_loop,yahpo}.py .
PYTHONPATH=$stage/packages "$python" -B categorical.py --help >/dev/null
mkdir -p "$root/build/vizier"
# uv embeds the temporary install path into sysconfig and a convenience symlink.
# Resolve prefixes at import time after extraction and pack just the versioned interpreter.
"$python" -B - <<'PYTHON'
from pathlib import Path
import sys
config, = (Path(sys.prefix) / "lib/python3.11").glob("_sysconfigdata_*.py")
source = config.read_text().replace(sys.prefix, "@PREFIX@")
config.write_text(source + """
import sys
for key, value in build_time_vars.items():
    if isinstance(value, str):
        build_time_vars[key] = value.replace("@PREFIX@", sys.prefix)
""")
PYTHON
# Two Git revisions must package identical inputs. Exclude generated entry points
# with staging-directory shebangs and the wheel manifests that hash those scripts.
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner --hard-dereference \
    --exclude='packages/bin' --exclude='*.dist-info/RECORD' --exclude='__pycache__' \
    -cf - runtime/cpython-3.11.17-linux-x86_64-gnu packages categorical.py vizier_loop.py yahpo.py | gzip -n -1 > "$root/build/vizier/runtime.tar.gz"
