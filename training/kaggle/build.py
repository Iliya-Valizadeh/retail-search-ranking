"""Pack the training files into one script, because a Kaggle script notebook is one file.

Run: python training/kaggle/build.py practice   then   kaggle kernels push -p training/kaggle/practice
"""

from __future__ import annotations

import base64
import json
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FILES = ["src/rank.py", "src/fresh_check.py", *(f"training/{p.name}" for p in sorted((ROOT / "training").glob("*.py"))),
         "training/splits.csv"]
HEAD = '''import base64, os, subprocess, sys, zlib
from pathlib import Path
FILES = {files}
root = Path("/kaggle/working/repo")
for name, text in FILES.items():
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(zlib.decompress(base64.b64decode(text)))
data = Path("/kaggle/tmp/esci"); data.mkdir(parents=True, exist_ok=True)
base = "https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/shopping_queries_dataset_"
for part in ("examples", "products"):
    subprocess.run(["curl", "-sSL", "--retry", "5", "-o", str(data / f"esci_{{part}}.parquet"), f"{{base}}{{part}}.parquet"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bm25s"], check=True)
os.environ.update(ESCI_DATA=str(data), RUN_OUT="/kaggle/working/out", PYTHONPATH=str(root / "training"))
subprocess.run([sys.executable, "{main}"], cwd=root / "training", check=True)
'''


def main(name: str) -> None:
    packed = {f: base64.b64encode(zlib.compress((ROOT / f).read_bytes(), 9)).decode() for f in FILES}
    out = HERE / name
    out.mkdir(exist_ok=True)
    (out / "run.py").write_text(HEAD.format(files=json.dumps(packed), main=f"{name}.py"), encoding="utf-8")
    meta = {"id": f"iliyavalizadeh/search-ranking-{name}", "title": f"Search ranking {name}", "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": "true", "enable_gpu": "true",
            "enable_internet": "true", "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
            "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
