"""Pack the training files into one script, because a Kaggle script notebook is one file.

Run: python training/kaggle/build.py practice   then   kaggle kernels push -p training/kaggle/practice
"""

from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FILES = [
    "src/rank.py",
    "src/fresh_check.py",
    "service/engine.py",
    "service/watch.py",
    *(f"training/{p.name}" for p in sorted((ROOT / "training").glob("*.py"))),
    "training/splits.csv",
    "training/home_searches.txt",
]
HEAD = """import base64, os, subprocess, sys, zlib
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
    to = data / f"esci_{{part}}.parquet"
    subprocess.run(["curl", "-sSL", "--retry", "5", "-o", str(to), f"{{base}}{{part}}.parquet"], check=True)
need = ["bm25s", "rank-bm25", "lightgbm", "onnx", "onnxruntime"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
out = Path("/kaggle/working/out"); out.mkdir(exist_ok=True)
# Results of earlier runs are attached as input. Link them in, so this run can read them
for old in Path("/kaggle/input").rglob("out/*"):
    if old.parent.name == "out" and not (out / old.name).exists():
        (out / old.name).symlink_to(old)
os.environ.update(ESCI_DATA=str(data), RUN_OUT="/kaggle/working/out", PYTHONPATH=str(root / "training"))
done = subprocess.run([sys.executable, *{main}], cwd=root / "training")
for link in out.iterdir():
    if link.is_symlink():
        link.unlink()
sys.exit(done.returncode)
"""


def main(name: str, sources: list[str], extra: list[str]) -> None:
    packed = {f: base64.b64encode(zlib.compress((ROOT / f).read_bytes(), 9)).decode() for f in FILES}
    out = HERE / name
    out.mkdir(exist_ok=True)
    (out / "run.py").write_text(
        HEAD.format(files=json.dumps(packed), main=json.dumps([f"{name}.py", *extra])), encoding="utf-8"
    )
    meta = {
        "id": f"iliyavalizadeh/search-ranking-{name}",
        "title": f"Search ranking {name}",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [f"iliyavalizadeh/search-ranking-{s}" for s in sources],
        "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--after", nargs="*", default=[], help="earlier runs whose results this one needs")
    known, rest = a.parse_known_args()
    main(known.name, known.after, rest)
