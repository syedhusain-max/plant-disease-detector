"""Build the "is this a leaf it knows?" check used by the in-browser app.

For each class, average the feature vectors of training photos, separately for studio photos
(PlantVillage) and real field photos (PlantDoc). The app compares a new photo's feature vector
with these averages (cosine similarity) and declines to answer when none is close enough.
Only training photos are used for the averages; choose the cut-off on validation photos.

Writes centroids.bin: float32, one unit-length row of 1,280 numbers per average.

Usage (needs: pip install onnxruntime pillow numpy):
    python tools/build_leaf_check.py web/model.onnx outputs/labels.json \
        --studio data/PlantVillage/raw/color --studio-per-class 25 \
        --field-split outputs/field_split.json --field-root data/PlantDoc-Dataset \
        --out web/centroids.bin
"""

import argparse
import ast
import json
import random
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = Path(__file__).resolve().parent


def field_map():
    """Read FIELD_MAP from src/train.py so the class mapping can't drift."""
    tree = ast.parse((HERE.parent / "src" / "train.py").read_text())
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", "") == "FIELD_MAP"
        ):
            return ast.literal_eval(node.value)
    raise SystemExit("FIELD_MAP not found in src/train.py")


def features(sess, path):
    # Same preparation as the app: Pillow bilinear resize to 224 x 224, raw 0-255 pixels.
    img = Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR)
    _, f = sess.run(None, {"image": np.asarray(img, dtype="float32")[None]})
    return f[0] / np.linalg.norm(f[0])


def averages(sess, items, n_classes):
    by_class = {}
    for path, label in items:
        by_class.setdefault(label, []).append(features(sess, path))
    rows = []
    for label in range(n_classes):
        if label in by_class:
            m = np.mean(by_class[label], axis=0)
            rows.append(m / np.linalg.norm(m))
    return rows


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("model")
    ap.add_argument("labels")
    ap.add_argument(
        "--studio",
        required=True,
        help="PlantVillage folder with one sub-folder per class",
    )
    ap.add_argument("--studio-per-class", type=int, default=25)
    ap.add_argument(
        "--studio-files",
        default=None,
        help="optional text file listing the studio photos to use (paths relative to --studio's parent)",
    )
    ap.add_argument(
        "--field-split", default=None, help="field_split.json written by src/train.py"
    )
    ap.add_argument(
        "--field-root",
        default=None,
        help="local PlantDoc folder (replaces the Colab path)",
    )
    ap.add_argument("--out", default="centroids.bin")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    labels = json.loads(Path(args.labels).read_text())
    sess = ort.InferenceSession(args.model)

    if args.studio_files:
        base = Path(args.studio).parents[1]
        paths = [
            base / line.strip()
            for line in Path(args.studio_files).read_text().splitlines()
            if line.strip()
        ]
        studio = [(str(p), labels.index(p.parent.name)) for p in paths]
    else:
        rng = random.Random(args.seed)
        studio = []
        for i, name in enumerate(labels):
            files = sorted((Path(args.studio) / name).iterdir())
            rng.shuffle(files)
            studio += [(str(p), i) for p in files[: args.studio_per_class]]
    rows = averages(sess, studio, len(labels))

    if args.field_split:
        fmap = field_map()
        split = json.loads(Path(args.field_split).read_text())
        fix = lambda p: (
            str(Path(args.field_root) / p.split("PlantDoc-Dataset/", 1)[1])
            if args.field_root
            else p
        )
        field = [
            (fix(p), labels.index(fmap[Path(p).parent.name])) for p in split["train"]
        ]
        rows += averages(sess, field, len(labels))

    np.asarray(rows, dtype="<f4").tofile(args.out)
    print(f"wrote {args.out}: {len(rows)} averages x 1,280")


if __name__ == "__main__":
    main()
