"""Train a plant-leaf disease classifier with transfer learning (MobileNetV2).

Expects a folder of images with one sub-folder per class, e.g. the PlantVillage
"raw/color" folder:

    data_dir/
        Apple___Apple_scab/      *.jpg
        Apple___healthy/         *.jpg
        ...

Optionally (--field-dir) it also trains on real field photos from the PlantDoc
dataset, mapped onto the same classes. PlantDoc's own test folder is never used for
training: it measures how well the model handles real-world photos.

Writes the trained model, labels, metrics and charts to --out-dir, and (if
--app-dir is given) copies what the demo needs into that folder.

Example:
    python src/train.py --data-dir data/PlantVillage/raw/color --out-dir outputs --app-dir app
    python src/train.py --data-dir data/PlantVillage/raw/color --field-dir data/PlantDoc-Dataset ...
"""

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras import layers
from sklearn.metrics import classification_report, confusion_matrix

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# PlantDoc folder name -> PlantVillage class name (same disease, same crop).
FIELD_MAP = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}


# ----------------------------------------------------------------------------- data
def split_files(data_dir, val_frac, test_frac, seed, max_per_class=None):
    """Split every class's files into train / val / test (stratified, reproducible)."""
    data_dir = Path(data_dir)
    classes = sorted(d.name for d in data_dir.iterdir() if d.is_dir())
    if len(classes) < 2:
        raise SystemExit(
            f"Need at least 2 class folders in {data_dir}, found {len(classes)}."
        )

    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for idx, name in enumerate(classes):
        files = sorted(
            p for p in (data_dir / name).iterdir() if p.suffix.lower() in IMG_EXTS
        )
        rng.shuffle(files)
        if max_per_class:
            files = files[:max_per_class]
        if len(files) < 3:
            raise SystemExit(
                f"Class '{name}' has only {len(files)} images; need at least 3."
            )
        n_test = max(1, int(len(files) * test_frac))
        n_val = max(1, int(len(files) * val_frac))
        splits["test"] += [(str(f), idx) for f in files[:n_test]]
        splits["val"] += [(str(f), idx) for f in files[n_test : n_test + n_val]]
        splits["train"] += [(str(f), idx) for f in files[n_test + n_val :]]
    return classes, splits


def _dhash(path):
    """Tiny perceptual fingerprint: equal for a photo and its resized/re-saved copies."""
    from PIL import Image

    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def load_field(field_dir, classes, val_frac, seed, max_per_class=None):
    """PlantDoc field photos mapped onto our classes.

    train/ is split into train + val; test/ is kept apart for the field test.
    Training photos that are copies of a test photo are dropped, so the
    field test stays honest.
    """
    field_dir = Path(field_dir)
    index = {c: i for i, c in enumerate(classes)}

    def items(split):
        out = []
        for folder in sorted(d for d in (field_dir / split).iterdir() if d.is_dir()):
            if folder.name not in FIELD_MAP:
                print(f"field: skipping unknown folder '{folder.name}'")
                continue
            label = index[FIELD_MAP[folder.name]]
            out += [
                (str(p), label)
                for p in sorted(folder.iterdir())
                if p.suffix.lower() in IMG_EXTS
            ]
        return out

    test = items("test")
    test_hashes = np.array([_dhash(p) for p, _ in test])
    train_all, dropped = [], []
    for p, label in items("train"):
        if (test_hashes != _dhash(p)).sum(axis=1).min() <= 4:
            dropped.append(p)
        else:
            train_all.append((p, label))

    rng = random.Random(seed)
    by_class = {}
    for p, label in train_all:
        by_class.setdefault(label, []).append((p, label))
    train, val = [], []
    for label in sorted(by_class):
        group = by_class[label]
        rng.shuffle(group)
        if max_per_class:
            group = group[:max_per_class]
        n_val = max(1, int(len(group) * val_frac)) if len(group) > 2 else 0
        val += group[:n_val]
        train += group[n_val:]
    return train, val, test, dropped


def make_dataset(items, img_size, batch_size, shuffle, seed):
    paths = [p for p, _ in items]
    labels = [label for _, label in items]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)

    def load(path, label):
        img = tf.io.decode_image(
            tf.io.read_file(path), channels=3, expand_animations=False
        )
        img = tf.image.resize(img, (img_size, img_size))  # float32, 0..255
        return img, label

    return (
        ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


# ---------------------------------------------------------------------------- model
def build_model(n_classes, img_size, weights):
    """MobileNetV2 backbone + small head. Takes raw 0-255 RGB pixels."""
    base = keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3), include_top=False, weights=weights
    )
    base.trainable = False

    inputs = keras.Input(shape=(img_size, img_size, 3), name="image")
    x = layers.RandomFlip("horizontal")(inputs)  # augmentation: only active in training
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.RandomBrightness(0.2)(x)  # field photos: uneven light
    x = layers.RandomContrast(0.2)(x)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(x)  # MobileNetV2 expects -1..1
    x = base(x, training=False)  # keep BatchNorm in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="probabilities")(x)
    return keras.Model(inputs, outputs, name="plant_disease_mobilenetv2"), base


def compile_model(model, lr):
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


# -------------------------------------------------------------------------- reports
def plot_history(histories, path):
    acc, val_acc, loss, val_loss = [], [], [], []
    for h in histories:
        acc += h.history["accuracy"]
        val_acc += h.history["val_accuracy"]
        loss += h.history["loss"]
        val_loss += h.history["val_loss"]
    epochs = range(1, len(acc) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, acc, label="train")
    axes[0].plot(epochs, val_acc, label="validation")
    axes[0].set_title("Accuracy")
    axes[1].plot(epochs, loss, label="train")
    axes[1].plot(epochs, val_loss, label="validation")
    axes[1].set_title("Loss")
    if len(histories) > 1:
        boundary = len(histories[0].history["accuracy"]) + 0.5
        for ax in axes:
            ax.axvline(boundary, color="grey", linestyle="--", linewidth=1)
            ax.text(
                boundary,
                ax.get_ylim()[1],
                " fine-tuning",
                va="top",
                fontsize=8,
                color="grey",
            )
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion(cm, classes, path):
    n = len(classes)
    size = max(6, n * 0.32)
    fig, ax = plt.subplots(figsize=(size, size))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)
    short = [c.replace("___", ": ").replace("_", " ") for c in classes]
    ax.set_xticks(range(n), short, rotation=90, fontsize=7)
    ax.set_yticks(range(n), short, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (row-normalised, test set)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def time_inference(model, img_size, runs=20):
    """Average single-image prediction time in milliseconds on this machine."""
    x = np.random.randint(0, 255, (1, img_size, img_size, 3)).astype("float32")
    model.predict(x, verbose=0)  # warm-up
    start = time.perf_counter()
    for _ in range(runs):
        model.predict(x, verbose=0)
    return (time.perf_counter() - start) / runs * 1000


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--data-dir", required=True, help="Folder with one sub-folder per class"
    )
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument(
        "--app-dir", default=None, help="If set, copy model + labels + examples here"
    )
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument(
        "--epochs", type=int, default=5, help="Epochs with the backbone frozen"
    )
    ap.add_argument(
        "--fine-tune-epochs",
        type=int,
        default=3,
        help="Epochs with top layers unfrozen (0 = skip)",
    )
    ap.add_argument(
        "--fine-tune-layers",
        type=int,
        default=30,
        help="How many top backbone layers to unfreeze",
    )
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Cap images per class (quick runs)",
    )
    ap.add_argument(
        "--weights",
        default="imagenet",
        help="'imagenet' (normal) or 'none' (offline testing)",
    )
    ap.add_argument(
        "--field-dir",
        default=None,
        help="PlantDoc folder (with train/ and test/) to add real field photos",
    )
    ap.add_argument(
        "--field-repeat",
        type=int,
        default=6,
        help="Show each field training photo this many times per epoch",
    )
    ap.add_argument("--field-val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    weights = None if args.weights.lower() == "none" else args.weights

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    classes, splits = split_files(
        args.data_dir, args.val_frac, args.test_frac, args.seed, args.max_per_class
    )
    print(
        f"{len(classes)} classes | train {len(splits['train'])} | val {len(splits['val'])} | test {len(splits['test'])}"
    )

    field = None
    if args.field_dir:
        f_train, f_val, f_test, f_dropped = load_field(
            args.field_dir, classes, args.field_val_frac, args.seed, args.max_per_class
        )
        field = {"train": f_train, "val": f_val, "test": f_test, "dropped": f_dropped}
        print(
            f"field photos | train {len(f_train)} (x{args.field_repeat}) | val {len(f_val)} | "
            f"test {len(f_test)} | dropped {len(f_dropped)} copies of test photos"
        )
        (out / "field_split.json").write_text(
            json.dumps(
                {k: [p for p, _ in v] if k != "dropped" else v for k, v in field.items()},
                indent=1,
            )
        )

    train_items = splits["train"] + (field["train"] * args.field_repeat if field else [])
    val_items = splits["val"] + (field["val"] if field else [])
    train_ds = make_dataset(train_items, args.img_size, args.batch_size, True, args.seed)
    val_ds = make_dataset(val_items, args.img_size, args.batch_size, False, args.seed)
    test_ds = make_dataset(
        splits["test"], args.img_size, args.batch_size, False, args.seed
    )

    model, base = build_model(len(classes), args.img_size, weights)
    early = keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=2, restore_best_weights=True
    )

    # Stage 1: train only the new head.
    compile_model(model, 1e-3)
    t0 = time.time()
    histories = [
        model.fit(
            train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=[early]
        )
    ]

    # Stage 2: fine-tune the top of the backbone with a small learning rate.
    if args.fine_tune_epochs > 0:
        base.trainable = True
        for layer in base.layers[: -args.fine_tune_layers]:
            layer.trainable = False
        compile_model(model, 1e-5)
        histories.append(
            model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=args.fine_tune_epochs,
                callbacks=[early],
            )
        )
    train_minutes = (time.time() - t0) / 60

    # Evaluate on the held-out test set (never seen during training).
    y_true = np.array([label for _, label in splits["test"]])
    y_prob = model.predict(test_ds, verbose=0)
    y_pred = y_prob.argmax(axis=1)
    top3 = np.mean([t in np.argsort(p)[-3:] for t, p in zip(y_true, y_prob)])
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))

    field_metrics = {}
    if field:
        f_true = np.array([label for _, label in field["test"]])
        f_prob = model.predict(
            make_dataset(field["test"], args.img_size, args.batch_size, False, args.seed),
            verbose=0,
        )
        field_metrics = {
            "field_test_accuracy": float(np.mean(f_prob.argmax(axis=1) == f_true)),
            "field_test_top3_accuracy": float(
                np.mean([t in np.argsort(p)[-3:] for t, p in zip(f_true, f_prob)])
            ),
            "field_images": {
                "train": len(field["train"]),
                "train_repeat": args.field_repeat,
                "val": len(field["val"]),
                "test": len(field["test"]),
                "dropped_duplicates_of_test": len(field["dropped"]),
            },
        }

    model_path = out / "model.keras"
    model.save(model_path)
    (out / "labels.json").write_text(json.dumps(classes, indent=2))

    metrics = {
        "test_accuracy": float(report["accuracy"]),
        "test_top3_accuracy": float(top3),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "num_classes": len(classes),
        "num_images": {k: len(v) for k, v in splits.items()},
        **field_metrics,
        "epochs_run": sum(len(h.history["accuracy"]) for h in histories),
        "train_minutes": round(train_minutes, 1),
        "inference_ms_per_image": round(time_inference(model, args.img_size), 1),
        "model_size_mb": round(model_path.stat().st_size / 1e6, 1),
        "img_size": args.img_size,
        "backbone": "MobileNetV2",
        "pretrained_weights": args.weights,
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
        "per_class": {
            c: {k: round(float(v), 4) for k, v in report[c].items()} for c in classes
        },
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_history(histories, out / "training_curves.png")
    plot_confusion(cm, classes, out / "confusion_matrix.png")

    # A ready-to-paste results table for the README.
    worst = sorted(classes, key=lambda c: report[c]["f1-score"])[:3]
    (out / "RESULTS.md").write_text(
        "| Metric | Value |\n|---|---|\n"
        f"| Test accuracy | {metrics['test_accuracy']:.2%} |\n"
        f"| Top-3 accuracy | {metrics['test_top3_accuracy']:.2%} |\n"
        f"| Macro F1 | {metrics['macro_f1']:.3f} |\n"
        f"| Classes | {metrics['num_classes']} |\n"
        f"| Test images | {metrics['num_images']['test']:,} |\n"
        + (
            f"| Field photos accuracy (PlantDoc test) | {metrics['field_test_accuracy']:.2%} |\n"
            f"| Field photos top-3 accuracy | {metrics['field_test_top3_accuracy']:.2%} |\n"
            f"| Field test photos | {metrics['field_images']['test']:,} |\n"
            if field_metrics
            else ""
        )
        + 
        f"| Model size | {metrics['model_size_mb']} MB |\n"
        f"| Inference (1 image) | {metrics['inference_ms_per_image']} ms |\n\n"
        "Hardest classes (lowest F1): "
        + ", ".join(f"{c} ({report[c]['f1-score']:.2f})" for c in worst)
        + "\n"
    )

    if args.app_dir:
        app = Path(args.app_dir)
        app.mkdir(parents=True, exist_ok=True)
        shutil.copy(model_path, app / "model.keras")
        shutil.copy(out / "labels.json", app / "labels.json")
        (app / "requirements.txt").write_text(
            f"tensorflow-cpu=={tf.__version__}\nkeras=={keras.__version__}\ngradio>=5,<7\nnumpy\npillow\n"
        )
        # Copy one test image from up to 6 different classes as clickable demo examples.
        ex_dir = app / "examples"
        if ex_dir.exists():
            shutil.rmtree(ex_dir)
        ex_dir.mkdir()
        seen = set()
        for path, label in splits["test"]:
            if label not in seen and len(seen) < 6:
                seen.add(label)
                safe = "".join(ch if ch.isalnum() else "_" for ch in classes[label])
                shutil.copy(
                    path, ex_dir / f"{safe.strip('_')}{Path(path).suffix.lower()}"
                )
        print(f"App files written to {app}/")

    print(json.dumps({k: v for k, v in metrics.items() if k != "per_class"}, indent=2))


if __name__ == "__main__":
    main()
