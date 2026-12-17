"""Export the trained Keras model to ONNX for the in-browser app.

The exported model takes raw 0-255 RGB pixels, shape (1, 224, 224, 3), and has two outputs:
  1. probabilities for the 38 classes
  2. the 1,280-number feature vector (used by the "is this a leaf?" check)
Augmentation layers are left out: they do nothing at prediction time.

Usage (needs: pip install keras torch onnx onnxruntime onnxscript):
    KERAS_BACKEND=torch python tools/export_onnx.py outputs/model.keras web/model.onnx
"""

import os
import sys

os.environ.setdefault(
    "KERAS_BACKEND", "torch"
)  # export through PyTorch's ONNX exporter

import keras
import numpy as np


def main(src_path, out_path):
    src = keras.models.load_model(src_path, compile=False)
    inp = keras.Input((224, 224, 3), name="image")
    x = src.get_layer("rescaling")(inp)
    x = src.get_layer("mobilenetv2_1.00_224")(x, training=False)
    features = src.get_layer("global_average_pooling2d")(x)
    probs = src.get_layer("probabilities")(features)
    model = keras.Model(inp, [probs, features])
    model.predict(
        np.zeros((1, 224, 224, 3), "float32"), verbose=0
    )  # build before export
    model.export(out_path, format="onnx")

    # Check: the exported model must give the same answers as the original.
    import onnxruntime as ort

    x = np.random.default_rng(0).integers(0, 256, (4, 224, 224, 3)).astype("float32")
    ref = src.predict(x, verbose=0)
    sess = ort.InferenceSession(out_path)
    got = np.concatenate(
        [sess.run(None, {"image": x[i : i + 1]})[0] for i in range(len(x))]
    )
    diff = float(np.abs(got - ref).max())
    print(f"saved {out_path} | max probability difference vs Keras: {diff:.2e}")
    if diff > 1e-4:
        raise SystemExit("Exported model does not match the original.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
