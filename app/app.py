"""Gradio demo: upload a leaf photo, get the predicted plant disease.

Needs model.keras and labels.json next to this file (src/train.py writes them).
Run locally with:  python app.py
"""

import json
from pathlib import Path

import gradio as gr
import keras
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
MODEL = keras.models.load_model(HERE / "model.keras")
LABELS = json.loads((HERE / "labels.json").read_text())
IMG_SIZE = MODEL.input_shape[1]
EXAMPLES = sorted(
    str(p)
    for p in (HERE / "examples").glob("*")
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)


def pretty(label: str) -> str:
    """'Tomato___Late_blight' -> 'Tomato: Late blight'."""
    plant, _, condition = label.partition("___")
    plant = plant.replace("_", " ").replace(",", "").strip()
    condition = condition.replace("_", " ").strip()
    if not condition:
        return plant
    return f"{plant}: {condition[0].upper() + condition[1:]}"


def predict(image):
    """Return the top-5 classes with their probabilities."""
    if image is None:
        return {}
    img = (
        Image.fromarray(image)
        .convert("RGB")
        .resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    )
    batch = np.asarray(img, dtype="float32")[
        None
    ]  # raw 0-255 pixels; the model rescales itself
    probs = MODEL.predict(batch, verbose=0)[0]
    top = np.argsort(probs)[::-1][:5]
    return {pretty(LABELS[i]): float(probs[i]) for i in top}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Leaf photo"),
    outputs=gr.Label(num_top_classes=5, label="Prediction"),
    title="🌿 Plant Disease Detector",
    description=(
        f"Upload a photo of a single leaf. A MobileNetV2 deep-learning model, fine-tuned on the "
        f"PlantVillage dataset, identifies {len(LABELS)} plant/disease combinations across 14 crops."
    ),
    article=(
        "**How to get a good result:** one leaf, filling most of the frame, on a plain background.\n\n"
        "**Limits:** the training photos were taken in controlled conditions, so accuracy is lower on "
        "busy field photos. This is a portfolio demo, not an agronomy tool."
    ),
    examples=EXAMPLES or None,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
