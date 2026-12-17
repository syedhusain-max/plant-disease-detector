# 🌿 Plant Disease Detector

**Upload a photo of a leaf and a deep-learning model names the crop and the disease, running entirely in your browser.**
It covers 38 classes across 14 crops, including tomato, potato, apple, grape and corn.

[![Live demo](https://img.shields.io/badge/🤗%20Live%20demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/syedhusain-max/plant-disease-detector)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/syedhusain-max/plant-disease-detector/blob/main/notebooks/train_colab.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%203-orange)
![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime-Web-lightgrey)

**Try it:** [huggingface.co/spaces/syedhusain-max/plant-disease-detector](https://huggingface.co/spaces/syedhusain-max/plant-disease-detector)

![The live app identifying tomato late blight](docs/screenshot.png)

---

## The problem

Crop diseases destroy a large share of harvests every year, and many smallholder farmers can't get quick access to an expert.
A model that runs on a phone photo can give a first answer in seconds and flag which plants need attention.

## Results

All numbers are from held-out test photos the model never saw during training.

| Test set | Accuracy | Top-3 accuracy |
|---|---|---|
| **Studio photos** (PlantVillage, 5,417 photos) | **96.12%** | **99.70%** |
| **Real field photos** (PlantDoc, 236 photos) | **50.42%** | **79.66%** |

Studio macro F1: 0.950. Full results: [`docs/RESULTS.md`](docs/RESULTS.md) and [`docs/metrics.json`](docs/metrics.json).

<p float="left">
  <img src="docs/training_curves.png" width="49%" />
  <img src="docs/confusion_matrix.png" width="49%" />
</p>

### What changed between versions

| | Version 1 | Version 2 (live) |
|---|---|---|
| Training data | 43,471 studio photos | + 1,990 real field photos, each shown 6× per epoch |
| Studio test accuracy | 96.03% | 96.12% |
| Field test accuracy, measured with the live app's image pipeline | 25.0% | 54.7% |
| Field test accuracy, measured by the training script | not measured | 50.4% |

Version 1 looked excellent on studio photos, but a test on real field photos showed it was right only 1 time in 4: a **domain gap**. Version 2 trains on studio and field photos together and doubles real-world accuracy without losing studio accuracy. Before training, 18 field photos that were copies of test photos (11 identical, 7 resized) were found with a perceptual hash and removed, so the field score isn't inflated by **data leakage**.

The two field numbers differ only in how photos are resized: the live app uses Pillow's antialiased resize, while training uses TensorFlow's. The app's number is what visitors actually get.

## What I built

| Part | Details |
|---|---|
| **Model** | MobileNetV2 pretrained on ImageNet, with a new 38-class head (transfer learning) |
| **Training** | Two stages: (1) train the head with the backbone frozen, learning rate 1e-3; (2) fine-tune the top 60 backbone layers, learning rate 1e-5. Early stopping on validation accuracy. 10 epochs, 32 minutes on a free Colab T4 GPU |
| **Data** | PlantVillage (54,305 studio photos, split 80/10/10 by class) plus PlantDoc field photos (train split into train/validation; PlantDoc's test folder held out) |
| **Augmentation** | Random flip, rotation, zoom, brightness and contrast, built into the model so it switches off automatically at prediction time |
| **Evaluation** | Accuracy, top-3, per-class precision/recall/F1 and confusion matrix on studio photos; accuracy and top-3 on real field photos |
| **Deployment** | Exported to ONNX (9.2 MB) and run **in the browser** with ONNX Runtime Web on a free static Hugging Face Space: no server, no cost, photos never leave the device |

## Making it work reliably for real users

- **Verified conversion.** The browser model was compared with the original Keras model on 120 photos: the top-5 predictions matched on all 120.
- **No training-serving skew in resizing.** The original app resized photos with Pillow, and browsers resize differently. I reimplemented Pillow's bilinear resize in JavaScript, including Pillow 13's rule for which resize pass runs first, and checked it pixel for pixel on 33 image shapes.
- **It says how sure it is.** On real field photos, answers given with 85%+ confidence were right 77% of the time, while lower-confidence answers were often wrong. So the app shows a plain answer at 85%+, "possibly…" from 50% to 85%, and "not sure" below 50%.
- **It declines photos that aren't leaves.** A classifier always picks one of its classes, even for a coffee cup. The app compares each photo's 1,280-number feature vector with the average feature vector of every class (66 averages, studio and field kept separate), using cosine similarity, and declines when nothing is close. The cut-off was chosen on validation photos: no studio leaf was rejected, 5.7% of field validation photos were, and all 14 non-leaf test images (people, animals, objects, text, noise) were.
- **End-to-end tested** in a real headless browser: 120 photos through the actual page code, broken files, non-leaf images and a phone-sized screen.

## Honest limitations

- **Field photos are much harder.** About 50% accuracy on real field photos, versus 96% on studio photos. The app shows its confidence for this reason.
- **Leaves only.** It has never seen fruit. A visitor's photo of an orange tree with citrus greening (the disease shows on the fruit) was called a healthy peach with 98% confidence: there are no real-world orange photos in the field data, and the photo looked like the field peach photos. The page now asks for one leaf up close. The fix is data: real-world orange photos and a "fruit or whole plant" category.
- **Closed set.** Plants outside the 14 crops can't be identified, and the "not a leaf" check was tested on a small set of non-leaf images.
- **Not an agronomy tool.** It supports an expert's judgement; it doesn't replace it.

## Next steps

1. Collect real-world photos for crops with none in the field data (orange, squash and others), and add a "fruit, flower or whole plant" category.
2. Add a leaf-detection step so whole-plant photos can be handled.
3. Train with the same resize as the live app, removing the last preprocessing difference.

## Project structure

```
plant-disease-detector/
├── src/train.py                 # data split, field photos, model, two-stage training, evaluation, exports
├── notebooks/train_colab.ipynb  # one-click training on a free Colab GPU
├── web/                         # the live app: runs the model in the browser (deployed to Hugging Face)
│   ├── index.html, style.css
│   ├── app.js                   # loading, preprocessing, prediction, confidence levels, "not a leaf" check
│   ├── resize.js                # Pillow-exact bilinear resize in JavaScript
│   ├── model.onnx               # the trained model (9.2 MB)
│   ├── centroids.bin            # class-average feature vectors for the "not a leaf" check
│   └── labels.json, examples/
├── tools/
│   ├── export_onnx.py           # Keras model -> ONNX, with an accuracy check
│   └── build_leaf_check.py      # builds centroids.bin from training photos
├── app/                         # first version: Gradio app (runs locally)
├── docs/                        # charts, results, metrics, screenshot
└── requirements.txt
```

## Run it yourself

**Train (free GPU):** click the *Open in Colab* badge above, choose a T4 GPU and run all cells. It takes about 40–60 minutes.

**Train locally:**
```bash
pip install -r requirements.txt
python src/train.py --data-dir path/to/PlantVillage/raw/color --field-dir path/to/PlantDoc-Dataset \
    --out-dir outputs --app-dir app --epochs 5 --fine-tune-epochs 5 --fine-tune-layers 60
```

**Export for the browser:**
```bash
KERAS_BACKEND=torch python tools/export_onnx.py outputs/model.keras web/model.onnx
python tools/build_leaf_check.py web/model.onnx outputs/labels.json --studio path/to/PlantVillage/raw/color \
    --field-split outputs/field_split.json --field-root path/to/PlantDoc-Dataset --out web/centroids.bin
```

**Run the web app locally:**
```bash
cd web && python -m http.server 8000   # then open http://localhost:8000
```

## Tech stack

Python · TensorFlow / Keras 3 · MobileNetV2 (transfer learning) · tf.data · scikit-learn · PyTorch (ONNX export) · ONNX · ONNX Runtime Web · JavaScript · Hugging Face Spaces · Google Colab

## Credits

- **PlantVillage**: Hughes, D. P. & Salathé, M. (2015), *An open access repository of images on plant health to enable the development of mobile disease diagnostics*, [arXiv:1511.08060](https://arxiv.org/abs/1511.08060). Images from [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset); see that repository for the dataset's licence.
- **PlantDoc**: Singh, D. et al. (2020), *PlantDoc: A Dataset for Visual Plant Disease Detection*. [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset), CC BY 4.0.

Built by **Syed Mudassir Husain**.
