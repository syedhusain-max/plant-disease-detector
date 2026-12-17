# 🌿 Plant Disease Detector

**Upload a photo of a leaf and a deep-learning model names the crop and the disease in under a second.**
It covers 38 classes across 14 crops, including tomato, potato, apple, grape and corn.

[![Live demo](https://img.shields.io/badge/🤗%20Live%20demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/YOUR-HF-USERNAME/plant-disease-detector)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/syedhusain-max/plant-disease-detector/blob/main/notebooks/train_colab.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%203-orange)

![Demo](docs/demo.gif)

---

## The problem

Crop diseases destroy a large share of harvests every year, and many smallholder farmers can't get quick access to an expert.
A model that runs on a phone photo can give a first answer in seconds and flag which plants need attention.

## What I built

| Part | Details |
|---|---|
| **Model** | MobileNetV2 pretrained on ImageNet, with a new classification head (transfer learning) |
| **Training** | Two stages: (1) train the head with the backbone frozen; (2) fine-tune the top 30 backbone layers with a 1e-5 learning rate |
| **Data** | PlantVillage, about 54,000 leaf images in 38 classes, split 80/10/10 by class (stratified) |
| **Augmentation** | Random flip, rotation and zoom, built into the model so training and serving can't drift apart |
| **Evaluation** | Held-out test set: accuracy, top-3 accuracy, per-class precision/recall/F1, confusion matrix, inference time |
| **Deployment** | Gradio web app on Hugging Face Spaces (free CPU), fast CPU inference, top-5 predictions with confidence scores, clickable example images |

## Results

<!-- Paste the table from outputs/RESULTS.md here after training -->
| Metric | Value |
|---|---|
| Test accuracy | _fill in_ |
| Top-3 accuracy | _fill in_ |
| Macro F1 | _fill in_ |
| Model size | _fill in_ |
| Inference (1 image, CPU) | _fill in_ |

<p float="left">
  <img src="docs/training_curves.png" width="49%" />
  <img src="docs/confusion_matrix.png" width="49%" />
</p>

## Honest limitations

- **Lab photos vs. field photos.** PlantVillage images are single leaves on plain backgrounds. Accuracy on cluttered field photos will be noticeably lower. The next step would be fine-tuning on a field dataset such as PlantDoc.
- **Closed set.** The model always picks one of its 38 classes, even for a plant it has never seen. A confidence threshold plus an "unknown" option would make it safer for real use.
- **Not an agronomy tool.** It's a portfolio project and should support an expert's judgement, not replace it.

## Project structure

```
plant-disease-detector/
├── src/train.py                 # data split, model, two-stage training, evaluation, exports
├── notebooks/train_colab.ipynb  # one-click training on a free Colab GPU
├── app/
│   ├── app.py                   # Gradio demo (deployed to Hugging Face Spaces)
│   ├── README.md                # Hugging Face Space settings
│   └── requirements.txt         # written by train.py with the exact TF version used
├── docs/                        # screenshots and charts for this README
└── requirements.txt
```

## Run it yourself

**Train (free GPU):** click the *Open in Colab* badge above, choose a T4 GPU and run all cells. It takes about 30–50 minutes.

**Train locally:**
```bash
pip install -r requirements.txt
python src/train.py --data-dir path/to/PlantVillage/raw/color --out-dir outputs --app-dir app
```

**Run the demo locally** (after training has written `app/model.keras`):
```bash
cd app && pip install -r requirements.txt && python app.py
```

## Tech stack

Python · TensorFlow / Keras 3 · MobileNetV2 (transfer learning) · tf.data · scikit-learn · Matplotlib · Gradio · Hugging Face Spaces · Google Colab

## Credits

Dataset: PlantVillage. Hughes, D. P. & Salathé, M. (2015), *An open access repository of images on plant health to enable the development of mobile disease diagnostics*, [arXiv:1511.08060](https://arxiv.org/abs/1511.08060). Images from [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset); see that repository for the dataset's licence.

Built by **Syed Mudassir Husain** · [LinkedIn](https://www.linkedin.com/in/YOUR-LINKEDIN)
