# How to put this project live: step by step

Total time: about **1.5–2 hours**, and most of that is waiting for training.
Everything here is free.

---

## Step 1: Put the code on GitHub (10 min)

1. Sign in to **github.com**, click **+** (top right) → **New repository**.
2. Name it **`plant-disease-detector`**, set it to **Public**, and leave every other box unticked. Click **Create repository**.
3. On the next page, click **"uploading an existing file"**.
4. Unzip `plant-disease-detector.zip` on your computer. Drag **everything inside the folder** (not the folder itself) into the upload box. Include the `src`, `app`, `notebooks` and `docs` folders. The `.gitignore` file is hidden on Mac, so press `Cmd + Shift + .` in Finder to show it.
5. Click **Commit changes**.
6. In `README.md`, replace `YOUR-USERNAME` with your GitHub username. Click the pencil icon to edit, then **Commit**.

## Step 2: Train the model on a free GPU (40–60 min, mostly waiting)

1. Open your repo → `notebooks` → `train_colab.ipynb`, then click the **Open in Colab** badge. Or go to **colab.research.google.com** → **GitHub** tab, paste your repo link and open the notebook.
2. In Colab: **Runtime → Change runtime type → T4 GPU → Save**.
3. In the first code cell, change `YOUR-USERNAME` in `REPO_URL` to your GitHub username.
4. **Runtime → Run all**. Keep the tab open; you can do other things meanwhile.
5. When it finishes:
   - Section 4 shows your accuracy and charts.
   - Section 5 gives a temporary link where you can try the app straight away.
   - Section 6 downloads **`plant-disease-results.zip`** to your computer.

> If something errors, copy the red error text and send it to me.

## Step 3: Put the live demo on Hugging Face (15 min)

1. Sign up or sign in at **huggingface.co**.
2. Click your profile picture → **New Space**.
   - Space name: **`plant-disease-detector`**
   - SDK: **Gradio**
   - Hardware: **CPU basic (free)**
   - Visibility: **Public**
   - Click **Create Space**.
3. On the Space page, open **Files** → **Add file → Upload files**.
4. Unzip `plant-disease-results.zip`. Open its **`app`** folder and drag in **everything inside it**: `app.py`, `model.keras`, `labels.json`, `requirements.txt`, `README.md` and the `examples` folder. Click **Commit**.
   - Replace the existing `README.md` when asked. Ours has the right settings.
5. Wait 3–5 minutes while it builds. Once it says **Running**, your live link is
   `https://huggingface.co/spaces/YOUR-HF-USERNAME/plant-disease-detector`

## Step 4: Finish the GitHub page (15 min)

1. From the results zip's **`outputs`** folder, upload `training_curves.png` and `confusion_matrix.png` into the repo's **`docs`** folder.
2. Make a short screen recording of the live app: upload a leaf, then show the result. Turn it into **`demo.gif`** with any free tool (for example ezgif.com), and upload it to `docs/` too.
3. Edit `README.md`:
   - Paste the table from `outputs/RESULTS.md` into the **Results** section.
   - Replace `YOUR-HF-USERNAME` and `YOUR-LINKEDIN`.
4. Also upload `outputs/metrics.json` to `docs/`. It's proof of your numbers if anyone asks.
5. On the repo's main page, click the ⚙️ next to **About**. Add the live link as the **Website** and these topics: `deep-learning`, `computer-vision`, `tensorflow`, `transfer-learning`, `gradio`.

## Step 5: Resume and LinkedIn

**Resume bullet.** Replace X with your real numbers from `RESULTS.md`:

> **Plant Disease Detector**: Built and deployed a deep-learning image classifier (TensorFlow/Keras, MobileNetV2 transfer learning) that identifies 38 crop diseases from a leaf photo with **X% test accuracy** on 5,400+ held-out images. Used two-stage fine-tuning and in-model data augmentation. Shipped it as a live Gradio web app on Hugging Face Spaces with ~X ms CPU inference. *[Live demo] · [GitHub]*

**LinkedIn post (short):**

> I built a deep-learning app that spots plant diseases from a single leaf photo. 🌿
> • MobileNetV2 + transfer learning, fine-tuned on 54,000 images (38 classes)
> • X% accuracy on unseen test images
> • Live and free to try: [link]
> It also taught me where the model breaks: it works well on clean lab photos and less well on messy field photos. That gap is the real problem to solve next.
> Code: [GitHub link]

## Interview prep: questions you'll likely get

- **Why transfer learning?** Training from scratch needs far more data and compute. ImageNet features such as edges, textures and shapes carry over well to leaves.
- **Why two stages?** If you fine-tune straight away, the randomly initialised head sends large gradients that damage the pretrained weights. Training the head first and then unfreezing with a tiny learning rate avoids that.
- **Why MobileNetV2?** It's small and fast, which suits cheap CPU hosting and a possible phone app, and the accuracy cost is small.
- **What would you improve?** Fine-tune on field photos (PlantDoc), add an "unknown" option with a confidence threshold, and convert to TensorFlow Lite for offline use on a phone.
