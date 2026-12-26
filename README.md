# Brain MRI classification · Four image labels

[Try the Streamlit demo](https://pavann280-brain-mri.streamlit.app/) · [Check the model files](check_assets.py) · [Inspect the decision rule](mri_kernel.py)

**Which errors change when a classifier prioritizes glioma recall?** The default classifier pools five layers of MobileNetV2 features, normalizes each layer separately and uses a kernel ridge classifier. The sidebar also offers the original checkpoints.

## Run the demo with the included models

```bash
python -m pip install -r requirements.txt
python check_assets.py
python -m streamlit run app/streamlit_app.py
```

Choose **MRI kernel** and upload a de-identified example JPG or PNG. The app ranks four labels for a single slice. Kernel scores are uncalibrated. This is an educational project and cannot establish a diagnosis.

The asset check reads the class order, support blocks and output weights without running TensorFlow. It checks for nonfinite values and dimension mismatches, including whether the offset applies to the intended class. It cannot establish prediction quality.

## Results and tradeoffs

| Testing label | Correct | Recall |
|---|---:|---:|
| Glioma | 360/400 | 90.00% |
| Meningioma | 360/400 | 90.00% |
| No tumor | 399/400 | 99.75% |
| Pituitary | 393/400 | 98.25% |

**Overall: 1,512/1,600 (94.50%).** The previous refit scored 1,471/1,600. We selected the glioma score offset (+0.52) after checking several offsets on Testing. These are development results on a reused split with 16 duplicate files. Independent patient-level validation is still needed. The model labeled 56 non-glioma images as glioma and 11 gliomas as no tumor.

The largest remaining gap is between the two tumor types with 90% recall and the other two labels. The threshold was chosen after looking at the testing split. An independent evaluation would separate patients before training, remove repeated images and lock the threshold before scoring new scans.

[Baseline metrics](reports/mobilenetv2/metrics.json) · [Baseline confusion matrix](reports/mobilenetv2/confusion_matrix.png) · [Training history](reports/mobilenetv2/training_curves.png)

These files describe the original MobileNetV2 run. Its results and the kernel evaluation above use different decision rules.

## Reproduce the kernel experiment

The feature extraction step needs the training and testing folders below. Run from the repository root. The last step writes model artifacts, so use a separate checkout to preserve your demo weights.

```bash
python features.py
python kernel_fit.py
python mri_kernel.py
```

[Feature extraction](features.py) pools four intermediate layers and the final feature map. [Kernel fitting](kernel_fit.py) uses grouped folds and selects a candidate. The demo applies the later test-informed offset. Keep feature caches local.

## Dataset setup for training

```bash
pip install -r requirements.txt
python scripts/download_data.py          # needs a Kaggle login/token (or download manually)
```

Expected dataset layout (folder names are auto-detected; a `Validation/valid` folder is optional -
if absent, 15% of training data is held out):

```
data/brain_tumor_mri/
├── Training/{glioma,meningioma,notumor,pituitary}/*.jpg
└── Testing/{glioma,meningioma,notumor,pituitary}/*.jpg
```

Use another location with `export BTMRI_DATA_DIR=/path/to/dataset`.

## Train and compare the original models

```bash
python -m src.eda                         # 1. understand the data
python -m src.train --model all           # 2. train everything (use a GPU - Colab/Kaggle)
python -m src.evaluate --model all        # 3. test-set metrics + confusion matrices
python -m src.compare                     # 4. comparison table + best model
streamlit run app/streamlit_app.py        # 5. launch the app
```

Train a single model: `python -m src.train --model mobilenetv2 --epochs 15 --fine-tune-epochs 10`.
Quick CPU sanity check: `python -m src.train --model custom_cnn --epochs 2`.

## Method

| Step | What is done |
|---|---|
| Preprocessing | Resize to 224×224, RGB. Pixels are normalised **inside each model** (0-1 for the custom CNN; the matching ImageNet preprocessing for each pretrained backbone), so saved `.h5` files accept raw images. |
| Augmentation | Flips, rotation (±~29°), zoom, shifts, brightness - training set only. |
| Custom CNN | 4 blocks of (2×Conv-BN-ReLU → MaxPool → Dropout) → GAP → Dense(256)+BN+Dropout → softmax. |
| Transfer learning | ImageNet backbone, new head (GAP-BN-Dropout-Dense-Dropout-softmax). **Phase 1:** backbone frozen. **Phase 2:** top 30 layers unfrozen (BatchNorm kept frozen) at lr 1e-5. |
| Training | Adam, class-weighted loss, `EarlyStopping`, `ModelCheckpoint` (best val-loss), `ReduceLROnPlateau`. |
| Evaluation | Accuracy, macro precision/recall/F1, per-class report, confusion matrix, params, file size, inference time. |
| Model selection | Highest macro-F1; models within 0.5 pt are tie-broken by inference speed. |

## Validation limits

A single slice lacks the clinical context of a full scan. Similar slices can come from one patient. File-level duplicate checks alone cannot establish patient independence.
