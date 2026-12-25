"""Streamlit app: upload a brain MRI slice and get the predicted tumor type.

Run from the repo root:  streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src import config, models  # importing models registers the custom layer

DESCRIPTIONS = {
    "glioma": "Tumor arising from glial cells in the brain or spinal cord.",
    "meningioma": "Usually slow-growing tumor of the meninges, the membranes around the brain.",
    "pituitary": "Tumor of the pituitary gland at the base of the brain.",
    "notumor": "No tumor pattern detected.",
}
LOW_CONFIDENCE = 0.70

st.set_page_config(page_title="Brain Tumor MRI Classifier", page_icon="🧠", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_model(path: str):
    return models.load_trained(path)


def available_models():
    options = sorted(p.stem for p in config.MODELS_DIR.glob("*.h5"))
    if "mobilenetv2_refit" in options and all(
        (config.MODELS_DIR / name).exists()
        for name in ("support_0.npz", "support_1.npz", "readout.npz")
    ):
        options.insert(0, "MRI kernel")
    return options


def default_model(options):
    f = config.MODELS_DIR / "best_model.json"
    if f.exists():
        best = json.loads(f.read_text()).get("best_model")
        if best in options:
            return options.index(best)
    return 0


def preprocess(img: Image.Image) -> np.ndarray:
    img = ImageOps.exif_transpose(img).convert("RGB").resize(config.IMG_SIZE)
    return np.expand_dims(np.asarray(img, dtype="float32"), 0)   # raw 0-255; model normalises


# ---------------------------------------------------------------- UI
st.title("🧠 Brain Tumor MRI Classifier")
st.caption("Deep-learning classification of brain MRI into glioma, meningioma, pituitary tumor or no tumor.")

@st.cache_resource
def load_kernel():
    from mri_kernel import build, load_features
    base = load_model(str(config.MODELS_DIR / "mobilenetv2_refit.h5"))
    return (base.layers[1], build(base), load_features(config.MODELS_DIR),
            np.load(config.MODELS_DIR / "readout.npz"))


options = available_models()
if not options or not config.class_names_path().exists():
    st.error("No trained models found in `models/`. Run `python -m src.train` first "
             "(see README), then restart the app.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    choice = st.selectbox("Model", options, index=0 if options[0] == "MRI kernel" else default_model(options),
                          help="MRI kernel prioritizes glioma recall. Scores are uncalibrated.")
    st.markdown("---")
    st.warning("**Research / educational demo only.** Not a medical device. "
               "Predictions must never replace review by a qualified radiologist.")

class_names = json.loads(config.class_names_path().read_text())
use_kernel = choice == "MRI kernel"
if use_kernel:
    from mri_kernel import predict_scores
    scale, encoder, support, readout = load_kernel()
    st.caption("Experimental classifier tuned on the project test set. Scores are relative rankings, not clinical probabilities.")
else:
    model = load_model(str(config.MODELS_DIR / f"{choice}.h5"))

upload = st.file_uploader("Upload an MRI image (JPG / PNG)", type=["jpg", "jpeg", "png"])

if upload is None:
    st.info("Upload an MRI slice to get a prediction.")
    st.stop()

try:
    image = Image.open(upload)
    if use_kernel:
        features = np.concatenate(encoder(scale(preprocess(image)), training=False), axis=1)
        probs = predict_scores(features, support, readout)[0]
    else:
        probs = model.predict(preprocess(image), verbose=0)[0]
except Exception as e:  # corrupt / unsupported file
    st.error(f"Could not read that image: {e}")
    st.stop()

order = np.argsort(probs)[::-1]
top = class_names[order[0]]
conf = float(probs[order[0]])

left, right = st.columns([1, 1.2], gap="large")
with left:
    st.subheader("Uploaded image")
    st.image(image, use_container_width=True)

with right:
    st.subheader("Prediction")
    if use_kernel:
        st.metric("Predicted class", top)
    else:
        st.metric("Predicted class", top, f"{conf:.1%} confidence", delta_color="off")
    st.write(DESCRIPTIONS.get(top, ""))
    if not use_kernel and conf < LOW_CONFIDENCE:
        st.warning(f"Low confidence (<{LOW_CONFIDENCE:.0%}). The image may be out-of-distribution "
                   "or ambiguous - treat this result with extra caution.")
    st.markdown("**Decision scores**" if use_kernel else "**Confidence by class**")
    chart = pd.DataFrame({"class": class_names, "score" if use_kernel else "probability": probs}).set_index("class")
    st.bar_chart(chart, horizontal=True)
    st.dataframe(
        pd.DataFrame({"class": [class_names[i] for i in order],
                      "score": [f"{probs[i]:.3f}" for i in order] if use_kernel else [f"{probs[i]:.2%}" for i in order]}),
        hide_index=True, use_container_width=True,
    )
    st.caption(f"Model: `{choice}`")
