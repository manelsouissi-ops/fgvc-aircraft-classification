"""Streamlit demo app for FGVC-Aircraft Family Classification."""

import sys
import os
import time
import traceback as tb

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import streamlit as st
from PIL import Image

from src.models import build_model
from src.transforms import get_transforms

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="FGVC-Aircraft Classifier",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────────────

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
CKPT_DIR  = os.path.join(os.path.dirname(__file__), "..", "outputs", "checkpoints")
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Display label → build_model registry key
MODEL_KEYS = {
    "SimpleCNN":       "SimpleCNN",
    "ResNet-50":       "ResNet50",
    "EfficientNet-B0": "EfficientNetB0",
    "MobileNetV2":     "MobileNetV2",
}

CKPT_NAMES = {
    "SimpleCNN":       "SimpleCNN_best.pth",
    "ResNet-50":       "ResNet50_best.pth",
    "EfficientNet-B0": "EfficientNetB0_best.pth",
    "MobileNetV2":     "MobileNetV2_best.pth",
}

MODEL_META = {
    "SimpleCNN":       {"params": "~1.2M",  "pretrained": False, "top1": 22.71, "top5": 58.54},
    "ResNet-50":       {"params": "~25.6M", "pretrained": True,  "top1": 69.13, "top5": 92.56},
    "EfficientNet-B0": {"params": "~5.3M",  "pretrained": True,  "top1": 88.30, "top5": 97.12},
    "MobileNetV2":     {"params": "~3.5M",  "pretrained": True,  "top1": 83.68, "top5": 96.37},
}

# ── Cached resource loaders ───────────────────────────────────────────────────

@st.cache_resource
def load_classes() -> list:
    path = os.path.join(DATA_ROOT, "families.txt")
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


@st.cache_resource
def load_model(model_name: str, num_classes: int):
    key       = MODEL_KEYS[model_name]
    ckpt_path = os.path.join(CKPT_DIR, CKPT_NAMES[model_name])
    model     = build_model(key, num_classes=num_classes)
    if not os.path.exists(ckpt_path):
        return model, False, ckpt_path
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE).eval()
    return model, True, ckpt_path


# ── Inference ─────────────────────────────────────────────────────────────────

def predict(model, image: Image.Image, classes: list, top_k: int = 5):
    tfm    = get_transforms()["test"]
    tensor = tfm(image).unsqueeze(0).to(DEVICE)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()
    elapsed_ms = (time.perf_counter() - t0) * 1000
    top_idx = np.argsort(probs)[::-1][:top_k]
    return [(classes[i], float(probs[i])) for i in top_idx], elapsed_ms


# ── UI helpers ────────────────────────────────────────────────────────────────

def conf_color(conf: float) -> str:
    if conf >= 0.70:
        return "#2ecc71"
    elif conf >= 0.40:
        return "#f39c12"
    return "#e74c3c"


def render_prediction_row(rank: int, name: str, conf: float, threshold: float) -> None:
    pct   = conf * 100
    color = conf_color(conf)
    check = "✔" if conf >= threshold else ""
    st.markdown(
        f"""
        <div style="margin-bottom:14px;">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
            <span style="font-weight:600; font-size:1rem;">
              #{rank} &nbsp; {name} &nbsp;
              <span style="color:{color}; font-size:1.1rem;">{check}</span>
            </span>
            <span style="font-size:0.9rem; color:#aaa;">{pct:.1f}%</span>
          </div>
          <div style="background:#2d2d2d; border-radius:6px; height:13px; overflow:hidden;">
            <div style="width:{pct:.1f}%; background:{color}; height:100%;
                        border-radius:6px; transition:width 0.4s ease;"></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ✈️ FGVC-Aircraft")
    st.markdown("**Fine-Grained Visual Classification**")
    st.markdown(
        "Classify aircraft images into one of **70 families** using "
        "deep learning models trained on the FGVC-Aircraft benchmark dataset."
    )
    st.markdown("---")

    model_name = st.selectbox(
        "Select Model",
        list(MODEL_KEYS.keys()),
        index=2,
    )

    meta = MODEL_META[model_name]
    pretrained_str = "Yes (ImageNet)" if meta["pretrained"] else "No"
    st.markdown(
        f"""
        <div style="background:#1e2a3a; border:1px solid #2a3f5a; border-radius:8px;
                    padding:12px 14px; margin-top:6px; font-size:0.88rem; line-height:1.8;">
          <b>Architecture:</b> {model_name}<br>
          <b>Parameters:</b> {meta['params']}<br>
          <b>Pretrained:</b> {pretrained_str}<br>
          <b>Top-1 Accuracy:</b> {meta['top1']}%<br>
          <b>Top-5 Accuracy:</b> {meta['top5']}%
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    crop_mode = st.radio("Crop Mode", ["Auto Center Crop", "Manual BBox"])

    bbox_pcts = None
    if crop_mode == "Manual BBox":
        st.markdown("**Bounding box (% of image dimensions)**")
        x1p = st.slider("x1 — left %",   0, 99, 5)
        y1p = st.slider("y1 — top %",    0, 99, 5)
        x2p = st.slider("x2 — right %",  x1p + 1, 100, 95)
        y2p = st.slider("y2 — bottom %", y1p + 1, 100, 95)
        bbox_pcts = (x1p, y1p, x2p, y2p)

    st.markdown("---")
    threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.01,
                          help="Predictions at or above this value receive a ✔ mark.")

    st.markdown("---")
    st.caption(f"Device: **{DEVICE}** &nbsp;|&nbsp; Classes: **70**")


# ── Main area ─────────────────────────────────────────────────────────────────

st.markdown("# ✈️ FGVC-Aircraft Family Classifier")
st.markdown(
    "Upload an aircraft image to classify it into one of **70 aircraft families** "
    "from the FGVC-Aircraft benchmark. Inference runs automatically on upload."
)

classes = load_classes()

uploaded = st.file_uploader(
    "Drop an aircraft image here",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

if uploaded is not None:

    # ── Load image ────────────────────────────────────────────────────────
    try:
        orig_image = Image.open(uploaded).convert("RGB")
    except Exception as e:
        st.error(f"Failed to open image: {e}")
        st.stop()

    W, H = orig_image.size

    # ── Crop ──────────────────────────────────────────────────────────────
    if crop_mode == "Manual BBox" and bbox_pcts is not None:
        x1p, y1p, x2p, y2p = bbox_pcts
        x1 = int(W * x1p / 100)
        y1 = int(H * y1p / 100)
        x2 = int(W * x2p / 100)
        y2 = int(H * y2p / 100)
        crop_img = orig_image.crop((x1, y1, x2, y2))
    else:
        side     = min(W, H)
        left     = (W - side) // 2
        top      = (H - side) // 2
        crop_img = orig_image.crop((left, top, left + side, top + side))

    # ── Side-by-side image display ────────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Original Image**")
        st.image(orig_image, use_container_width=True)
    with col2:
        st.markdown("**Cropped Input**")
        st.image(crop_img, use_container_width=True)

    st.markdown("---")

    # ── Load model ────────────────────────────────────────────────────────
    try:
        model, loaded, ckpt_path = load_model(model_name, len(classes))
    except Exception:
        st.error("Model failed to initialise.")
        with st.expander("Full traceback"):
            st.code(tb.format_exc())
        st.stop()

    if not loaded:
        st.warning(
            f"Checkpoint not found for **{model_name}**.\n\n"
            f"Expected path:\n```\n{ckpt_path}\n```\n\n"
            "Train the model first and save the checkpoint there."
        )
        st.stop()

    # ── Inference ─────────────────────────────────────────────────────────
    with st.spinner(f"Running inference with **{model_name}**…"):
        try:
            top5, elapsed_ms = predict(model, crop_img, classes, top_k=5)
        except Exception:
            st.error("Inference failed.")
            with st.expander("Full traceback"):
                st.code(tb.format_exc())
            st.stop()

    # ── Top-5 predictions ─────────────────────────────────────────────────
    st.markdown("### Top-5 Predictions")
    for rank, (family, conf) in enumerate(top5, 1):
        render_prediction_row(rank, family, conf, threshold)

    # ── Performance summary card ──────────────────────────────────────────
    st.markdown(
        f"""
        <div style="background:#1a2636; border:1px solid #2a3f5a; border-radius:8px;
                    padding:10px 18px; margin-top:18px; font-size:0.88rem; color:#ccc;">
          🏷️ &nbsp;
          <b>Model:</b> {model_name} &nbsp;|&nbsp;
          <b>Top-1:</b> {meta['top1']}% &nbsp;|&nbsp;
          <b>Inference:</b> {elapsed_ms:.1f} ms
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Model Info expander ───────────────────────────────────────────────
    with st.expander("Model Info"):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Architecture", model_name)
            st.metric("Parameters", meta["params"])
        with col_b:
            st.metric("Pretrained", pretrained_str)
            st.metric("Device", str(DEVICE).upper())
        with col_c:
            st.metric("Top-1 Accuracy", f"{meta['top1']}%")
            st.metric("Top-5 Accuracy", f"{meta['top5']}%")

    # ── How it works expander ─────────────────────────────────────────────
    with st.expander("How it works"):
        st.markdown(
            """
            **Pipeline overview**

            1. **Upload** — Provide a JPEG or PNG aircraft image.
            2. **Crop** — Either a square centre crop (auto) or a user-defined bounding box
               (percentages) is extracted to isolate the aircraft from the background.
            3. **Preprocess** — The crop is resized to **224 × 224** pixels and normalised
               channel-wise with ImageNet statistics (mean `[0.485, 0.456, 0.406]`,
               std `[0.229, 0.224, 0.225]`).
            4. **Forward pass** — The selected model computes raw logits for each of the
               **70 aircraft families**.
            5. **Softmax** — Logits are converted to probabilities summing to 1.
            6. **Ranking** — The five highest-probability classes are displayed with
               colour-coded confidence bars (green ≥ 70%, orange ≥ 40%, red < 40%).

            All models were trained on the
            [FGVC-Aircraft](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/) dataset
            at the **family** level (~10 k images, 70 classes).
            """
        )

else:
    st.info("Upload an aircraft image above to get started.")

# ── Footer ────────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#555; font-size:0.82rem; padding-bottom:8px;'>"
    "FGVC-Aircraft &nbsp;·&nbsp; Deep Learning Project &nbsp;·&nbsp; M. Abdallah Khemais"
    "</div>",
    unsafe_allow_html=True,
)
