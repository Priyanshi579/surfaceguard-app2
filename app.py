"""SurfaceGuard AI - Streamlit app for industrial surface defect segmentation."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

from model import CLASSES, load_models, mask_to_rle, predict, preprocess

MODEL_DIR = Path(__file__).parent / "models"

# One colour per defect class (RGB)
COLORS = {
    "defect_a": (230, 57, 70),
    "defect_b": (255, 183, 3),
    "defect_c": (42, 157, 143),
    "defect_d": (69, 123, 157),
}

st.set_page_config(page_title="SurfaceGuard AI", page_icon="🔍", layout="wide")
torch.set_num_threads(2)


@st.cache_resource(show_spinner="Loading models...")
def get_models():
    return load_models(MODEL_DIR)


def overlay(rgb, masks, alpha=0.45):
    out = rgb.astype(np.float32).copy()
    for k, name in enumerate(CLASSES):
        m = masks[k]
        if m.any():
            color = np.array(COLORS[name], dtype=np.float32)
            out[m] = (1 - alpha) * out[m] + alpha * color
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, COLORS[name], 1)
    return out.clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🔍 SurfaceGuard AI")
st.sidebar.caption("Industrial surface anomaly segmentation")
st.sidebar.markdown(
    "**Model:** EfficientNet-B0 + ResNet34 U-Net ensemble  \n"
    "**Input size:** 128 × 800  \n"
    "**Classes:** defect_a, defect_b, defect_c, defect_d"
)
alpha = st.sidebar.slider("Overlay opacity", 0.1, 0.9, 0.45, 0.05)
show_heatmaps = st.sidebar.checkbox("Show probability heatmaps", value=False)

st.sidebar.markdown("**Legend**")
for name, c in COLORS.items():
    st.sidebar.markdown(
        f"<span style='display:inline-block;width:12px;height:12px;background:rgb{c};"
        f"border-radius:2px;margin-right:6px'></span>{name}",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- main
st.title("SurfaceGuard AI")
st.write("Upload one or more surface images. The model finds each defect, names its category, "
         "and marks the exact pixels it covers.")

try:
    eff, res, calib = get_models()
except FileNotFoundError as e:
    st.error(f"Model file missing: {e}. Put the three .pth files in the `models/` folder.")
    st.stop()

with st.sidebar.expander("Calibration settings"):
    st.write(f"TTA: `{calib['selected_tta']}`  |  EfficientNet weight: `{calib['selected_weight']}`")
    st.dataframe(
        pd.DataFrame(
            [(CLASSES[k], *v) for k, v in calib["best_params"].items()],
            columns=["class", "pixel thr", "min area", "class thr"],
        ),
        hide_index=True,
    )
    m = calib.get("best_metrics", {})
    if m:
        st.write(f"Validation score: **{m['score']:.4f}**")

files = st.file_uploader("Images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

if not files:
    st.info("Upload an image to start.")
    st.stop()

rows = []
for f in files:
    data = np.frombuffer(f.read(), np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        st.warning(f"Could not read {f.name}")
        continue
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x, rgb_resized = preprocess(rgb)

    with st.spinner(f"Analysing {f.name}..."):
        masks, probs, cls_probs = predict(eff, res, calib, x)

    image_id = Path(f.name).stem
    found = [CLASSES[k] for k in range(4) if masks[k].any()]

    st.subheader(f"{f.name}")
    if found:
        st.error(f"Defects found: {', '.join(found)}")
    else:
        st.success("No defects detected")

    st.image(rgb_resized, caption="Input", width="stretch")
    st.image(overlay(rgb_resized, masks, alpha), caption="Predicted defects", width="stretch")

    cols = st.columns(4)
    for k, name in enumerate(CLASSES):
        area = int(masks[k].sum())
        cols[k].metric(name, f"{area} px", f"{100 * area / masks[k].size:.2f}% of image", delta_color="off")
        cols[k].caption(f"class confidence: {cls_probs[k]:.2f}")
        rows.append({"image_id": image_id, "defect_type": name, "mask_rle": mask_to_rle(masks[k])})

    if show_heatmaps:
        hcols = st.columns(2)
        for k, name in enumerate(CLASSES):
            heat = cv2.applyColorMap((probs[k] * 255).astype(np.uint8), cv2.COLORMAP_JET)
            hcols[k % 2].image(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB), caption=f"{name} probability",
                               width="stretch")
    st.divider()

if rows:
    df = pd.DataFrame(rows)
    df.insert(0, "ID", range(1, len(df) + 1))
    st.subheader("Predictions (competition format)")
    st.dataframe(df, hide_index=True, width="stretch")
    st.download_button("Download predictions CSV", df.to_csv(index=False), "predictions.csv", "text/csv")
