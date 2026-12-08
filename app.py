"""Streamlit demo: upload endoscopy images -> ensemble prediction, safety-layer decision, disease flag,
conformal short list, per-network votes and Grad-CAM.

Run:   streamlit run app.py
Research prototype, not a medical device.
"""
import io
import os

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")

PRETTY = {
    "Barretts esophagus": "Barrett's esophagus",
    "Dyed-lifted-polyps": "Dyed-lifted polyps",
    "Dyed-resection-margins": "Dyed-resection margins",
    "Gastroesophageal_junction_normal z-line": "GE junction (normal Z-line)",
    "Mucosal inflammation large bowel": "Mucosal inflammation (large bowel)",
    "Normal mucosa and vascular pattern in the large bowel": "Normal colon mucosa",
    "Small bowel_terminal ileum": "Small bowel / terminal ileum",
}
NET_NAMES = {"convnext_t384": "ConvNeXt-Tiny", "convnextv2_t384": "ConvNeXtV2-Tiny",
             "effnetv2s384": "EfficientNetV2-S", "eva02_s336": "EVA02-Small"}


def pretty(c):
    return PRETTY.get(c, c)


st.set_page_config(page_title="GI Endoscopy Assistant", page_icon="🔬", layout="wide")


@st.cache_resource(show_spinner="Loading the 4 networks (first time takes a little while)...")
def load_models():
    import json
    from predict import GIEnsemble
    ens = GIEnsemble(MODEL_DIR)
    cfg = json.load(open(os.path.join(MODEL_DIR, "assistant_config.json")))
    return ens, cfg


def overlay(arr, cam, alpha=0.45):
    import xai
    heat = xai._jet(cam).astype(np.float32)
    return ((1 - alpha) * arr.astype(np.float32) + alpha * heat).clip(0, 255).astype(np.uint8)


def analyse(files, want_cam):
    import assistant as A
    from predict import load_one
    ens, cfg = load_models()
    arrs = [load_one(io.BytesIO(f.getvalue())) for f in files]
    mp = ens.member_probs(arrs)
    P = np.mean(list(mp.values()), 0)
    top1 = np.stack([v.argmax(1) for v in mp.values()], 1)
    R = A.run(P, top1, cfg)
    cams = mcams = None
    if want_cam:
        import xai
        mcams = xai.member_cams(ens, arrs, R["top_class"])
        cams = xai.ensemble_cam(mcams)
    return arrs, mp, R, cams, mcams, cfg


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🔬 GI Endoscopy Assistant")
    st.caption("Deep Learning Framework for Multi-Class Gastrointestinal Abnormality Recognition")
    want_cam = st.toggle("Show Grad-CAM heatmaps", value=True,
                         help="Adds a few seconds per image on CPU.")
    show_members = st.toggle("Show each network's vote", value=True)
    st.divider()
    st.markdown("**How a decision is made**")
    st.markdown(
        "1. Pre-process: crop border, resize 384 px, mask overlay corner\n"
        "2. 4 networks × 4 views = 16 predictions, averaged\n"
        "3. Calibrate confidence (T = 0.76)\n"
        "4. **AUTO** only if confidence ≥ 0.79 **and** all 4 networks agree, else **REFER**\n"
        "5. **Disease flag** if the 8 disease probabilities sum to ≥ 0.08\n"
        "6. **Short list**: classes with calibrated probability ≥ 0.105 (90% target)")
    st.divider()
    st.caption("Test set (1,586 images): macro-F1 0.738 · accuracy 85.9% · answers 75.9% of images at 93.9% "
               "accuracy · flags 95.2% of disease images.")
    st.warning("Research prototype — not a medical device. Trained on GastroVision only; images from other "
               "cameras or the web may be referred.")

# ------------------------------------------------------------------ main
st.header("Upload endoscopy images")
files = st.file_uploader("JPG or PNG, one or several", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

if not files:
    st.info("Upload one or more images to see the prediction, the AUTO / REFER decision, the disease flag, "
            "the short list and the Grad-CAM heatmap.")
    st.stop()

with st.spinner(f"Analysing {len(files)} image(s)..."):
    arrs, mp, R, cams, mcams, cfg = analyse(files, want_cam)
classes = cfg["classes"]
thr_conf, thr_flag = cfg["threshold_B_cov80"], cfg["pathology_threshold_sens95"]

# summary table for several images
if len(files) > 1:
    rows = []
    for i, f in enumerate(files):
        auto = bool(R["auto_B"][i] and R["members_agree"][i])
        rows.append({"Image": f.name, "Prediction": pretty(classes[R["top_class"][i]]),
                     "Confidence": round(float(R["confidence"][i]), 2),
                     "Decision": "AUTO" if auto else "REFER",
                     "Disease flag": "YES" if R["pathology_flag_highsens"][i] else "no"})
    st.subheader("Summary")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.divider()

for i, f in enumerate(files):
    top = int(R["top_class"][i])
    conf = float(R["confidence"][i])
    agree = bool(R["members_agree"][i])
    auto = bool(R["auto_B"][i]) and agree
    flag = bool(R["pathology_flag_highsens"][i])
    pscore = float(R["pathology_score"][i])

    st.subheader(f"{i + 1}. {f.name}")
    c1, c2, c3 = st.columns(3)
    c1.image(Image.open(io.BytesIO(f.getvalue())), caption="Uploaded image", use_container_width=True)
    c2.image(arrs[i], caption="After pre-processing (what the networks see)", use_container_width=True)
    if cams is not None:
        c3.image(overlay(arrs[i], cams[i]), caption=f"Grad-CAM for '{pretty(classes[top])}'",
                 use_container_width=True)
    else:
        c3.info("Grad-CAM is switched off in the sidebar.")

    m1, m2, m3 = st.columns([2, 1, 1])
    m1.metric("Prediction", pretty(classes[top]))
    m2.metric("Calibrated confidence", f"{conf:.2f}", help=f"AUTO needs ≥ {thr_conf:.2f}")
    m3.metric("Disease score", f"{pscore:.2f}", help=f"Flag at ≥ {thr_flag:.2f}")

    reasons = []
    if conf < thr_conf:
        reasons.append(f"confidence {conf:.2f} < {thr_conf:.2f}")
    if not agree:
        reasons.append("the 4 networks disagree")
    if auto:
        st.success("✅ **AUTO** — confident and all 4 networks agree.")
    else:
        st.warning("⚠️ **REFER TO DOCTOR** — " + "; ".join(reasons) + ".")
    if flag:
        st.error(f"🚩 **Possible disease** — disease score {pscore:.2f} ≥ {thr_flag:.2f}. Doctor review advised "
                 "(triage, not a diagnosis).")
    else:
        st.info(f"No disease flag (score {pscore:.2f} < {thr_flag:.2f}).")

    cset = [pretty(classes[k]) for k in np.where(R["conformal_set_90"][i])[0]]
    st.markdown("**90% short list (conformal):** " + (" · ".join(f"`{c}`" for c in cset) if cset else "_empty_"))

    left, right = st.columns(2)
    with left:
        st.markdown("**Top-5 calibrated probabilities**")
        pc = R["probs_calibrated"][i]
        order = np.argsort(-pc)[:5]
        st.dataframe(pd.DataFrame({"Class": [pretty(classes[k]) for k in order],
                                   "Probability": [float(pc[k]) for k in order]}),
                     hide_index=True, use_container_width=True,
                     column_config={"Probability": st.column_config.ProgressColumn(
                         "Probability", min_value=0.0, max_value=1.0, format="%.2f")})
    if show_members:
        with right:
            st.markdown("**Each network's vote**")
            st.dataframe(pd.DataFrame([{"Network": NET_NAMES.get(n, n),
                                        "Top class": pretty(classes[int(v[i].argmax())]),
                                        "Its probability": round(float(v[i].max()), 2)}
                                       for n, v in mp.items()]),
                         hide_index=True, use_container_width=True)
    if mcams is not None:
        with st.expander("Grad-CAM of each network"):
            cols = st.columns(4)
            for col, (n, m) in zip(cols, mcams.items()):
                col.image(overlay(arrs[i], m[i]), caption=NET_NAMES.get(n, n), use_container_width=True)
    st.caption("Grad-CAM shows where the model looked, not a verified lesion outline.")
    st.divider()
