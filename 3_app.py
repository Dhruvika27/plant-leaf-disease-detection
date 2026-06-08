"""
3_app.py  —  Plant Disease Detector  (Streamlit GUI)
Run:  streamlit run 3_app.py
"""

import io
import json
import base64
from pathlib import Path
from datetime import datetime

import requests
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image, ImageDraw, ImageFont
import streamlit as st

# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).resolve().parent
MODEL_PATH      = BASE_DIR / "models" / "best_model.pth"
NAMES_PATH      = BASE_DIR / "models" / "class_names.json"
TREATMENTS_PATH = BASE_DIR / "treatments.json"
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(
    page_title="🌿 Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
)

st.markdown("""
<style>
  .stApp { background: #f5f9f5; font-family: 'Segoe UI', sans-serif; }
  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding-top: 1.2rem; }

  .result-card {
    background: white; border-radius: 14px; padding: 20px 24px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.08);
    border-left: 6px solid #43a047;
  }
  .result-card.disease { border-left-color: #e53935; }

  .treat-card {
    background: white; border-radius: 14px; padding: 18px 22px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.08);
    border-left: 6px solid #1565c0;
  }
  .treat-item {
    background: #f8f9fa; border-radius: 8px;
    padding: 10px 14px; margin: 6px 0;
    border-left: 3px solid #e0e0e0;
  }
  .treat-item-name {
    font-size: 13px; font-weight: 700; color: #222; margin-bottom: 4px;
  }
  .treat-item-how {
    font-size: 12px; color: #555; line-height: 1.5;
  }
  .treat-label {
    font-size: 11px; font-weight: 700; color: #fff;
    text-transform: uppercase; letter-spacing: 1px;
    display: inline-block; padding: 3px 10px;
    border-radius: 20px; margin: 10px 0 6px;
  }
  .treat-label.chemical  { background: #c62828; }
  .treat-label.organic   { background: #2e7d32; }
  .treat-label.prevent   { background: #1565c0; }

  .severity-badge {
    display: inline-block; padding: 3px 12px; border-radius: 20px;
    font-size: 12px; font-weight: 700; margin-bottom: 8px;
  }
  .sev-critical { background:#ffebee; color:#c62828; }
  .sev-high     { background:#fff3e0; color:#e65100; }
  .sev-moderate { background:#fffde7; color:#f57f17; }
  .sev-low      { background:#e8f5e9; color:#2e7d32; }
  .sev-none     { background:#e8f5e9; color:#2e7d32; }

  .general-note {
    background: #fff8e1; border-radius: 8px; padding: 8px 12px;
    font-size: 12px; color: #5d4037; border-left: 3px solid #ffc107;
    margin: 8px 0 4px;
  }

  .conf-bg   { background: #e0e0e0; border-radius: 8px; height: 10px; }
  .conf-fill { height: 10px; border-radius: 8px; }

  .hist-row {
    display: flex; align-items: center; gap: 10px;
    background: white; border-radius: 10px; padding: 8px 12px;
    margin-bottom: 6px; box-shadow: 0 1px 4px rgba(0,0,0,0.06);
  }
  .hist-thumb { width: 44px; height: 44px; object-fit: cover; border-radius: 8px; }
  .hist-cls   { font-weight: 600; font-size: 12px; color: #1b5e20; }
  .hist-meta  { font-size: 11px; color: #999; }

  .sec-title {
    font-size: 12px; font-weight: 700; color: #2e7d32;
    text-transform: uppercase; letter-spacing: 1px;
    margin-bottom: 8px; padding-bottom: 4px;
    border-bottom: 2px solid #c8e6c9;
  }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
def img_to_b64(img, size=(52, 52)):
    img2 = img.copy(); img2.thumbnail(size)
    buf = io.BytesIO(); img2.save(buf, "JPEG")
    return base64.b64encode(buf.getvalue()).decode()

def pil_to_b64(img):
    buf = io.BytesIO(); img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()

def conf_color(c):
    if c >= 0.80: return "#43a047"
    if c >= 0.55: return "#fb8c00"
    return "#e53935"

def load_image_from_url(url):
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=10)
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content)).convert("RGB")

def find_treatment(class_name, treatments):
    if class_name in treatments:
        return treatments[class_name]
    cn_lower = class_name.lower()
    for key in treatments:
        if key.lower() == cn_lower:
            return treatments[key]
    for v in [class_name.replace(" ", "_"), class_name.replace("_", " ")]:
        if v in treatments:
            return treatments[v]
        for key in treatments:
            if key.lower() == v.lower():
                return treatments[key]
    return None

def severity_badge(severity):
    sev = (severity or "").lower()
    if "critical" in sev:   cls = "sev-critical"
    elif "high" in sev:     cls = "sev-high"
    elif "moderate" in sev: cls = "sev-moderate"
    elif "low" in sev:      cls = "sev-low"
    else:                   cls = "sev-none"
    return f'<span class="severity-badge {cls}">⚠️ Severity: {severity}</span>'

# ── Grad-CAM → Bounding Box ───────────────────────────────────────────────────
def generate_bbox(model, img_pil, target_idx, label):
    """Use Grad-CAM to locate disease region and draw bounding box with label."""
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    x = tf(img_pil).unsqueeze(0).to(DEVICE)

    gradients, activations = [], []

    def save_grad(grad):
        gradients.append(grad)

    def fwd_hook(module, inp, out):
        activations.append(out)
        out.register_hook(save_grad)

    handle = model.layer4.register_forward_hook(fwd_hook)
    model.eval()
    out = model(x)
    model.zero_grad()
    out[0, target_idx].backward()
    handle.remove()

    grads = gradients[0].cpu().data.numpy()[0]   # (C,H,W)
    acts  = activations[0].cpu().data.numpy()[0] # (C,H,W)
    weights = grads.mean(axis=(1, 2))
    cam = np.zeros(acts.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * acts[i]
    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam /= cam.max()

    # Resize CAM to original size
    orig_w, orig_h = img_pil.size
    cam_resized = np.array(
        Image.fromarray((cam * 255).astype(np.uint8)).resize((orig_w, orig_h), Image.BILINEAR),
        dtype=np.float32
    ) / 255.0

    # Threshold: keep top 40% activation region
    threshold = 0.4
    mask = cam_resized >= threshold
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)

    result = img_pil.copy()
    draw = ImageDraw.Draw(result)

    if rows.any() and cols.any():
        y0, y1 = np.where(rows)[0][[0, -1]]
        x0, x1 = np.where(cols)[0][[0, -1]]

        # Expand box slightly
        pad = int(min(orig_w, orig_h) * 0.03)
        x0 = max(0, x0 - pad)
        y0 = max(0, y0 - pad)
        x1 = min(orig_w - 1, x1 + pad)
        y1 = min(orig_h - 1, y1 + pad)

        # Draw bounding box
        box_color = "#FF3B30"
        lw = max(3, int(min(orig_w, orig_h) * 0.008))
        draw.rectangle([x0, y0, x1, y1], outline=box_color, width=lw)

        # Label background + text
        font_size = max(16, int(min(orig_w, orig_h) * 0.055))
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()

        short_label = label.title() if len(label) < 22 else label.title()[:20] + "…"
        bbox_txt = draw.textbbox((0, 0), short_label, font=font)
        txt_w = bbox_txt[2] - bbox_txt[0]
        txt_h = bbox_txt[3] - bbox_txt[1]
        pad_txt = 6

        # Place label above box, or below if too close to top
        lbl_y = y0 - txt_h - pad_txt * 2 - lw
        if lbl_y < 0:
            lbl_y = y1 + lw + 2

        lbl_x0 = max(0, x0)
        lbl_x1 = lbl_x0 + txt_w + pad_txt * 2
        lbl_y1 = lbl_y + txt_h + pad_txt * 2

        draw.rectangle([lbl_x0, lbl_y, lbl_x1, lbl_y1], fill=box_color)
        draw.text((lbl_x0 + pad_txt, lbl_y + pad_txt), short_label, fill="white", font=font)

    return result

# ──────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, None
    with open(NAMES_PATH) as f:
        classes = json.load(f)
    mdl = models.resnet50(weights=None)
    mdl.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(mdl.fc.in_features, len(classes))
    )
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    mdl.load_state_dict(ckpt["model_state"])
    mdl.eval().to(DEVICE)
    return mdl, classes

@st.cache_data
def load_treatments():
    if not TREATMENTS_PATH.exists():
        return {}
    with open(TREATMENTS_PATH) as f:
        return json.load(f)

def predict(img, mdl, classes):
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    x = tf(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = mdl(x)
        prob   = torch.softmax(logits, dim=1)
        top1   = torch.topk(prob, 1)
    top_idx   = top1.indices[0][0].item()
    top_conf  = top1.values[0][0].item()
    top_class = classes[top_idx]
    return top_class, top_conf, top_idx

# ──────────────────────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# HEADER
st.markdown("""
<div style='text-align:center; padding:6px 0 2px;'>
  <span style='font-size:36px;'>🌿</span>
  <h1 style='color:#1b5e20; margin:4px 0; font-size:26px;'>Plant Disease Detector</h1>
  <p style='color:#666; font-size:13px; margin:0;'>
    Upload a leaf photo — AI detects disease, highlights affected area, and suggests treatment
  </p>
</div>
<hr style='border:none; border-top:2px solid #c8e6c9; margin:8px 0 14px;'>
""", unsafe_allow_html=True)

# LOAD MODEL + TREATMENTS
with st.spinner("Loading AI model..."):
    model, classes = load_model()
treatments = load_treatments()

model_ready = model is not None
dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

if not model_ready:
    st.error("❌ Model not found. Run `python 2_train.py` first.")

# SIDEBAR
with st.sidebar:
    st.markdown('<div class="sec-title">🕐 Scan History</div>', unsafe_allow_html=True)
    if not st.session_state.history:
        st.caption("No scans yet.")
    else:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.history = []
            st.rerun()
        for h in reversed(st.session_state.history[-15:]):
            healthy = h["disease"].lower() == "healthy"
            icon = "✅" if healthy else "🦠"
            st.markdown(f"""
            <div class="hist-row">
              <img class="hist-thumb" src="data:image/jpeg;base64,{h['thumb']}"/>
              <div>
                <div class="hist-cls">{icon} {h['plant']}</div>
                <div class="hist-meta">{h['disease']}</div>
                <div class="hist-meta">{h['conf']*100:.0f}% · {h['time']}</div>
              </div>
            </div>""", unsafe_allow_html=True)

# ── IMAGE INPUT ───────────────────────────────────────────────────────────────
img = None
col_img, col_result, col_treat = st.columns([1, 1.15, 1.35], gap="medium")

with col_img:
    st.markdown('<div class="sec-title">📷 Image Input</div>', unsafe_allow_html=True)
    tab_upload, tab_url = st.tabs(["📁 Upload", "🔗 URL"])
    with tab_upload:
        uploaded = st.file_uploader("JPG, PNG", type=["jpg","jpeg","png"],
                                    label_visibility="collapsed")
        if uploaded:
            try:
                img = Image.open(uploaded).convert("RGB")
            except Exception as e:
                st.error(f"Cannot open: {e}")
    with tab_url:
        url_input = st.text_input("Image URL", placeholder="https://...",
                                   label_visibility="collapsed")
        if url_input.strip():
            with st.spinner("Downloading..."):
                try:
                    img = load_image_from_url(url_input.strip())
                    st.success("✅ Loaded")
                except Exception as e:
                    st.error(f"Failed: {e}")

    if img:
        st.image(img, caption="Original Image", use_container_width=True)
    else:
        st.markdown("""
        <div style='background:#f1f8e9; border:1px solid #c5e1a5; border-radius:10px;
                    padding:14px; font-size:13px; color:#33691e; margin-top:8px;'>
          <b>Tips:</b><br>
          • Clear, close-up leaf photo<br>
          • Good lighting, no blur<br>
          • Single leaf in frame
        </div>""", unsafe_allow_html=True)

# ── PREDICTION ────────────────────────────────────────────────────────────────
top_cls = top_conf = top_idx = None
plant = disease = healthy = treatment_data = None
bbox_img = None

if img is not None and model_ready:
    with st.spinner("🤖 Analyzing..."):
        top_cls, top_conf, top_idx = predict(img, model, classes)

    parts   = top_cls.replace("_", " ").split(" ")
    plant   = parts[0]
    disease = " ".join(parts[1:]) if len(parts) > 1 else top_cls
    healthy = "healthy" in top_cls.lower()
    treatment_data = find_treatment(top_cls, treatments)

    # Generate bounding box image
    try:
        bbox_label = disease.title() if not healthy else "Healthy ✅"
        bbox_img = generate_bbox(model, img, top_idx, bbox_label)
    except Exception:
        bbox_img = None

    st.session_state.history.append({
        "plant": plant, "disease": disease,
        "conf": top_conf, "time": datetime.now().strftime("%H:%M:%S"),
        "thumb": img_to_b64(img),
    })

# ── DETECTION RESULT ──────────────────────────────────────────────────────────
with col_result:
    st.markdown('<div class="sec-title">🔍 Detection Result</div>', unsafe_allow_html=True)

    if top_cls is None:
        st.markdown("""
        <div style='background:white; border-radius:12px; padding:20px;
                    box-shadow:0 2px 8px rgba(0,0,0,0.07); border-left:5px solid #43a047;
                    color:#666; font-size:13px;'>
          🌱 Upload a leaf image to detect disease and view treatment guide.
        </div>""", unsafe_allow_html=True)
    else:
        conf_col   = conf_color(top_conf)
        card_class = "result-card" + ("" if healthy else " disease")
        icon  = "✅" if healthy else "🦠"
        label = "Healthy Plant" if healthy else "Disease Detected"

        st.markdown(f"""
        <div class="{card_class}">
          <div style='font-size:12px; color:#888; margin-bottom:4px;'>{label}</div>
          <h2 style='margin:0 0 2px; color:#1b5e20; font-size:22px;'>{icon} {plant}</h2>
          <h3 style='margin:0 0 12px; color:#e65100; font-size:16px;'>{disease.title()}</h3>
          <div style='display:flex; align-items:center; gap:10px;'>
            <span style='font-size:12px; color:#666; min-width:76px;'>Confidence</span>
            <div class='conf-bg' style='flex:1;'>
              <div class='conf-fill' style='width:{top_conf*100:.1f}%; background:{conf_col};'></div>
            </div>
            <b style='color:{conf_col}; font-size:15px; min-width:44px;'>{top_conf*100:.1f}%</b>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Bounding box image
        if bbox_img:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="sec-title">📍 Detected Disease Area</div>', unsafe_allow_html=True)
            st.image(bbox_img, use_container_width=True)

        if top_conf < 0.45:
            st.warning("⚠️ Low confidence — try a clearer, closer leaf image.")

# ── TREATMENT GUIDE ───────────────────────────────────────────────────────────
with col_treat:
    st.markdown('<div class="sec-title">💊 Treatment Guide</div>', unsafe_allow_html=True)

    if top_cls is None:
        st.markdown("""
        <div style='background:white; border-radius:12px; padding:20px;
                    box-shadow:0 2px 8px rgba(0,0,0,0.07); border-left:5px solid #1565c0;
                    color:#777; font-size:13px;'>
          💊 Treatment recommendations appear here after detection.
        </div>""", unsafe_allow_html=True)

    elif healthy:
        st.markdown("""
        <div class="treat-card" style="border-left-color:#43a047;">
          <h3 style='color:#2e7d32; margin:0 0 8px;'>✅ Plant is Healthy!</h3>
          <p style='color:#555; font-size:13px; margin:0;'>
            No disease detected. Keep up with regular care — proper watering,
            good sunlight, and weekly monitoring to catch any early symptoms.
          </p>
        </div>""", unsafe_allow_html=True)

    elif treatment_data:
        td  = treatment_data
        sev = td.get("severity", "")
        desc = td.get("description", "")
        note = td.get("general_note", "")
        chemical   = td.get("chemical", [])
        organic    = td.get("organic", [])
        prevention = td.get("prevention", [])

        sev_html = severity_badge(sev) if sev else ""
        desc_html = f'<p style="font-size:13px; color:#555; margin:4px 0 6px; line-height:1.6;">{desc}</p>' if desc else ""
        note_html = f'<div class="general-note">⏰ {note}</div>' if note else ""

        def render_items(items, color, icon):
            html = ""
            for item in items:
                if isinstance(item, dict):
                    name    = item.get("name", "")
                    how     = item.get("how_to_apply", "")
                    html += f"""
                    <div class="treat-item" style="border-left-color:{color};">
                      <div class="treat-item-name">{icon} {name}</div>
                      <div class="treat-item-how">📋 {how}</div>
                    </div>"""
                else:
                    html += f"""
                    <div class="treat-item" style="border-left-color:{color};">
                      <div class="treat-item-name">{icon} {item}</div>
                    </div>"""
            return html

        chem_html = ""
        if chemical:
            chem_html = f'<span class="treat-label chemical">🔬 Chemical</span>' + render_items(chemical, "#c62828", "💉")

        org_html = ""
        if organic:
            org_html = f'<span class="treat-label organic">🌱 Organic</span>' + render_items(organic, "#2e7d32", "🌿")

        prev_html = ""
        if prevention:
            prev_html = f'<span class="treat-label prevent">🛡️ Prevention</span>' + render_items(prevention, "#1565c0", "🔵")

        st.markdown(f"""
        <div class="treat-card">
          <h3 style='color:#1565c0; margin:0 0 4px; font-size:16px;'>
            💊 {td.get("plant","")}: {td.get("disease","")}
          </h3>
          {sev_html}
          {desc_html}
          {note_html}
          {chem_html}
          {org_html}
          {prev_html}
        </div>
        """, unsafe_allow_html=True)

    else:
        # No treatment data — generic advice
        st.markdown(f"""
        <div class="treat-card" style="border-left-color:#fb8c00;">
          <h3 style='color:#e65100; margin:0 0 8px; font-size:16px;'>⚠️ {plant}: {disease.title()}</h3>
          <p style='font-size:13px; color:#555; margin:0 0 6px;'>Specific data not found. General advice:</p>
          <div class="treat-item" style="border-left-color:#c62828;">
            <div class="treat-item-name">💉 Broad-spectrum Fungicide</div>
            <div class="treat-item-how">📋 Apply Mancozeb 0.25% or Copper oxychloride spray. Repeat every 10–14 days.</div>
          </div>
          <div class="treat-item" style="border-left-color:#2e7d32;">
            <div class="treat-item-name">🌿 Neem Oil</div>
            <div class="treat-item-how">📋 Mix 5ml neem oil + 1ml soap per liter water. Spray on entire plant weekly.</div>
          </div>
          <div class="treat-item" style="border-left-color:#2e7d32;">
            <div class="treat-item-name">✂️ Remove Infected Leaves</div>
            <div class="treat-item-how">📋 Cut infected leaves with sterilized scissors. Dispose away from garden.</div>
          </div>
          <div class="treat-item" style="border-left-color:#1565c0;">
            <div class="treat-item-name">🛡️ Improve Air Circulation</div>
            <div class="treat-item-how">📋 Prune dense growth. Avoid overhead watering. Space plants adequately.</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

# FOOTER
st.markdown("""
<hr style='border:none; border-top:1px solid #e0e0e0; margin-top:20px;'>
<p style='text-align:center; color:#bbb; font-size:11px;'>
  🌿 Plant Disease Detector &nbsp;·&nbsp; ResNet50 + Bounding Box &nbsp;·&nbsp;
  88.14% Accuracy &nbsp;·&nbsp; 216 Classes &nbsp;·&nbsp; 43 Plants &nbsp;·&nbsp; 151 Treatments
</p>
""", unsafe_allow_html=True)
