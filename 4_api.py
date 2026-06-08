"""
4_api.py  —  Plant Disease Detector FastAPI Backend
Run:  python 4_api.py
API available at:  http://localhost:8000
"""

import io, json, base64
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image, ImageDraw, ImageFont
import requests as http_requests
import uvicorn
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).resolve().parent
MODEL_PATH      = BASE_DIR / "models" / "best_model.pth"
NAMES_PATH      = BASE_DIR / "models" / "class_names.json"
TREATMENTS_PATH = BASE_DIR / "treatments.json"
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Plant Disease Detector API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load model + data at startup ───────────────────────────────────────────────
print("Loading model...")
with open(NAMES_PATH) as f:
    CLASS_NAMES = json.load(f)

model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(model.fc.in_features, len(CLASS_NAMES))
)
ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
model.load_state_dict(ckpt["model_state"])
model.eval().to(DEVICE)
print(f"Model loaded — {len(CLASS_NAMES)} classes — Device: {DEVICE}")

with open(TREATMENTS_PATH) as f:
    TREATMENTS = json.load(f)
print(f"Treatments loaded — {len(TREATMENTS)} entries")

# ── Helpers ────────────────────────────────────────────────────────────────────
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def predict(img: Image.Image):
    x = TRANSFORM(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        prob = torch.softmax(model(x), dim=1)
        top1 = torch.topk(prob, 1)
    idx  = top1.indices[0][0].item()
    conf = top1.values[0][0].item()
    return CLASS_NAMES[idx], conf, idx

def find_treatment(class_name: str):
    if class_name in TREATMENTS:
        return TREATMENTS[class_name]
    for key in TREATMENTS:
        if key.lower() == class_name.lower():
            return TREATMENTS[key]
    for v in [class_name.replace(" ", "_"), class_name.replace("_", " ")]:
        if v in TREATMENTS:
            return TREATMENTS[v]
        for key in TREATMENTS:
            if key.lower() == v.lower():
                return TREATMENTS[key]
    return None

def generate_bbox(img_pil: Image.Image, target_idx: int, label: str) -> Image.Image:
    x = TRANSFORM(img_pil).unsqueeze(0).to(DEVICE)
    gradients, activations = [], []

    def save_grad(grad):
        gradients.append(grad)

    def fwd_hook(module, inp, out):
        activations.append(out)
        out.register_hook(save_grad)

    handle = model.layer4.register_forward_hook(fwd_hook)
    out = model(x)
    model.zero_grad()
    out[0, target_idx].backward()
    handle.remove()

    grads = gradients[0].cpu().data.numpy()[0]
    acts  = activations[0].cpu().data.numpy()[0]
    weights = grads.mean(axis=(1, 2))
    cam = np.zeros(acts.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * acts[i]
    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam /= cam.max()

    orig_w, orig_h = img_pil.size
    cam_resized = np.array(
        Image.fromarray((cam * 255).astype(np.uint8)).resize((orig_w, orig_h), Image.BILINEAR),
        dtype=np.float32
    ) / 255.0

    mask = cam_resized >= 0.4
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)

    result = img_pil.copy()
    draw = ImageDraw.Draw(result)

    if rows.any() and cols.any():
        y0, y1 = np.where(rows)[0][[0, -1]]
        x0, x1 = np.where(cols)[0][[0, -1]]

        pad = int(min(orig_w, orig_h) * 0.03)
        x0 = max(0, x0 - pad);  y0 = max(0, y0 - pad)
        x1 = min(orig_w-1, x1 + pad); y1 = min(orig_h-1, y1 + pad)

        box_color = "#FF3B30"
        lw = max(3, int(min(orig_w, orig_h) * 0.008))
        draw.rectangle([x0, y0, x1, y1], outline=box_color, width=lw)

        font_size = max(16, int(min(orig_w, orig_h) * 0.055))
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()

        short_label = label[:20] + "…" if len(label) > 22 else label
        bbox_txt = draw.textbbox((0, 0), short_label, font=font)
        txt_w = bbox_txt[2] - bbox_txt[0]
        txt_h = bbox_txt[3] - bbox_txt[1]
        pad_txt = 6

        lbl_y = y0 - txt_h - pad_txt * 2 - lw
        if lbl_y < 0:
            lbl_y = y1 + lw + 2

        lbl_x0 = max(0, x0)
        lbl_x1 = lbl_x0 + txt_w + pad_txt * 2
        lbl_y1 = lbl_y + txt_h + pad_txt * 2

        draw.rectangle([lbl_x0, lbl_y, lbl_x1, lbl_y1], fill=box_color)
        draw.text((lbl_x0 + pad_txt, lbl_y + pad_txt), short_label, fill="white", font=font)

    return result

def img_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "classes": len(CLASS_NAMES), "treatments": len(TREATMENTS)}

@app.get("/treatments")
def get_treatments():
    return TREATMENTS

class UrlRequest(BaseModel):
    url: str

@app.post("/predict/url")
def predict_from_url(req: UrlRequest):
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = http_requests.get(req.url, headers=headers, timeout=10)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": f"Cannot load image: {e}"})
    return _run_prediction(img)

@app.post("/predict")
async def predict_from_upload(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": f"Cannot read image: {e}"})
    return _run_prediction(img)

def _run_prediction(img: Image.Image):
    top_cls, conf, top_idx = predict(img)

    parts   = top_cls.replace("_", " ").split(" ")
    plant   = parts[0]
    disease = " ".join(parts[1:]) if len(parts) > 1 else top_cls
    healthy = "healthy" in top_cls.lower()

    treatment = find_treatment(top_cls)

    if healthy:
        # Healthy plant — no bounding box
        bbox_b64 = None
    else:
        # Diseased plant — run Grad-CAM bounding box
        try:
            bbox_img = generate_bbox(img, top_idx, disease.title())
            bbox_b64 = img_to_base64(bbox_img)
        except Exception:
            bbox_b64 = img_to_base64(img)

    return {
        "class_name":  top_cls,
        "plant":       plant,
        "disease":     disease,
        "confidence":  round(conf * 100, 2),
        "healthy":     healthy,
        "bbox_image":  bbox_b64,
        "treatment":   treatment,
    }

# ── Run ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*50)
    print("  Plant Disease Detector API")
    print(f"  Device : {DEVICE}")
    print(f"  Classes: {len(CLASS_NAMES)}")
    print("  URL    : http://localhost:8000")
    print("="*50 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
