# End-to-End Deployment Guide

Practical engineering guide for deploying **Cattle Muzzle Open-Set Biometric Recognition** (`colab_model/best_disjoint_cosface_physics.pth`) in production — whether for livestock identification or adapting the same embedding pipeline to another biometric / image-retrieval domain.

---

## 1. Choose the Right Operating Mode

| Mode | Question Answered | Scoring Rule | Key Hyperparameters |
| :--- | :--- | :--- | :--- |
| **Open-Set 1:N Identification** | *"Is this individual registered, and who is it?"* | Raw cosine **`max_sim`** across enrolled templates per ID | `t_low=0.63`, `t_high=0.70`, `gap_min=0.03` |
| **Closed-Set 1:N Retrieval** | *"Which known ID looks most like this query?"* | `max_sim` (or `max_sim + Top-200 S-Norm` for +0.34% Rank-1) | Top-`k` ranking (no `UNKNOWN` rejection) |
| **1:1 Verification** | *"Do these two photos show the same individual?"* | Direct cosine similarity `emb_a @ emb_b` | Calibrated on your domain's 1:1 ROC curve (benchmark EER threshold on raw test: `0.3428`; raise for low FAR) |

> **Critical Warning — Do NOT mix thresholds across modes:**
> - A `1:1` pairwise EER threshold (`~0.34`) will accept almost every stranger in `1:N max_sim` matching! Always calibrate open-set thresholds on **`1:N max_sim` genuine vs. unregistered impostor queries** matching your real gallery size.
> - **Do NOT apply S-Norm to open-set `UNKNOWN` rejection.** S-Norm improves closed-set ranking (`97.94% -> 98.28%`), but degrades open-set AUC (`99.44% -> 94.78%`).

---

## 2. Exact Inference & Preprocessing Parity Checklist

Every client (Python server, mobile app, ONNX Runtime, Rust binary) **must** match this exact pipeline or embeddings will silently diverge from stored gallery templates:

1. **Color space:** Load as 3-channel **RGB** (`uint8`, `[0, 255]`).
2. **CLAHE:** Convert `RGB -> CIE LAB`, apply `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))` to the **L channel only**, keep `A` and `B` unchanged, convert `LAB -> RGB`.
   - *Note:* In [`manual_test/biometric_engine.py`](../manual_test/biometric_engine.py), CLAHE runs **before** resizing to `224x224`. Match that order for exact numerical parity.
3. **Resize:** Bilinear resize to `224 x 224` (`PIL.Image` default bilinear / `transforms.Resize((224, 224))`).
4. **Scale & Normalize:** Divide by `255.0` -> channel-wise ImageNet standardization:
   - `mean = [0.485, 0.456, 0.406]`
   - `std  = [0.229, 0.224, 0.225]`
   - *(Do NOT use Keras `[-1, 1]` scaling!)*
5. **Model:** `MobileNetMuzzleEmbeddingNet(backbone="mobilenet_v2", embedding_dim=128, dropout_rate=0.0, pretrained=False)` in `.eval()` mode, loaded with `ckpt["model_state_dict"]` (`strict=True`).
6. **L2 Normalize:** Ensure output `128-D` `float32` vector satisfies `||e||_2 == 1.0`.
7. **Parity Test:** Before cutting over any new runtime (Docker, ONNX, TFLite, Rust), verify `cosine_sim(new_emb, pytorch_emb) >= 0.999` across at least 20 diverse images.

---

## 3. Gallery Storage Options by Scale

Each stored template is a `128-D` `float32` vector (**512 bytes** raw, ~1.5 KB in JSON).

| Gallery Size (Individuals) | Recommended Backend | Typical Search Latency (CPU) | Notes |
| :--- | :--- | :--- | :--- |
| `< 500` | JSON file (included `manual_test/db/`) | `< 0.5 ms` | Easiest for prototypes & edge devices. |
| `500 – 50,000` | **SQLite** + in-memory `(M, 128)` `float32` NumPy matrix (`Q @ G.T`) | `< 2 ms` | ACID persistence, zero extra infra; ~25 MB RAM for 50k templates. |
| `50,000 – 1,000,000+` | **PostgreSQL + `pgvector`** or **FAISS (`IndexFlatIP` / `HNSW`)** | `< 5–15 ms` | Exact inner product (`IndexFlatIP`) on unit vectors = cosine similarity. Store `model_version` column on every row. |

**Template best practices:**
- Enroll **3–5 sharp, varied photos per individual** (slight angle/lighting variation).
- Keep **separate tables/namespaces per `model_version`** — never compare embeddings from two different checkpoints.
- Support atomic template deletion and replacement per individual ID.

---

## 4. Calibrating Thresholds (`t_low`, `t_high`, `gap_min`) on Your Own Data

Default values (`t_low=0.63`, `t_high=0.70`, `gap_min=0.03`) were validated on **53 enrolled cattle vs. 27 impostors**. As gallery size grows (e.g., 53 -> 188+ animals), the maximum accidental impostor similarity rises (`0.4665 -> 0.5889` in our benchmarks), so you **must** recalibrate on your target deployment distribution:

1. **Collect a held-out calibration set** captured with the **real deployment camera(s)**:
   - Enrolled set: `3–5` sharp gallery images per known individual.
   - Genuine probes: separate photos (ideally different session/day) of those enrolled individuals.
   - Impostor probes: photos of individuals **not** in the gallery.
2. **Compute `max_sim` scores** for all genuine and impostor probes against the enrolled gallery.
3. **Sweep threshold `T` from `0.40` to `0.90`:**
   - **High-security (insurance / fraud prevention):** pick `t_high` where `FAR <= 0.5%` (on our 53-cow benchmark, `t_high=0.70` gave `0.42%` FAR and `94.34%` DIR).
   - **Balanced (farm management / attendance):** pick `t_low` near the `1:N` open-set EER or `FAR <= 2–5%`.
   - **Margin guard (`gap_min`):** require `top1 - top2 >= 0.03` (or `0.05` in large herds) before auto-accepting; otherwise route to `POSSIBLE_MATCH` for human confirmation or retake.
4. **Re-calibrate** whenever gallery size increases by `> 3x`, camera hardware changes, or you deploy a new species/domain.

---

## 5. Quality Gate Tuning & Multi-Frame Camera Pipelines

The bundled blur check (`assess_image_quality` in `manual_test/biometric_engine.py`) evaluates a `224x224` grayscale image:
- `lap_var >= 15.0` (Laplacian variance — blur detector)
- `25.0 <= brightness <= 230.0` (mean pixel luminance)
- `min(width, height) >= 80` px

**Tuning for real-world cameras / chutes:**
- **Livestock chute / handheld phone burst:** Capture 5–10 frames in 1 second -> run `assess_image_quality` on each -> **select the single sharpest frame** (highest `lap_var` passing brightness) or run inference on top-3 sharpest frames and aggregate by median/max agreement.
- **Adjusting `min_lap_var`:** Dry/sharp DSLR crops typically score `50–800+`; severely blurred images score `< 10`. Check the `lap_var` distribution of your actual camera's accepted vs. unusable photos and tune accordingly (e.g., `20–30` for stricter enrollment, `15` for queries).
- **Mandatory muzzle crop (important for field deployments):** This model expects a reasonably tight muzzle ROI crop. In full-scene farm video, place a lightweight detector (e.g., YOLO-Nano muzzle/ROI detector) upstream of CLAHE + embedding extraction.

---

## 6. FastAPI Microservice Blueprint

Install optional API deps: `pip install fastapi "uvicorn[standard]" python-multipart`.

Save as `api.py` at the repo root:

```python
import io
import json
import os
import sys
import threading
import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from torchvision import transforms

sys.path.insert(0, "colab_model")
from model.model import MobileNetMuzzleEmbeddingNet

MODEL_PATH = os.getenv("MODEL_PATH", "colab_model/best_disjoint_cosface_physics.pth")
GALLERY_PATH = os.getenv("GALLERY_PATH", "manual_test/db/model2_gallery.json")
T_LOW = float(os.getenv("T_LOW", "0.63"))
T_HIGH = float(os.getenv("T_HIGH", "0.70"))
GAP_MIN = float(os.getenv("GAP_MIN", "0.03"))
MIN_LAP_VAR = float(os.getenv("MIN_LAP_VAR", "15.0"))

app = FastAPI(title="Cattle Muzzle Open-Set Biometric API", version="1.0.0")
lock = threading.Lock()
device = "cuda" if torch.cuda.is_available() else "cpu"


def apply_clahe(img: Image.Image) -> Image.Image:
    lab = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_ch = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    return Image.fromarray(cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2RGB))


preprocess = transforms.Compose([
    apply_clahe,
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

model = MobileNetMuzzleEmbeddingNet(
    backbone="mobilenet_v2", embedding_dim=128, dropout_rate=0.0, pretrained=False
).to(device)
ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.eval()

gallery: dict = {}
if os.path.exists(GALLERY_PATH):
    with open(GALLERY_PATH, "r", encoding="utf-8") as f:
        gallery = json.load(f)


def decode_and_check(raw: bytes, enforce_quality: bool = True):
    try:
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}")
    rgb = np.array(pil)
    gray_224 = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (224, 224))
    lap_var = float(cv2.Laplacian(gray_224, cv2.CV_64F).var())
    brightness = float(gray_224.mean())
    h, w = rgb.shape[:2]
    passed = lap_var >= MIN_LAP_VAR and 25.0 <= brightness <= 230.0 and min(h, w) >= 80
    if enforce_quality and not passed:
        raise HTTPException(
            status_code=422,
            detail={"error": "quality_gate_failed", "lap_var": round(lap_var, 2), "brightness": round(brightness, 1)},
        )
    return pil, {"passed": passed, "lap_var": round(lap_var, 2), "brightness": round(brightness, 1)}


@torch.no_grad()
def extract_embedding(pil: Image.Image) -> np.ndarray:
    x = preprocess(pil).unsqueeze(0).to(device)
    vec = model(x).cpu().numpy()[0].astype(np.float32)
    return vec / np.linalg.norm(vec)


@app.get("/health")
def health():
    return {"status": "ok", "device": device, "enrolled_ids": len(gallery)}


@app.post("/enroll")
async def enroll(entity_id: str = Form(...), file: UploadFile = File(...)):
    pil, quality = decode_and_check(await file.read(), enforce_quality=True)
    emb = extract_embedding(pil)
    with lock:
        gallery.setdefault(entity_id, []).append({"filename": file.filename, "embedding": emb.tolist()})
        os.makedirs(os.path.dirname(GALLERY_PATH) or ".", exist_ok=True)
        with open(GALLERY_PATH, "w", encoding="utf-8") as f:
            json.dump(gallery, f)
    return {"entity_id": entity_id, "templates": len(gallery[entity_id]), "quality": quality}


@app.post("/identify")
async def identify(file: UploadFile = File(...), quality_gate: bool = Form(True)):
    pil, quality = decode_and_check(await file.read(), enforce_quality=quality_gate)
    q = extract_embedding(pil)
    if not gallery:
        return {"decision": "EMPTY_GALLERY", "predicted_id": "UNKNOWN", "quality": quality}
    ranked = sorted(
        (
            (cid, max(float(q @ np.asarray(t["embedding"], dtype=np.float32)) for t in tmpls))
            for cid, tmpls in gallery.items()
        ),
        key=lambda x: x[1],
        reverse=True,
    )
    best_id, best_score = ranked[0]
    margin = best_score - (ranked[1][1] if len(ranked) > 1 else 0.0)
    if best_score < T_LOW:
        decision, pred = "UNKNOWN", "UNKNOWN"
    elif best_score >= T_HIGH and margin >= GAP_MIN:
        decision, pred = "CONFIDENT_MATCH", best_id
    else:
        decision, pred = "POSSIBLE_MATCH", best_id
    return {
        "decision": decision,
        "predicted_id": pred,
        "best_score": round(best_score, 4),
        "margin": round(margin, 4),
        "quality": quality,
        "top_matches": [{"id": cid, "score": round(sc, 4)} for cid, sc in ranked[:3]],
    }


@app.post("/verify")
async def verify(file_a: UploadFile = File(...), file_b: UploadFile = File(...), threshold: float = Form(0.50)):
    pil_a, qa = decode_and_check(await file_a.read(), enforce_quality=False)
    pil_b, qb = decode_and_check(await file_b.read(), enforce_quality=False)
    score = float(extract_embedding(pil_a) @ extract_embedding(pil_b))
    return {"same_individual": score >= threshold, "similarity": round(score, 4), "quality_a": qa, "quality_b": qb}
```

Run locally:
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

> Note: For multi-worker production serving (`--workers N`), replace the in-memory `gallery` dict + JSON file with **SQLite / PostgreSQL (`pgvector`) / FAISS** so workers never overwrite each other.

---

## 7. Dockerfile Blueprint (CPU Production Container)

```dockerfile
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch wheels first to keep image size small
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir opencv-python-headless numpy Pillow fastapi "uvicorn[standard]" python-multipart

COPY colab_model/ ./colab_model/
COPY manual_test/db/model2_gallery.json ./manual_test/db/model2_gallery.json
COPY api.py ./api.py

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
```

*(Using `opencv-python-headless` avoids GUI/X11 dependencies inside containers.)*

---

## 8. Monitoring & Operational Drift Checks

Track these metrics continuously after launch:
- **Retake / quality-gate rejection rate:** spikes indicate dirty lenses, harsh glare, or camera focus failure.
- **Decision distribution (`CONFIDENT_MATCH` / `POSSIBLE_MATCH` / `UNKNOWN`):** unexpected shifts signal uncalibrated thresholds, new lighting/season, or a new camera model.
- **Top-1 cosine score histogram & Top-1/Top-2 margin:** a shrinking margin as the gallery grows indicates threshold recalibration or extra enrollment templates are needed.
- **Latency p50 / p95 / p99:** split into decode, CLAHE, forward pass, and gallery search.
- **Human-in-the-loop review queue:** log `POSSIBLE_MATCH` cases so verified outcomes refine future thresholds and catch duplicates.

---

## 9. Privacy, Security & Gallery Lifecycle

- **Embeddings vs. raw images:** Store `128-D` templates separately from raw photos; encrypt backups at rest and serve APIs over TLS with authentication. Note that embeddings can still be sensitive identifiers (especially in human biometrics) — apply appropriate access control, retention limits, and consent policies.
- **Model-version tagging:** Always store `model_version` (e.g., `"cosface_physics_v1_clahe_224"`) and preprocessing config alongside templates. When upgrading models, re-embed raw archived enrollment photos into a **new** namespace before switching traffic.
- **Duplicate-enrollment check:** On `POST /enroll`, optionally run `/identify` first — if the image strongly matches an existing ID (`>= t_high`), warn the operator to prevent duplicate profiles.

---

## 10. Next Step: ONNX, Mobile & Rust Edge Deployment

For offline phones, Raspberry Pi, or ultra-low-footprint edge gateways without Python/PyTorch:
- Export `MobileNetMuzzleEmbeddingNet` to **ONNX** (`opset=17`, static `1x3x224x224` or dynamic batch) and verify cosine parity `>= 0.999` vs. PyTorch.
- Benchmark **FP16** and **INT8** quantization carefully — verify open-set EER does not regress on blurry/low-contrast samples.
- See [`Rust_AI_Conversion_and_Learning_Workflow.pdf`](Rust_AI_Conversion_and_Learning_Workflow.pdf) for the step-by-step roadmap to build a native Rust inference & matching service.
