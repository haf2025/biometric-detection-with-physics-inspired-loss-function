# Cattle Muzzle Open-Set Biometric Recognition

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-MobileNetV2-EE4C2C?logo=pytorch&logoColor=white)
![Loss](https://img.shields.io/badge/Loss-CosFace%20%2B%20Physics--Inspired-6f42c1)
![Task](https://img.shields.io/badge/Task-Open--Set%20Biometrics-0a7e6e)
![License](https://img.shields.io/badge/License-MIT-green)

Lightweight **open-set metric-learning biometric identification** for cattle using dermatoglyphic muzzle ridge patterns. Trained end-to-end on **MobileNetV2** with **CosFace + Physics-Inspired Loss (Hooke spring attraction + shifted Coulomb repulsion)** and **CLAHE** local contrast enhancement, producing **128-D L2-normalized embeddings** in a compact **9.35 MB FP32** checkpoint.

Add new animals instantly by storing 1–5 embeddings — **no retraining required** — and automatically reject unregistered animals as `UNKNOWN`.

---

## Key Highlights

- **Compact & Fast:** `2,387,840` trainable parameters, `9.35 MB` FP32 checkpoint (`colab_model/best_disjoint_cosface_physics.pth`), `14.64 ms/img` CPU / `9.15 ms/img` GPU on desktop benchmarks (and `24.73 ms/img` end-to-end incl. disk/CLAHE/matching in the validation kit).
- **True Open-Set Generalization:** Evaluated on strictly **identity-disjoint** splits (`188` train / `27` val / `53` test cattle — zero overlapping IDs).
- **Zero-Retraining Enrollment:** Enroll a new cow in milliseconds by appending its `128-D` unit vector(s) to the gallery database.
- **Built-In Quality Gating:** Rejects blurred, dark, overexposed, or low-resolution captures via Laplacian variance (`lap_var >= 15.0`) before matching or enrollment.
- **Self-Contained & Runnable Out of the Box:** Ships the trained PyTorch checkpoint, `93` curated unseen test images, pre-built gallery DB, CLI/interactive demo, and batch validator.

---

## Verified Benchmark Results

All splits follow [`dataset_splits/split_summary.json`](dataset_splits/split_summary.json): **268 cattle identities, 4,923 images** (`seed=42`):
- **Train:** `188` IDs / `3,537` images (`1,244` gallery, `2,293` probe)
- **Validation:** `27` IDs / `480` images (`170` gallery, `310` probe)
- **Test (unseen):** `53` IDs / `906` images (`323` gallery, `583` probe)

### 1. Unified CLAHE (`clip=2.0, grid=8x8`) `224x224` Benchmark
Source: [`docs/02_reference_vs_colab_model_comparison.md`](docs/02_reference_vs_colab_model_comparison.md) (53 unseen test cattle, 323 gallery / 583 probes; open-set impostors = 27 unseen val cattle / 480 images).

| Metric | **Model 2: Colab PyTorch (Bundled)** | Ref. Keras *(omitted)* |
| :--- | :---: | :---: |
| Checkpoint Size (FP32) / Params | **`9.35 MB`** / `2.39M` | `10.56 MB` / `2.62M` *(frozen backbone)* |
| Inference Latency (PC CPU / GPU) | **`14.64 ms`** / **`9.15 ms`** | `63.94 ms` / `48.77 ms` |
| 1:1 Verification — Impostor Mean Sim | **`0.0322 ± 0.1702`** | `0.2969 ± 0.2576` |
| 1:1 Verification — Decidability ($d'$) | **`4.3545`** | `3.2874` |
| 1:1 Verification — ROC AUC / EER | `98.15%` / `4.46%` | **`99.45%`** / **`3.70%`** |
| 1:1 Verification — TAR @ 1% / 0.1% FAR | **`94.25%`** / **`90.72%`** | `89.46%` / `77.02%` |
| 1:N Closed-Set `max_sim` Rank-1 / Rank-5 | **`97.94%`** / **`99.31%`** | `93.48%` / `99.31%` |
| 1:N Closed-Set `max_sim` MRR / Margin | **`0.9860`** / **`0.3709`** | `0.9606` / `0.1286` |
| 1:N Closed-Set `max_sim` 1:N EER / TAR@1%FAR | **`1.66%`** / **`97.94%`** | `2.91%` / `94.34%` |
| 1:N Closed-Set `max_sim + S-Norm200` Rank-1 / EER | **`98.28%`** / **`1.49%`** | `93.48%` / `2.61%` |
| 1:N Open-Set (`max_sim`) ROC AUC / EER | **`99.44%`** / **`3.31%`** | `97.18%` / `9.61%` |
| 1:N Open-Set @ `t=0.65` (DIR / CRR / FAR / Acc) | **`96.23%` / `97.71%` / `2.29%` / `96.90%`** | — |
| 1:N Open-Set @ `t=0.70` (DIR / CRR / FAR / Acc) | **`94.34%` / `99.58%` / `0.42%` / `96.71%`** | — |
| Quality-Gated (`lap_var >= 15.0`) Rank-1 | **`99.60%`** (`492/494`) | `95.75%` |
| Quality-Gated Open-Set AUC / EER | **`99.51%`** / **`2.11%`** | `98.17%` / `7.75%` |

> **Why S-Norm is NOT used for Open-Set rejection:** Symmetric score normalization boosts closed-set ranking (`97.94% -> 98.28%`), but hurts open-set `UNKNOWN` rejection (`99.44% -> 94.78%` AUC). Always use raw cosine **`max_sim`** for open-set thresholding.

### 2. Checkpoint Export Report (Original Colab Disjoint Test JSON)
Source: [`colab_model/final_disjoint_test_report.json`](colab_model/final_disjoint_test_report.json) (`best_disjoint_cosface_physics.pth`, `53` unseen test cattle, prior to the unified CLAHE `max_sim` evaluation protocol above):

| Evaluation Mode | Rank-1 | Rank-5 | ROC AUC | EER |
| :--- | :---: | :---: | :---: | :---: |
| `raw_1to1` | `98.11%` | `98.63%` | `97.67%` | `7.31%` |
| `template_1toN` | `93.48%` | `95.03%` | `98.87%` | `5.42%` |
| `top2_snorm_1toN` | `94.51%` | `99.31%` | `99.67%` | `1.42%` |

### 3. Curated Manual Validation Kit (`manual_test/sample_dataset/`)
Source: [`manual_test/results/manual_validation_report.json`](manual_test/results/manual_validation_report.json) (`10` enrolled cows, `30` known probes, `15` pre-enrollment unknown probes, `2` newly enrolled cows, `6` new-cow probes, `9` permanent unknown probes):

| Metric | **Model 2 (Colab PyTorch)** | Model 1 (Ref. Keras, archived) |
| :--- | :---: | :---: |
| Closed-Set Rank-1 / Rank-5 | **`100.0%`** / **`100.0%`** | `100.0%` / `100.0%` |
| Avg Top-1 to Top-2 Margin | **`0.4356`** | `0.1970` |
| Open-Set DIR / FRR / MisID | **`100.0%`** / **`0.0%`** / **`0.0%`** | `96.67%` / `3.33%` / `0.0%` |
| Open-Set CRR (Unknown Rejected) / FAR | **`100.0%`** / **`0.0%`** | `100.0%` / `0.0%` |
| Open-Set Overall Accuracy | **`100.0%`** | `97.78%` |
| Post-Enroll New Cow Rank-1 / DIR | **`100.0%`** / **`100.0%`** | `100.0%` / `100.0%` |
| Post-Enroll Permanent Unknown CRR | **`100.0%`** | `100.0%` |
| Avg Inference Latency | **`24.73 ms`** | `66.87 ms` |

Blur quality-gate check (`min_lap_var=15.0`): both blurry samples rejected (`cattle_5803_DSCF7181.jpg`: `lap_var=7.74`, `cattle_9736_DSCF8527.jpg`: `lap_var=3.00`).

### 4. Earlier Baseline Progression (`evaluation_outputs/physics_model_evaluation_results.json`)
Source: [`evaluation_outputs/physics_model_evaluation_results.json`](evaluation_outputs/physics_model_evaluation_results.json) (earlier local `physics_inspired_mobilenet`, epoch 12, checkpoint omitted):
- 1:1 Verification (unseen test): `ROC AUC = 0.9798`, `EER = 6.28%` (`th=0.3289`), `TAR@1%FAR = 87.77%`, `d' = 3.5443`, `separation_margin = 0.6294`
- 1:N Closed-Set (53 IDs, 583 probes): `Rank-1 = 93.65%`, `Rank-5 = 97.43%`, `MRR = 0.9525`, `avg_margin = 0.2858`
- 1:N Open-Set @ `1:1` EER threshold (`0.3289`): `DIR = 93.65%`, `FRR = 0.17%`, `CRR = 1.46%`, `FAR_open = 98.54%`, `overall_accuracy = 52.02%` — demonstrating why **CosFace + Physics-Inspired Loss**, **CLAHE**, and **calibrating thresholds specifically on `1:N max_sim`** are essential.

*(Note: Full baseline Keras JSON metrics are also archived in [`evaluation_outputs/biometric_evaluation_results.json`](evaluation_outputs/biometric_evaluation_results.json).)*

---

## What Tasks & Applications This Model Performs

### Core Capabilities
1. **Open-Set Identification (1:N + `UNKNOWN` Rejection):** Match a probe image against enrolled identities **and** reject unregistered individuals below `t_low` without retraining.
2. **Closed-Set 1:N Retrieval:** Rank enrolled identities by `max_sim` cosine similarity (or `S-Norm` for purely closed-set ranking tasks).
3. **1:1 Verification:** Answer *"Are these two photos the same individual?"* by thresholding direct cosine similarity `emb_a @ emb_b`.
4. **Instant Zero-Retraining Enrollment:** Add a new identity by saving 1–5 L2-normalized `128-D` templates (`~512 bytes` per template in `float32`).
5. **Image Quality Gating:** Screen out blurry (`lap_var < 15.0`), dark (`< 25.0`), overexposed (`> 230.0`), or low-resolution (`< 80px`) inputs prior to embedding extraction.

### Real-World Applications & Cross-Domain Reuse
The same embedding-engine pattern (`MobileNetV2` + `CLAHE` + `CosFace` + Hooke/Coulomb metric loss + `max_sim` open-set gallery) transfers directly to:
- **Livestock Registries & Insurance:** Fraud-resistant animal ID for claims, vaccinations, loans, dairy/beef traceability, and lost-animal recovery.
- **Wildlife Conservation:** Non-invasive photo-ID of individual nose/coat/fin/scar patterns without physical tags.
- **Human Biometrics:** Contactless texture biometrics (iris, palmprint, fingerprint ridge patches) and face verification templates.
- **Medical Imaging Retrieval:** Nearest-neighbor retrieval of dermatology lesions or retinal patches against reference cases.
- **Industrial Quality & Anti-Counterfeiting:** Surface fingerprint matching, micro-defect clustering, and anomaly rejection (`UNKNOWN` defect classes).
- **Person / Vehicle Re-Identification:** Cross-camera matching against dynamic watchlists and galleries.

---

## Quickstart (CLI Demo & Validation)

### 1. Install
```bash
git clone <your-repo-url>
cd <repo-folder>

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Run the Standalone Demo
No external dataset or Keras model is required. Model 2 runs immediately out of the box:

```bash
cd manual_test

# Identify an enrolled cow (expected: cattle_0200)
python demo_workflow.py identify --image sample_dataset/known_queries/cattle_0200/cattle_0200_DSCF3870.jpg

# Identify an unregistered stranger cow (expected: UNKNOWN)
python demo_workflow.py identify --image sample_dataset/unknown_queries/cattle_2740/cattle_2740_DSCF1546.jpg

# Test blur quality gate (expected: RETAKE_QUALITY_FAIL)
python demo_workflow.py identify --image sample_dataset/blurry_quality_test/cattle_5803_DSCF7181.jpg --quality-gate

# End-to-end two-image enrollment & re-recognition (use --db-dir to keep committed db/ untouched)
python demo_workflow.py --db-dir _demo_tmp_db init-db
python demo_workflow.py --db-dir _demo_tmp_db two-image-check \
  --existing-img sample_dataset/known_queries/cattle_0200/cattle_0200_DSCF3870.jpg \
  --new-img sample_dataset/new_cows_to_enroll/cattle_1800/enroll/cattle_1800_DSCF7535.jpg \
  --new-id cattle_1800 \
  --verify-img sample_dataset/new_cows_to_enroll/cattle_1800/probe/cattle_1800_DSCF7543.jpg

# Run batch validation (writes to _my_results/ instead of overwriting archived results/)
python validate_manual_set.py --results-dir _my_results
```

See [`manual_test/README.md`](manual_test/README.md) for interactive menu options and custom dataset testing.

---

## How to Use the Model in Your Own Python Project

### Exact Inference Contract
| Step | Specification |
| :--- | :--- |
| Model class | `MobileNetMuzzleEmbeddingNet(backbone="mobilenet_v2", embedding_dim=128, dropout_rate=0.0, pretrained=False)` in [`colab_model/model/model.py`](colab_model/model/model.py) |
| Checkpoint | `colab_model/best_disjoint_cosface_physics.pth` (key: `"model_state_dict"`, `strict=True`) |
| Preprocessing | RGB -> **CLAHE** (`clipLimit=2.0`, `tileGridSize=(8, 8)` on CIE LAB `L` channel) -> `Resize((224, 224))` -> `ToTensor()` -> ImageNet `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])` |
| Output | `128-D` `float32` **L2-normalized** embedding (`||e||_2 = 1.0`) |
| Gallery score | Multi-template **`max_sim`**: `max(q @ g for g in cow_templates)` |
| Thresholds | `t_low = 0.63`, `t_high = 0.70`, `gap_min = 0.03` |
| Quality gate | `cv2.Laplacian(gray_224, cv2.CV_64F).var() >= 15.0`, brightness `25–230`, min side `>= 80 px` |

### Minimal Copy-Paste Integration Snippet
```python
import sys
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, "colab_model")
from model.model import MobileNetMuzzleEmbeddingNet


def apply_clahe(img: Image.Image) -> Image.Image:
    lab = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_ch = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    return Image.fromarray(cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2RGB))


device = "cuda" if torch.cuda.is_available() else "cpu"
model = MobileNetMuzzleEmbeddingNet(
    backbone="mobilenet_v2", embedding_dim=128, dropout_rate=0.0, pretrained=False
).to(device)
ckpt = torch.load("colab_model/best_disjoint_cosface_physics.pth", map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.eval()

preprocess = transforms.Compose([
    apply_clahe,
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@torch.no_grad()
def embed(image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    x = preprocess(img).unsqueeze(0).to(device)
    vec = model(x).cpu().numpy()[0].astype(np.float32)
    return vec / np.linalg.norm(vec)


def identify(query_emb: np.ndarray, gallery: dict, t_low=0.63, t_high=0.70, gap_min=0.03):
    # gallery = {"cow_001": [emb1, emb2, ...], ...}
    ranked = sorted(
        ((cid, max(float(query_emb @ g) for g in embs)) for cid, embs in gallery.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    best_id, best_score = ranked[0]
    margin = best_score - (ranked[1][1] if len(ranked) > 1 else 0.0)
    if best_score < t_low:
        return "UNKNOWN", "UNKNOWN", best_score, margin
    if best_score >= t_high and margin >= gap_min:
        return "CONFIDENT_MATCH", best_id, best_score, margin
    return "POSSIBLE_MATCH", best_id, best_score, margin
```

---

## Deployment Procedure Overview

1. **Local CLI / Prototyping:** Use [`manual_test/demo_workflow.py`](manual_test/demo_workflow.py) with JSON galleries (`< 500` identities).
2. **REST API / Web App / Docker:** Wrap `embed()` + quality gate + `identify()` behind **FastAPI** (`POST /enroll`, `POST /identify`, `POST /verify`, `GET /health`) or **Streamlit**, containerize with `python:3.12-slim` + CPU PyTorch, and swap JSON for **SQLite + NumPy / FAISS / pgvector** at scale. Complete copy-paste blueprints are in [`docs/DEPLOYMENT_GUIDE.md`](docs/DEPLOYMENT_GUIDE.md).
3. **Edge / Mobile / Farm Chute:** Run the blur gate on a short burst of frames, pick the sharpest frame, export to **ONNX / TFLite (FP16/INT8)**, or port inference to **Rust (`ort` / `tract`)** for ultra-low-footprint edge binaries — see [`docs/Rust_AI_Conversion_and_Learning_Workflow.pdf`](docs/Rust_AI_Conversion_and_Learning_Workflow.pdf).

---

## Repository Structure

```text
.
├── colab_model/
│   ├── best_disjoint_cosface_physics.pth     # Primary FP32 PyTorch checkpoint (9.35 MB)
│   ├── final_disjoint_test_report.json       # Exported unseen-test benchmark metrics
│   ├── manifest.csv                          # 4,923-row identity-disjoint split manifest
│   └── model/
│       └── model.py                          # MobileNetMuzzleEmbeddingNet & PhysicsInspiredLoss
├── manual_test/
│   ├── biometric_engine.py                   # Standalone PyTorch engine (+ optional Keras) & quality gate
│   ├── demo_workflow.py                      # Interactive menu & CLI (init-db, identify, enroll, two-image-check)
│   ├── validate_manual_set.py                # Automated batch validator (closed/open/enroll/blur)
│   ├── README.md                             # Detailed demo & validation instructions
│   ├── db/                                   # Pre-built JSON gallery (model2_gallery.json) + archived model1 DB
│   ├── results/                              # Archived validation JSON & per-image CSV
│   └── sample_dataset/                       # 93 curated unseen cattle muzzle test images
├── dataset_splits/                           # Identity-disjoint train/val/test ID lists & split_summary.json
├── evaluation_outputs/                       # Historical reference Keras & local PI-MobileNet JSON metrics
├── docs/
│   ├── 01_technical_concepts_and_architecture_guide.md
│   ├── 02_reference_vs_colab_model_comparison.md
│   ├── DEPLOYMENT_GUIDE.md                   # End-to-end production deployment guide
│   ├── Cattle_Biometric_Model_Concepts_Explained.pdf
│   └── Rust_AI_Conversion_and_Learning_Workflow.pdf
├── split_and_evaluate.py                     # Optional historical dataset-splitting & reference evaluator CLI
├── requirements.txt                          # Minimal runtime deps + optional deployment/export groups
├── LICENSE                                   # MIT License
├── .gitignore
└── README.md
```

---

## Documentation & Reading

- **[Deployment Guide (`docs/DEPLOYMENT_GUIDE.md`)](docs/DEPLOYMENT_GUIDE.md):** Integrating, calibrating thresholds, FastAPI/Docker blueprints, scaling galleries, chute pipelines, monitoring, and template privacy.
- **[Technical Concepts & Architecture (`docs/01_technical_concepts_and_architecture_guide.md`)](docs/01_technical_concepts_and_architecture_guide.md):** Open-set metric learning, MobileNetV2 rationale, CLAHE, CosFace, Hooke/Coulomb physics-inspired loss, $P \times K$ sampling, and S-Norm.
- **[Reference vs. Colab Model Comparison (`docs/02_reference_vs_colab_model_comparison.md`)](docs/02_reference_vs_colab_model_comparison.md):** Full ablation and error-analysis comparison across frozen vs. fine-tuned models.
- **[Concepts Explained PDF (`docs/Cattle_Biometric_Model_Concepts_Explained.pdf`)](docs/Cattle_Biometric_Model_Concepts_Explained.pdf):** Illustrated conceptual reference.
- **[Rust AI Conversion & Learning Workflow PDF (`docs/Rust_AI_Conversion_and_Learning_Workflow.pdf`)](docs/Rust_AI_Conversion_and_Learning_Workflow.pdf):** Roadmap for converting this PyTorch model into an ONNX + Rust edge inference service.

---

## Dataset & Omitted Files Note

- **Full dataset not bundled:** The full **BeefCattle Muzzle Individualized** dataset (`268` identities, `4,923` images) is excluded due to size and third-party distribution considerations. Download it separately if you wish to retrain or reproduce splits with the optional utility [`split_and_evaluate.py`](split_and_evaluate.py) (`python split_and_evaluate.py --data-dir ./BeefCattle_Muzzle_Individualized --split-only`).
- **Curated sample included:** `93` unseen test images are bundled in `manual_test/sample_dataset/` so the CLI demo and validator work immediately.
- **Omitted checkpoints:** Legacy baseline weights (the frozen Keras reference model `model1_ref` and the earlier local `best_physics_model.pth`) are intentionally excluded to keep the repository lean and focused on the best PyTorch model (`colab_model/best_disjoint_cosface_physics.pth`). Their historical evaluation reports remain in `evaluation_outputs/` and `manual_test/results/`.
- **Optional `model1_ref` support:** `manual_test/biometric_engine.py` skips Model 1 automatically when its checkpoint or `keras` is missing — no code changes required.
