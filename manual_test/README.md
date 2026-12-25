# Manual Testing & Demonstration Kit (`manual_test`)

This folder provides a ready-to-run demonstration and validation toolkit for **Model 2 (Colab PyTorch: `best_disjoint_cosface_physics.pth`)** on 93 curated unseen cattle muzzle images.

> **Optional Reference Model Note:** The baseline Keras model (`model1_ref`) is not included in the public repository. If the Keras checkpoint and `keras` package are absent, all scripts automatically skip Model 1 and run Model 2 seamlessly. Precomputed side-by-side comparison outputs are preserved in [`results/`](results/).

---

## 1. Folder Structure

```text
manual_test/
├── biometric_engine.py          # Core engine (PyTorch + optional Keras) + quality gate + JSON DBs
├── demo_workflow.py             # Interactive menu & CLI (identify, enroll, two-image-check)
├── validate_manual_set.py       # Batch accuracy validator across known/unknown/new/blur sets
├── README.md                    # This guide
├── db/                          # Persistent JSON galleries (model2_gallery.json; archived model1_gallery.json)
├── results/                     # Archived manual_validation_report.json & per-image CSV log
└── sample_dataset/              # Curated unseen cattle images (never seen in training)
    ├── enrolled_gallery/        # 10 unseen test cows (4 gallery images each = 40 images)
    ├── known_queries/           # 3 probe images per enrolled cow (30 images)
    ├── new_cows_to_enroll/      # 2 unseen cows (cattle_1800, cattle_2400) with enroll/ & probe/
    ├── unknown_queries/         # 3 unseen stranger cows (9 images, never enrolled)
    └── blurry_quality_test/     # 2 severely blurred images to test the blur quality gate
```

---

## 2. Environment Setup

From the repository root, create and activate a virtual environment and install dependencies:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
cd manual_test
```

Run all commands below from inside `manual_test/`.

---

## 3. How to Run the Demonstrations

### A. Initialize the Demo Gallery (10 Unseen Registered Cows)
Populates `db/model2_gallery.json` from `sample_dataset/enrolled_gallery/` (and `db/model1_gallery.json` only if the optional Keras model is installed):

```bash
python demo_workflow.py init-db
```

### B. Interactive Menu Mode
```bash
python demo_workflow.py
```
Menu options let you:
1. **Identify 1 Cow Image** (Model 2, plus optional Model 1 if installed)
2. **Enroll / Store a New Cow** (save 1+ photos into the gallery DB)
3. **Two-Image Check Mode** (check an existing cow + a new cow -> store the new cow -> re-recognize it)
4. **View Enrolled Cows**
5. **Reset Demo Gallery**
6. **Run Full Sample Validation & Accuracy Report**

### C. Direct CLI — Identify a Single Cow Image
Known enrolled cow:
```bash
python demo_workflow.py identify --image sample_dataset/known_queries/cattle_0200/cattle_0200_DSCF3870.jpg
```

Unregistered cow (should return `UNKNOWN`):
```bash
python demo_workflow.py identify --image sample_dataset/unknown_queries/cattle_2740/cattle_2740_DSCF1546.jpg
```

Blurry image with `--quality-gate` enabled (should block and request retake):
```bash
python demo_workflow.py identify --image sample_dataset/blurry_quality_test/cattle_5803_DSCF7181.jpg --quality-gate
```

### D. Direct CLI — Two-Image Check (Existing Cow + New Cow -> Store -> Recognize)
Use `--db-dir _demo_tmp_db` if you want to avoid modifying `db/model2_gallery.json`.

```bash
python demo_workflow.py two-image-check \
  --existing-img sample_dataset/known_queries/cattle_0200/cattle_0200_DSCF3870.jpg \
  --new-img sample_dataset/new_cows_to_enroll/cattle_1800/enroll/cattle_1800_DSCF7535.jpg \
  --new-id cattle_1800 \
  --verify-img sample_dataset/new_cows_to_enroll/cattle_1800/probe/cattle_1800_DSCF7543.jpg
```

Step-by-step flow:
1. **Step 1/4:** Checks Image 1 -> Recognizes `cattle_0200`.
2. **Step 2/4:** Checks Image 2 -> Rejects as `UNKNOWN` (not yet enrolled).
3. **Step 3/4:** Extracts embedding and **stores** Image 2 under `cattle_1800` (no retraining).
4. **Step 4/4:** Queries `--verify-img` (a different photo of `cattle_1800`) -> Recognizes `cattle_1800`.

*(Run `python demo_workflow.py init-db` anytime afterward to reset back to the original 10 cows.)*

### E. Direct CLI — Enroll Additional Photos Manually
```bash
python demo_workflow.py enroll --cow-id my_farm_cow_01 --images /path/to/photo1.jpg /path/to/photo2.jpg
```

---

## 4. How to Run Full Validation & See Accuracy

Run the automated batch benchmark across `known_queries/`, `unknown_queries/`, `new_cows_to_enroll/`, and `blurry_quality_test/` (pass `--results-dir` to avoid overwriting the archived baseline report in `results/`):

```bash
python validate_manual_set.py --results-dir _my_results
```

Validate your **own custom folder** (structured with `enrolled_gallery/<id>/`, `known_queries/<id>/`, `unknown_queries/<id>/`, and optionally `new_cows_to_enroll/<id>/enroll|probe/`):

```bash
python validate_manual_set.py --dataset /path/to/your_custom_dataset --results-dir _custom_results
```

### Understanding Output Metrics & Thresholds
* **Thresholds (`max_sim` cosine similarity):**
  * **Model 2 (Colab PyTorch):** `T_low = 0.63`, `T_high = 0.70`, `gap_min = 0.03`
  * **Model 1 (Optional Reference Keras):** `T_low = 0.85`, `T_high = 0.90`, `gap_min = 0.02`
  * Below `T_low` -> `UNKNOWN`; between `T_low` and `T_high` (or margin `< gap_min`) -> `POSSIBLE MATCH`; `>= T_high` with clean margin -> `CONFIDENT MATCH`.
* **Closed-Set Rank-1 / Rank-5:** Accuracy assuming the animal is in the gallery (`top1_candidate == true_id`).
* **Open-Set DIR:** Known cow correctly accepted **and** matched to its true ID.
* **Open-Set FRR:** Known cow wrongly rejected as `UNKNOWN`.
* **Open-Set CRR:** Unregistered cow correctly rejected as `UNKNOWN` (`100% - Open-Set FAR`).
* **Top-1 to Top-2 Margin:** Score gap between the best cow and second-best cow (larger = safer confidence).
* **Archived detailed results:** [`results/manual_validation_details.csv`](results/manual_validation_details.csv) and [`results/manual_validation_report.json`](results/manual_validation_report.json).
