# Reference Model vs. Colab Model — Detailed Comparative Analysis & Verification Report

This comparison evaluates the **Reference Keras Model** (`cow_muzzle_embedding_model (1).keras`, omitted from the public repo) against the newly trained **Colab PyTorch Model** ([`best_disjoint_cosface_physics.pth`](../colab_model/best_disjoint_cosface_physics.pth)) under identical dataset splits ([`manifest.csv`](../colab_model/manifest.csv): 268 cattle, 4,923 images) and unified evaluation protocols.

*(Where helpful, the earlier local PyTorch baseline `best_physics_model.pth` (omitted) is also shown to trace the progression.)*

---

## 1. Architecture, Training & Preprocessing Comparison

| Dimension | Reference Keras Model | Colab PyTorch Model | Key Difference & Impact |
| :--- | :--- | :--- | :--- |
| **Framework & File** | Keras (`cow_muzzle_embedding_model (1).keras`) | PyTorch (`best_disjoint_cosface_physics.pth`) | `9.35 MB` (.pth) vs `10.56 MB` (.keras) |
| **Backbone** | `mobilenetv2_1.00_224` (**2,257,984 params — ALL FROZEN**) | `torchvision.models.mobilenet_v2` (**all params fine-tuned**) | Reference never adapted conv filters to muzzle ridges; Colab fine-tuned end-to-end. |
| **Trainable Params** | `360,832` (head only) / `2,618,816` total | **`2,387,840`** (entire network) | Colab adapts spatial ridge detectors, not just the final linear projection. |
| **Embedding Head** | `GAP → Dense(256) → Dropout → Dense(128) → UnitNorm` | `GAP → Dropout → Linear(1280→128) → L2-Norm` | Simpler, faster 1-layer projection (`231k` fewer params). |
| **Embedding Dim** | `128-D` (L2-normalized) | `128-D` (L2-normalized, verified `norm=1.0`) | Identical embedding dimensionality. |
| **Input Preprocessing** | `224x224` RGB, `Rescaling(scale=1/127.5, offset=-1.0)` (`[-1, 1]`), **no CLAHE** | `224x224` RGB, **CLAHE (`clip=2.0, grid=8x8` on LAB L)** + ImageNet mean/std | CLAHE normalizes shadows/glare and sharpens ridge-and-bead contrast. |
| **Training Objective** | Frozen-backbone metric/embedding head | **CosFace + Physics-Inspired Loss (Hooke + Shifted Coulomb)** | CosFace gives global angular class margins; Hooke+Coulomb tightens pairs and repels hard negatives. |
| **CPU Latency (1 img)** | `63.94 ms` | **`14.64 ms`** (**4.37× faster**) | Clean PyTorch inference with 1-layer head. |
| **GPU Latency (1 img)** | `48.77 ms` | **`9.15 ms`** (**5.33× faster**) | Minimal runtime overhead. |

---

## 2. Test Type 1 — 1:1 Biometric Verification (Pairwise Cosine Similarity)

Evaluated using the exact same pair-generation protocol (`max_pairs=20,000`, `seed=42`) across **Seen Train (188 cows)**, **Validation (27 cows)**, and **Unseen Test (53 cows, 9,385 genuine pairs / 18,770 impostor pairs)**:

| Split & Metric | Reference Keras | Local PI-MobileNet | **Colab PyTorch (CLAHE 224)** | Delta (Colab vs Ref) |
| :--- | :---: | :---: | :---: | :---: |
| **Train — Genuine Mean** | `0.9095 ± 0.0812` | `0.6288 ± 0.2026` | `0.8823 ± 0.1105` | `-0.0272` |
| **Train — Impostor Mean** | `0.2943 ± 0.2580` | `0.0851 ± 0.1721` | **`0.0129 ± 0.1508`** | **`-0.2814` (near orthogonal)** |
| **Train — Decidability ($d'$)** | `3.2176` | `2.8932` | **`6.5757`** | **`+3.3581` (2.04×)** |
| **Train — ROC AUC / EER** | `99.29%` / `4.18%` | `96.42%` / `8.93%` | **`99.95%` / `0.91%`** | **`+0.66%` AUC / `-3.27%` EER** |
| **Val — Genuine / Imp Mean** | `0.9266` / `0.3056` | — | **`0.9228` / `0.0258`** | **`-0.2798` impostor** |
| **Val — Decidability ($d'$)** | `3.4974` | — | **`7.4084`** | **`+3.9110` (2.12×)** |
| **Val — ROC AUC / EER** | `99.67%` / `3.06%` | — | **`99.97%` / `0.59%`** | **`+0.30%` AUC / `-2.47%` EER** |
| **Test — Genuine Mean** | `0.9237 ± 0.0796` | `0.6921 ± 0.1857` | `0.8213 ± 0.1917` | `-0.1024` (blur tail) |
| **Test — Impostor Mean** | `0.2969 ± 0.2576` | `0.0627 ± 0.1691` | **`0.0322 ± 0.1702`** | **`-0.2647` (9.2× lower!)** |
| **Test — Separation Margin** | `0.6268` | `0.6294` | **`0.7892`** | **`+0.1624`** |
| **Test — Decidability ($d'$)** | `3.2874` | `3.5443` | **`4.3545`** | **`+1.0671`** |
| **Test — ROC AUC** | **`99.45%`** | `97.98%` | `98.15%` | `-1.30%` |
| **Test — EER** | **`3.70%`** (`th=0.7376`) | `6.28%` (`th=0.3289`) | `4.46%` (`th=0.3428`) | `+0.76%` |
| **Test — TAR @ 1% FAR** | `89.46%` | `87.77%` | **`94.25%`** | **`+4.79%`** |
| **Test — TAR @ 0.1% FAR** | `77.02%` | — | **`90.72%`** | **`+13.70%`** |

### Why Does Colab Have Higher `TAR@1%FAR` (`94.25%` vs `89.46%`) Yet Slightly Higher `1:1` EER (`4.46%` vs `3.70%`)?
* Look at the Reference Keras impostor distribution: **`0.2969 ± 0.2576`**. Because its frozen backbone compresses unrelated cows together with huge variance, impostor tail scores spill up into `0.75–0.90`, crippling **high-security operating points** (`TAR@0.1%FAR` drops to `77.02%`).
* Conversely, the Colab model pushes impostors tightly around **`0.0322`**, boosting `TAR@0.1%FAR` by **`+13.70%`**. Its only weakness on `1:1` is a left tail of genuine pairs (`gen_std=0.1917`) caused by **severely blurred test photos** (`cattle_5803_DSCF7181–7184`, `cattle_4820_DSCF7851`, `cattle_9736_DSCF8527`) where no ridge pattern exists—so the fine-tuned ridge model refuses to match them (`sim ≈ -0.19 to 0.08`), whereas the frozen ImageNet model still gives them `~0.8+` just for being "brown/grey snout shapes".

---

## 3. Test Type 2 — 1:N Closed-Set Identification (Unseen Test: 53 Cows, 323 Gallery / 583 Probes)

| Aggregation / Scoring Mode | Reference Keras | Local PI-MobileNet | **Colab PyTorch (CLAHE 224)** | Delta (Colab vs Ref) |
| :--- | :---: | :---: | :---: | :---: |
| **`max_sim` — Rank-1** | `93.48%` | `93.65%` | **`97.94%`** | **`+4.46%`** |
| **`max_sim` — Rank-5** | `99.31%` | `97.43%` | **`99.31%`** | `0.00%` |
| **`max_sim` — MRR** | `0.9606` | `0.9525` | **`0.9860`** | **`+0.0254`** |
| **`max_sim` — Top1–Top2 Margin** | `0.1286` | `0.2858` | **`0.3709`** | **`+0.2423` (2.88×)** |
| **`max_sim` — 1:N AUC / EER** | `99.68%` / `2.91%` | — | `99.55%` / **`1.66%`** | **`-1.25%` EER** |
| **`max_sim` — 1:N TAR @ 1% FAR** | `94.34%` | — | **`97.94%`** | **`+3.60%`** |
| **`max_sim + S-Norm200` — Rank-1** | `93.48%` | — | **`98.28%`** | **`+4.80%`** |
| **`max_sim + S-Norm200` — EER** | `2.61%` | — | **`1.49%`** | **`-1.12%` EER** |
| **`top2_mean` — Rank-1 / EER** | `92.28%` / `2.71%` | — | **`94.17%` / `1.73%`** | **`+1.89%` / `-0.98%`** |
| **`top2_mean + S-Norm200` — Rank-1 / EER** | `92.97%` / `2.58%` | — | **`94.51%` / `1.54%`** | **`+1.54%` / `-1.04%`** |
| **`centroid` — Rank-1 / Rank-5 / EER** | `91.25%` / `99.31%` / `3.01%` | — | **`93.65%`** / `95.03%` / `5.26%` | `+2.40%` Rank-1 |
| **Train (188 cows) `max_sim` Rank-1** | `87.79%` | `85.48%` | **`98.78%`** | **`+10.99%`** |
| **Val (27 cows) `max_sim` Rank-1** | `98.71%` | — | **`99.35%`** | **`+0.64%`** |

**Takeaway:** On unseen cattle `1:N` identification, Colab `max_sim` cuts Rank-1 errors by **more than two-thirds** (`6.52%` error → **`2.06%`** raw / **`1.72%`** with S-Norm200) and increases the Top-1-to-Top-2 confidence margin nearly **3×** (`0.1286 → 0.3709`).

---

## 4. Test Type 3 — 1:N Open-Set Identification & `UNKNOWN` Rejection

This is the **real-world insurance / farm gate**: unregistered animals must be rejected as `UNKNOWN`, not mis-assigned to an enrolled animal.

### Scenario A: Test Enrolled (53 cows, 583 probes) vs. Val Impostors (27 cows, 480 queries) — `max_sim`

| Metric / Operating Point | Reference Keras | **Colab PyTorch (CLAHE 224)** | Improvement |
| :--- | :---: | :---: | :--- |
| **Avg Genuine Max-Sim vs. Avg Impostor Max-Sim** | `0.9564` vs `0.8092` (**gap `0.1472`**) | **`0.8810` vs `0.4665` (gap `0.4145`)** | **2.82× wider separation** |
| **Open-Set ROC AUC** | `97.18%` | **`99.44%`** | **`+2.26%`** |
| **Open-Set EER** | `9.61%` (`th=0.8975`) | **`3.31%`** (`th=0.6417`) | **`-6.30%` (2.9× fewer errors)** |
| **At original `1:1` EER threshold** | `th=0.7376`: DIR `93.48%`, **CRR `13.12%`**, **FAR `86.88%`** | `th=0.4292`: DIR `97.77%`, CRR `42.08%`, FAR `57.92%` | Neither `1:1` EER th is high enough for `1:N` max-sim |
| **At Validation-calibrated `1:N` EER th** | — | `th=0.6254` (Val `1:N` EER): **DIR `96.23%`**, **CRR `94.58%`**, **FAR `5.42%`**, Acc `95.48%` | Strong without touching test set |
| **Optimal Balance Point** | `th=0.90`: DIR `87.82%`, CRR `91.67%`, FAR `8.33%`, Acc `89.56%`<br>`th=0.92`: DIR `84.56%`, CRR `98.54%`, FAR `1.46%`, Acc `90.87%` | **`th=0.65`: DIR `96.23%`, FRR `3.09%`, CRR `97.71%`, FAR `2.29%`, Acc `96.90%`**<br>**`th=0.70`: DIR `94.34%`, FRR `5.32%`, CRR `99.58%`, FAR `0.42%`, Acc `96.71%`** | At ~`1.5–2.3%` FAR, Colab keeps **+11.67% higher DIR** (`96.23%` vs `84.56%`)! |

### Scenario B: Large Gallery — Train Enrolled (188 cows, 2,293 probes) vs. Test Impostors (53 cows, 906 queries)

| Metric | Reference Keras | **Colab PyTorch (CLAHE 224)** |
| :--- | :---: | :---: |
| **Genuine Max-Sim vs. Impostor Max-Sim** | `0.9523` vs `0.8862` (gap `0.0661`) | **`0.9146` vs `0.5889` (gap `0.3257`)** |
| **Open-Set AUC** | `89.19%` | **`97.76%` (`+8.57%`)** |
| **Open-Set EER** | `17.98%` (`th=0.9240`) | **`6.31%` (`th=0.7817`)** |
| **At ~`7%` Open FAR** | `th=0.95` (FAR `3.20%`): DIR `65.11%` | `th=0.75` (**FAR `6.95%`**, CRR `93.05%`): **DIR `94.55%`**, Acc `94.12%` |

**Why Reference Collapses as Gallery Grows (`17.98%` Open-Set EER on 188 cows):** When an impostor takes the `max` over 188 cows, a frozen ImageNet backbone whose average impostor similarity is `0.30 ± 0.26` almost always finds at least one cow in 188 with similarity `~0.89`. Because the Colab model's impostor mean is near zero (`0.013–0.032`), taking the `max` over 188 cows still stays around `0.59`, preserving strong open-set rejection.

---

## 5. Quality-Gate & Error-Analysis Comparison (`Laplacian Variance >= 15.0` on 224x224)

Both models were also evaluated with the same blur quality gate (`lap_var >= 15.0`, retaining `47/53` cattle, `494/583` = `84.7%` test probes, `447/480` val impostors):

| Metric (Quality-Gated Test Set) | Reference Keras (`lap_var >= 15`) | **Colab PyTorch (`lap_var >= 15`)** |
| :--- | :---: | :---: |
| **1:N Closed-Set `max_sim` Rank-1** | `95.75%` (`100%` Rank-5) | **`99.60%` (`492/494`)** |
| **1:N Open-Set AUC (`test vs val`)** | `98.17%` | **`99.51%`** |
| **1:N Open-Set EER (`test vs val`)** | `7.75%` | **`2.11%`** |
| **At ~`99.3%` CRR (`< 1%` FAR)** | `th=0.92`: DIR `85.43%`, CRR `99.33%` | (Even ungated at `th=0.70`: DIR `94.34%`, CRR `99.58%`) |

*(Note: 6 cattle—including `cattle_9021` where all 10 photos have `lap_var 3.41–3.96`—had zero sharp gallery images; in production, the app quality gate rejects blurred enrollment shots at capture time.)*

---

## 6. How the Colab Model Achieved These Gains (Root-Cause Breakdown)

1. **Unfreezing & End-to-End Fine-Tuning of MobileNetV2:** Converted generic ImageNet object features into muzzle ridge-and-bead detectors, dropping random-cow similarity from `0.2969` → `0.0322`.
2. **CosFace + Physics-Inspired Loss Synergy:**
   * **CosFace** stabilized training across all 188 cattle identities using global angular class margins.
   * **Hooke Spring Attraction** compacted genuine clusters, while **Shifted Coulomb Repulsion** pushed close hard-negative cows apart—producing a **2.8× wider open-set gap** (`0.4145` vs `0.1472`) and **2.9× larger Top-1/Top-2 margin** (`0.3709` vs `0.1286`).
3. **CLAHE Local Contrast Enhancement (`clipLimit=2.0`):** Standardized shadow/glare variance across photos, which alone halved the Colab model's own open-set EER (`7.44% → 3.31%`) and lifted `1:N` Rank-1 (`96.74% → 97.94%`).
4. **Streamlined Single-Layer Projection + PyTorch Execution:** Cut parameter count (`2.62M → 2.39M`), checkpoint size (`10.56 MB → 9.35 MB`), and CPU inference time (**`63.94 ms → 14.64 ms`**).

---

## 7. Provisional Target Scorecard & Remaining Gates

| Provisional Target (PDF Sec. 10.5) | Colab Model (Ungated) | Colab Model (`lap_var >= 15`) | Status |
| :--- | :---: | :---: | :--- |
| **Open-set / Unseen Rank-1 ≥ 95%** | **`97.94%`** (`max_sim`) / `96.23%` DIR (`th=0.65`) | **`99.60%`** | **PASS** |
| **EER ≤ 3%** | **`1.66%`** (`1:N`), `3.31%` (Open-Set), `4.46%` (`1:1`) | **`2.11%`** (Open-Set) | **PASS on `1:N` & gated Open-Set**; `1:1` EER near target due to blur |
| **TAR ≥ 95% at 1% FAR** | **`97.94%`** (`1:N`), `94.25%` (`1:1`) | — | **PASS on `1:N`**, borderline on raw `1:1` |
| **Model size < 15 MB** | **`9.35 MB`** (FP32) | — | **PASS** (even before FP16/INT8) |
| **Latency < 300 ms (mid-range phone)** | `14.64 ms` PC CPU / `9.15 ms` GPU | — | **PC verified; phone benchmark pending export** |

### Required Before Moving to App Integration
1. Freeze [`colab_model`](../colab_model) with an explicit `preprocessing_config.json` (`CLAHE clip=2.0`, `224x224`, ImageNet norm, `max_sim`, `T_low ≈ 0.63`, `T_high ≈ 0.70`, `lap_var >= 15.0`).
2. Test **ONNX / TFLite (FP16 & INT8)** export parity and on-device latency.
3. Run **Cattle Student Distillation** (Phase 1 completion) and validate on **real multi-session / multi-phone farm images** before Phase 2–3 (goat/sheep teachers → shared student).
