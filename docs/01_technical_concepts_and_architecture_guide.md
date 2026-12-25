# Livestock Muzzle Biometric Identification — Complete Technical & Conceptual Guide

This document explains every architecture choice, preprocessing step, training mechanism, physics-inspired loss formulation, matching rule, and biometric evaluation metric used in this project, written as an end-to-end technical reference before moving to student distillation and multi-species expansion.

---

## 1. Core Problem Formulation: Open-Set Metric Learning

A livestock biometric system must recognize animals that were **never seen during training** (for example, a farmer enrolls a brand-new cow in the field without retraining the neural network).

### Why Standard Classification Fails
* A standard $N$-class classifier (e.g., `Linear(1280, 188)` + Cross-Entropy) hardcodes 188 fixed output slots. Adding cow #189 requires modifying and retraining the network.
* Instead, we formulate this as **open-set metric learning**:
  1. The neural network acts purely as an **embedding extractor** $f_\theta(x) \in \mathbb{R}^d$ (here $d = 128$).
  2. Outputs are **L2-normalized** onto the unit hypersphere:
     $$e = \frac{f_\theta(x)}{\|f_\theta(x)\|_2}, \quad \|e\|_2 = 1$$
  3. **Enrollment** means passing 3–5 good muzzle photos of a new animal through $f_\theta$ and saving its embedding vectors alongside its permanent tag/database ID.
  4. **Identification** compares a new query embedding $q$ against stored gallery embeddings $\{g_i\}$ using **cosine similarity** (which equals the dot product when both vectors have unit norm):
     $$\text{sim}(q, g) = q \cdot g = \cos(\theta) \in [-1, 1]$$
  5. Euclidean distance on the unit hypersphere is directly tied to cosine similarity:
     $$\|q - g\|_2^2 = \|q\|_2^2 + \|g\|_2^2 - 2(q \cdot g) = 2 - 2\cos(\theta)$$
     So maximizing cosine similarity is mathematically identical to minimizing Euclidean distance on the unit sphere.

---

## 2. MobileNet Architecture Comparison (V1 vs. V2 vs. V3) & Why V2 Suits Here

Because the final system targets mobile/edge inference on mid-range phones (target latency $< 300\text{ ms}$, quantized size $< 15\text{ MB}$), the backbone must extract fine ridge-and-bead dermatoglyphic muzzle textures with minimal compute.

### How MobileNets Reduce Compute: Depthwise Separable Convolutions
A standard $3\times 3$ convolution with $C_{\text{in}}$ input channels and $C_{\text{out}}$ output channels costs $3 \cdot 3 \cdot C_{\text{in}} \cdot C_{\text{out}}$ multiply-adds per spatial pixel. MobileNet splits this into two steps:
1. **Depthwise convolution:** one $3\times 3$ spatial filter per input channel ($9 \cdot C_{\text{in}}$).
2. **Pointwise ($1\times 1$) convolution:** mixes channels linearly ($C_{\text{in}} \cdot C_{\text{out}}$).

This cuts computation and parameter count by roughly $8\times$ to $9\times$.

### Architectural Comparison

| Backbone | Key Building Blocks | Width / Params (Backbone) | Strengths | Weaknesses for Muzzle Biometrics |
| :--- | :--- | :--- | :--- | :--- |
| **MobileNetV1** | Plain stacked depthwise + pointwise convs, ReLU6 | ~4.2M (with classifier), ~3.2M features | Very simple, fast, supported everywhere | No residual skip connections; deeper layers lose fine local ridge detail and suffer weaker gradient flow during fine-tuning. |
| **MobileNetV2** | **Inverted residuals + linear bottlenecks** (expand $1\times1$ → depthwise $3\times3$ → linear project $1\times1$ + skip connection) | **~2.22M features** (2.39M total w/ 128-D head; **9.35 MB** FP32) | Skip connections preserve spatial texture signals; linear bottlenecks prevent ReLU from destroying low-dimensional channel information; mature PyTorch/ONNX/TFLite support. | Slightly heavier than V3-Small (~2x ops), no squeeze-and-excitation attention. |
| **MobileNetV3-Small** | Inverted residuals + **Squeeze-and-Excitation (SE)** + **Hard-Swish** | ~1.5M–2.5M | Extremely low latency for budget phones; good candidate for the **distilled student** model. | Lower spatial/channel capacity (`576` final feature channels vs `1280` in V2), risks dropping fine ridge discrimination as a teacher. |
| **MobileNetV3-Large** | Same V3 blocks, deeper/wider | ~4.2M features (`960` final channels) | Strong ImageNet accuracy, SE channel attention. | Hard-Swish and SE blocks occasionally face INT8 quantization sensitivity or uneven mobile delegate ops compared to V2's ReLU6. |

### Why MobileNetV2 Suits This Task Best
1. **Linear Bottlenecks Preserve Fine Texture:** Muzzle identification relies on subtle, low-contrast bead/ridge patterns. ReLU6 collapses negative values to zero; MobileNetV2 keeps the projection layer inside each block *linear* (no ReLU), preserving information across layers.
2. **Inverted Residual Skip Connections:** Shortcutting between narrow bottleneck tensors helps gradients reach early spatial layers when unfreezing and fine-tuning on muzzle crops.
3. **`1280`-D Pre-Pool Feature Map:** At `224x224` input, MobileNetV2 ends with a `7 x 7 x 1280` tensor, giving rich channel capacity before `AdaptiveAvgPool2d((1,1))` and linear projection to `128-D`.
4. **Deployment Predictability:** Every mobile runtime (TFLite, NNAPI, ONNX Runtime Mobile, Core ML) heavily optimizes standard MobileNetV2 `Conv + BN + ReLU6` blocks, making it both a strong **Phase-1 teacher** and an easy quantization target.

### Embedding Head Design
In [`colab_model/model/model.py`](../colab_model/model/model.py):
```text
RGB (224x224x3)
  -> MobileNetV2 .features (output: B x 1280 x 7 x 7)
  -> AdaptiveAvgPool2d((1, 1)) -> Flatten (B x 1280)
  -> Dropout(p=0.3 during training)
  -> Linear(1280 -> 128)
  -> L2 Normalization (p=2, dim=1) -> 128-D unit vector
```
*(Note: `Livestock_Muzzle_Biometric_Model_Development_Guide_v2.pdf` (external reference guide, not bundled) also recommends testing `BatchNorm1d(128)` before L2-normalization and benchmarking `256-D` vs `128-D` in controlled ablations.)*

---

## 3. ImageNet Pretraining & Why Fine-Tuning Matters

### What ImageNet Pretraining Is
**ImageNet-1K** contains ~1.28 million natural images across 1,000 object categories. Initializing MobileNetV2 with ImageNet weights gives the network pre-learned low-level and mid-level visual filters:
* **Early layers:** edge detectors, Gabor-like orientation filters, dot/blob detectors, local contrast gradients.
* **Deep layers:** object parts and semantic textures (fur, eyes, wheels, etc.).

### Frozen Backbone vs. End-to-End Fine-Tuning
* **If you freeze the backbone** (which happened in the reference Keras model `cow_muzzle_embedding_model (1).keras`, omitted from the public repo), the convolutional layers only output generic "cow nose / animal face" features optimized for distinguishing a cow from a car or dog—not Cow A's ridge pattern from Cow B's ridge pattern. As a result, different cows still produce high cosine similarity (`0.30` pairwise mean, `0.81` max-gallery mean).
* **If you fine-tune the backbone** (Stage A: freeze backbone and warm up the linear head; Stage B: unfreeze all layers with a 10x smaller backbone learning rate, e.g., `5e-5` vs `5e-4`), the deep MobileNetV2 filters re-specialize from generic object semantics to **individual muzzle ridge geometry**, collapsing unrelated-cow similarity toward `0.03`.

---

## 4. Preprocessing: ImageNet Normalization & CLAHE

### A. Resizing & Normalization (`224x224` + ImageNet Stats)
PyTorch `torchvision` MobileNetV2 pretrained weights expect RGB tensors scaled to `[0, 1]` and standardized per channel with ImageNet statistics:
$$\text{mean} = [0.485, 0.456, 0.406], \quad \text{std} = [0.229, 0.224, 0.225]$$
*(In contrast, TensorFlow/Keras MobileNetV2 expects `[-1, 1]` via `x / 127.5 - 1.0`. Mixing normalization conventions at inference silently degrades embeddings.)*

### B. CLAHE (Contrast Limited Adaptive Histogram Equalization)
Farm and feedyard muzzle photos suffer from harsh shadows, wet specular glare, overcast flatness, and uneven illumination.
* **Global Histogram Equalization** stretches contrast across the whole image at once, which washes out bright areas and blows up dark backgrounds.
* **CLAHE** operates locally:
  1. Convert RGB → **CIE LAB** color space (`L` = luminance/brightness, `A` & `B` = color channels). Keeping `A` and `B` untouched preserves natural skin/hair color without color shifts.
  2. Divide the `L` channel into an `8 x 8` grid of local tiles (`tileGridSize=(8, 8)`).
  3. Compute the brightness histogram inside each tile, **clip** histogram bins above `clipLimit=2.0` (redistributing clipped counts uniformly so flat regions don't amplify camera sensor noise), and equalize each tile.
  4. Bilinearly interpolate across tile boundaries to eliminate block seams, then convert LAB → RGB.
* **Why it helps muzzle biometrics:** The ridge-and-bead pattern is defined by tiny local luminance valleys and peaks. CLAHE boosts local ridge contrast regardless of whether the cow is in shade or sunlight. In our verification on the Colab model, CLAHE cut unseen test 1:1 EER from `6.10%` → **`4.46%`** and open-set EER from `7.44%` → **`3.31%`**.

### C. Safe vs. Unsafe Augmentations
* **Safe:** small rotations ($\pm 10^\circ\text{–}15^\circ$), mild brightness/contrast jitter, mild blur/JPEG noise, small occlusion patches.
* **Unsafe:** horizontal flips and heavy elastic warps. A muzzle print's left-vs-right asymmetry and ridge topology are biometric identifiers; flipping a cow's muzzle horizontally makes it look like a *different* cow unless explicitly validated.

---

## 5. Metric-Learning Loss Functions: CosFace + Physics-Inspired Loss

### Why Standard Losses Have Limitations
* **Standard Softmax / Cross-Entropy:** separates training classes linearly, but does not enforce a strict angular margin or compact intra-class radius on the hypersphere.
* **Contrastive / Triplet Loss:** only sees pairs or triplets inside the current mini-batch, giving sparse gradients if many pairs already satisfy the margin $m$.

### A. CosFace (Large Margin Cosine Loss)
CosFace turns classification over the $C_{\text{train}} = 188$ training cows into angular metric learning on the unit hypersphere:
* Normalize both the embedding $e_i$ and each class weight prototype $W_j$ so $\cos(\theta_j) = W_j^T e_i$.
* Subtract an additive cosine margin $m > 0$ from the *true* class cosine similarity and scale by temperature $s$:
  $$\mathcal{L}_{\text{CosFace}} = -\log \frac{e^{s(\cos(\theta_{y_i}) - m)}}{e^{s(\cos(\theta_{y_i}) - m)} + \sum_{j \neq y_i} e^{s\cos(\theta_j)}}$$
* **What it does:** Forces every sample of Cow $y_i$ to be closer to $W_{y_i}$ than to every other cow by at least margin $m$ in cosine space, giving strong, dense gradients against **all 188 training identities** in every single step.

### B. Physics-Inspired Metric-Learning Loss (Hooke's Law + Shifted Coulomb's Law)
While CosFace compares each image to learned **class centroids** $W_j$, the Physics-Inspired Loss operates directly on **image-to-image pairwise distances** inside each batch, modeling embeddings on the unit hypersphere as charged particles connected by springs:

1. **Attraction — Hooke's Spring Law (Same-Cow Pairs $P$):**
   $$\mathcal{L}_{\text{Hooke}} = \frac{1}{|P|} \sum_{(i,j) \in P} \frac{1}{2} k \, d_{ij}^2, \qquad d_{ij} = \|e_i - e_j\|_2$$
   * **Physical meaning:** Two images of the same cow act like masses connected by a spring of stiffness $k$ with zero rest length.
   * **Gradient benefit:** Force $F = -\nabla U = -k d_{ij}$ is proportional to distance—outliers of the same cow get pulled back hard, while well-clustered pairs settle gently without fighting noisy gradients.

2. **Repulsion — Shifted, Softened Coulomb's Law (Different-Cow Pairs $N$):**
   $$\mathcal{L}_{\text{Coulomb}} = \frac{1}{|N|} \sum_{(i,j) \in N} \lambda \, \max\!\left(0,\; \frac{1}{d_{ij} + \epsilon} - \frac{1}{d_c + \epsilon}\right)$$
   * **Physical meaning:** Embeddings of *different* cows act like same-sign electric charges that repel when closer than cutoff distance $d_c$, and feel **zero force** once separated beyond $d_c$.
   * **Why each term matters:**
     * **Softening $\epsilon$ (e.g., $0.05$):** Raw $1/d$ explodes to $\infty$ (causing `NaN` gradients) if two different cows temporarily overlap at $d \approx 0$. Adding $\epsilon$ bounds both potential and gradient.
     * **Cutoff $d_c$ (e.g., $0.8\text{–}1.2$):** Pushing apart cows that are already nearly orthogonal ($d \approx \sqrt{2} \approx 1.414$) wastes capacity and destabilizes geometry. Subtracting $\frac{1}{d_c + \epsilon}$ ensures the potential reaches zero smoothly at $d = d_c$.
     * **Short-range hard-negative emphasis:** The repulsive force grows as $1/(d + \epsilon)^2$ as $d \to 0$. Look-alike cows (hard negatives) receive much stronger repulsion than moderately separated pairs, automatically carving out clean open-set margins!
     * **Self-pair exclusion (`~eye`) & L2-norm:** Excluding diagonal self-pairs ($i = j$) prevents pushing a sample away from itself; L2-normalization bounds $d \in [0, 2]$ so charges cannot "cheat" repulsion by flying to infinity.

3. **Why CosFace + Physics Loss Together Works Best:**
   * **CosFace** provides global class-level anchors across all 188 training identities (fast, stable convergence).
   * **Physics Loss** directly shapes local **image-to-image pairwise distances** inside the batch—especially enforcing tight spring clustering (`Hooke`) and strong hard-negative separation (`Coulomb`), which directly optimizes the exact cosine distance structure used at `1:1` and `1:N` test time.
   * *(Terminology note from Guide v2: describe this accurately as a **physics-inspired metric-learning loss**, not a Physics-Informed Neural Network / PINN, since there is no physical PDE governing muzzle patterns.)*

---

## 6. $P \times K$ Balanced Batch Sampling

If you sample a mini-batch of 64 images uniformly at random from 188 cattle:
* Many identities appear only **once** in that batch (contributing **0** positive pairs!).
* Cattle with more photos dominate the batch.

**$P \times K$ Sampling** solves this cleanly:
1. Pick $P$ distinct cattle identities uniformly at random (e.g., $P = 16$ or $24$).
2. Sample $K$ images for each chosen cow (e.g., $K = 4$ or $6$), yielding batch size $B = P \times K$.
3. **Guarantee:** Every batch contains exactly $P \cdot \binom{K}{2}$ positive pairs (for $P=16, K=4$: $16 \times 6 = 96$ positive pairs) and $\binom{P}{2} \cdot K^2$ negative pairs ($120 \times 16 = 1{,}920$ negative pairs), preventing class imbalance and ensuring Hooke & Coulomb gradients are non-zero on every step.

---

## 7. Gallery Matching Rules & Score Normalization (`S-Norm`)

Suppose Cow $c$ is enrolled with $M$ reference (gallery) embeddings $\{g_{c,1}, \dots, g_{c,M}\}$ and we receive a new query embedding $q$. How do we score $q$ against Cow $c$?

1. **Centroid (`centroid`):** Average the gallery vectors and re-normalize: $\bar{g}_c = \frac{\sum_m g_{c,m}}{\|\sum_m g_{c,m}\|_2}$, then score $q \cdot \bar{g}_c$.
   * *Pros:* 1 vector per animal (fastest lookup).
   * *Cons:* If a cow's gallery contains varied angles/lighting, the mean blurs out sharp view-specific matches (dropped Rank-1 to `93.65%` in our test).
2. **Multi-Template Maximum (`max_sim`):** Compute cosine similarity against every enrolled photo of Cow $c$ and take the maximum: $S_{\max}(q, c) = \max_m (q \cdot g_{c,m})$.
   * *Pros:* Works even when only 1 or 2 gallery photos match the query's angle/lighting. Achieved the best verified performance (**`97.94%` Rank-1**, **`99.44%` Open-Set AUC**, **`3.31%` Open-Set EER**).
   * *Cons:* Sensitive to a single bad/blurry gallery image (hence why a **blur quality gate at enrollment** is critical!).
3. **Top-$k$ Mean (`top2_mean`):** Average the top 2 highest similarities per cow. More noise-robust than `max_sim` if galleries are large, but slightly hurts when a cow only has 1 clean matching pose (`94.17%` Rank-1).
4. **Symmetric Score Normalization (`S-Norm` / Adaptive Top-$N$ S-Norm):**
   * *Motivation:* Some query photos (blurry, dark) or some gallery cows ("hubs") naturally produce higher or lower cosine scores against *everyone*.
   * *Formula:* Using an unlabeled reference **cohort** $C$ (e.g., training embeddings), compute the top-$K$ (e.g., top-200) similarity mean and std for both the probe $(\mu_q, \sigma_q)$ and the gallery template $(\mu_c, \sigma_c)$, and z-normalize symmetrically:
     $$S_{\text{S-Norm}}(q, c) = \frac{1}{2}\left(\frac{s(q,c) - \mu_q}{\sigma_q} + \frac{s(q,c) - \mu_c}{\sigma_c}\right)$$
   * *Key empirical finding from our verification:* S-Norm **improves closed-set ranking** (`max_sim`: `97.94% → 98.28%` Rank-1, `1.66% → 1.49%` 1:N EER), **but degrades open-set `UNKNOWN` rejection** (`99.44% → 94.78%` Open-Set AUC, `3.31% → 11.20%` EER) because subtracting $\mu_q$ rescales an unknown cow's best accidental match upward relative to its own cohort scores. **Use raw cosine `max_sim` for open-set thresholding.**

---

## 8. Data Splitting & Biometric Evaluation Protocols

### A. Split Protocols (Preventing Leakage)
* **Identity-Disjoint (Open-Set) Split — *Used in this dataset*:** Train (`188` cows), Validation (`27` cows), and Test (`53` cows) have **zero shared animal IDs**. Tests whether the model generalizes to *completely unseen animals*.
* **Session-Disjoint Split:** Same animals across time, where gallery is Day 1 and probe is Day $2+$. Tests temporal stability (scars, growth, dirt). *Not available in the Zenodo metadata.*
* **Cross-Device / Cross-Farm Split:** Different phones or farms between train and test. Tests resistance to camera/background shortcuts. *Needed in the upcoming farm pilot.*

### B. Three Biometric Testing Modes

| Test Mode | Question Answered | Key Metrics & Formulas |
| :--- | :--- | :--- |
| **Type 1: 1:1 Verification** | *"Do these two muzzle photos belong to the same cow?"* | **Genuine pairs** (same cow) vs **Impostor pairs** (different cows).<br>• **FAR (False Accept Rate):** $\frac{\text{Impostor pairs} \ge T}{\text{Total impostor pairs}}$ (security/fraud risk)<br>• **FRR (False Reject Rate):** $\frac{\text{Genuine pairs} < T}{\text{Total genuine pairs}}$ (usability friction)<br>• **EER (Equal Error Rate):** error where $\text{FAR}(T) = \text{FRR}(T)$ (lower = better)<br>• **TAR @ 1% FAR:** True Accept Rate ($1 - \text{FRR}$) when FAR is fixed at $1\%$<br>• **ROC AUC:** Area under TPR vs FPR curve ($100\%$ = perfect)<br>• **Decidability $d'$:** $\frac{|\mu_{\text{gen}} - \mu_{\text{imp}}|}{\sqrt{0.5(\sigma_{\text{gen}}^2 + \sigma_{\text{imp}}^2)}}$ (higher = cleaner separation) |
| **Type 2: 1:N Closed-Set Identification** | *"Assuming this cow IS enrolled, which ID in the gallery is it?"* | Every cow has `gallery` templates and `probe` queries.<br>• **Rank-1 Accuracy:** % of probes whose #1 highest-scoring match is the true ID.<br>• **Rank-5 Accuracy:** % of probes where the true ID is in the top 5 matches.<br>• **MRR (Mean Reciprocal Rank):** $\frac{1}{N}\sum \frac{1}{\text{rank}_i}$<br>• **Top-1 to Top-2 Margin:** $s_{\text{top1}} - s_{\text{top2}}$ (measures confidence gap over closest runner-up). |
| **Type 3: 1:N Open-Set Identification (`UNKNOWN` Rejection)** | *"Is this cow enrolled (and who is it), or is it an unregistered `UNKNOWN` animal?"* | Gallery = enrolled test cows (`53`); Queries = genuine test probes (`583`) + **unseen impostor cows** (`27` val cows, `480` imgs).<br>• **DIR (Detection & Identification Rate):** % of genuine probes both $\ge T$ **and** matched to the right cow.<br>• **FRR:** % of genuine probes wrongly rejected as `UNKNOWN` ($< T$).<br>• **MisID:** % of genuine probes $\ge T$ but matched to the wrong enrolled cow.<br>• **CRR (Correct Rejection Rate):** % of impostor probes correctly rejected as `UNKNOWN` ($< T$).<br>• **Open-Set FAR:** % of impostor probes wrongly accepted as an enrolled cow ($\ge T$). |

### C. Deployment Decision Logic & Quality Gate
Per Section 11–12 of the reference documents:
1. **Quality Gate (before embedding):** Compute Laplacian variance $\text{Var}(\nabla^2 I_{\text{gray}})$ on the `224x224` crop and brightness bounds. Reject blurry/dark shots for retake **before** matching so blurry probes cannot attract to blurry templates.
2. **Thresholding (calibrated on `val`, frozen before `test`):**
   * Score $\ge T_{\text{high}}$ (e.g., $\sim 0.70$) → **Confident Match**
   * $T_{\text{low}} \le \text{Score} < T_{\text{high}}$ (e.g., $0.63\text{–}0.70$) or small Top-1/Top-2 gap → **Possible Match (Confirm / Retake)**
   * Score $< T_{\text{low}}$ → **`UNKNOWN` (Offer Enrollment)**
