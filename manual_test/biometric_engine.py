"""
Cattle Muzzle Biometric Engine (Standalone PyTorch + Optional Reference Keras).

Primary model (bundled):
  - Model 2 (Colab PyTorch): colab_model/best_disjoint_cosface_physics.pth
      * 224x224 RGB, CLAHE(clip=2.0, grid=8x8) on LAB L-channel + ImageNet norm,
        fine-tuned MobileNetV2 + 1-layer head -> 128-D L2-norm

Optional comparison model (not bundled in the public repo):
  - Model 1 (Reference Keras): refference/.../cow_muzzle_embedding_model (1).keras
      * Loaded automatically only if the checkpoint file exists AND `keras` is installed.
      * 224x224 RGB, [-1, 1] rescaling, frozen MobileNetV2 + 2-layer head -> 128-D L2-norm

Each model maintains its own independent gallery database (embeddings from different
models are never mixed).
"""

import os
import sys
import json
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "colab_model"))
from model.model import MobileNetMuzzleEmbeddingNet


DEFAULT_MODEL1_PATH = os.path.join(
    PROJECT_ROOT, "refference", "cow_muzzle_embedding_model (1)", "cow_muzzle_embedding_model (1).keras"
)
DEFAULT_MODEL2_PATH = os.path.join(
    PROJECT_ROOT, "colab_model", "best_disjoint_cosface_physics.pth"
)
DEFAULT_DB_DIR = os.path.join(BASE_DIR, "db")

# Calibrated operating thresholds (max_sim cosine similarity against enrolled templates)
MODEL_CONFIGS = {
    "model1_ref": {
        "display_name": "Model 1 (Reference Keras - Frozen Backbone)",
        "t_low": 0.85,    # Below -> UNKNOWN
        "t_high": 0.90,   # >= t_high -> CONFIDENT MATCH; between -> POSSIBLE MATCH
        "gap_min": 0.02,  # Minimum Top-1 minus Top-2 score separation
    },
    "model2_colab": {
        "display_name": "Model 2 (Colab PyTorch - Fine-Tuned CosFace+Physics)",
        "t_low": 0.63,    # Validated 1:N EER operating point (0.6254 on val)
        "t_high": 0.70,   # High-precision operating point (0.42% open FAR on test vs val)
        "gap_min": 0.03,
    },
}


class ApplyCLAHE:
    """Applies CLAHE contrast enhancement on the L channel of CIE LAB."""

    def __init__(self, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def __call__(self, img: Image.Image) -> Image.Image:
        np_img = np.array(img)
        lab = cv2.cvtColor(np_img, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_clahe = self.clahe.apply(l_ch)
        lab_clahe = cv2.merge((l_clahe, a_ch, b_ch))
        return Image.fromarray(cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB))


def assess_image_quality(
    image_path: str,
    min_lap_var: float = 15.0,
    min_brightness: float = 25.0,
    max_brightness: float = 230.0,
    min_side_px: int = 80,
) -> Dict:
    """Checks blur (Laplacian variance at 224x224), brightness, and source resolution."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    bgr = cv2.imread(image_path)
    if bgr is None:
        raise ValueError(f"Could not decode image: {image_path}")

    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_224 = cv2.resize(gray, (224, 224))
    lap_var = float(cv2.Laplacian(gray_224, cv2.CV_64F).var())
    brightness = float(gray_224.mean())

    reasons = []
    if lap_var < min_lap_var:
        reasons.append(f"blurry (lap_var={lap_var:.2f} < {min_lap_var})")
    if brightness < min_brightness:
        reasons.append(f"too dark (brightness={brightness:.1f} < {min_brightness})")
    elif brightness > max_brightness:
        reasons.append(f"overexposed (brightness={brightness:.1f} > {max_brightness})")
    if min(w, h) < min_side_px:
        reasons.append(f"low resolution ({w}x{h} < {min_side_px}px)")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "lap_var": round(lap_var, 2),
        "brightness": round(brightness, 1),
        "width": int(w),
        "height": int(h),
    }


class DualBiometricEngine:
    """Manages Model 2 (PyTorch) and optional Model 1 (Keras) with isolated JSON galleries."""

    def __init__(
        self,
        model1_path: Optional[str] = DEFAULT_MODEL1_PATH,
        model2_path: str = DEFAULT_MODEL2_PATH,
        db_dir: str = DEFAULT_DB_DIR,
        device: Optional[str] = None,
        enable_model1: bool = True,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.db_dir = db_dir
        os.makedirs(self.db_dir, exist_ok=True)

        self.db_paths = {
            "model1_ref": os.path.join(self.db_dir, "model1_gallery.json"),
            "model2_colab": os.path.join(self.db_dir, "model2_gallery.json"),
        }

        print(f"[Engine] Loading models on device: {self.device} ...")
        # Model 1: Optional Reference Keras model (lazy-imported so Keras is not required)
        self.model1 = None
        self.model1_available = False
        self.model1_skip_reason: Optional[str] = None
        if not enable_model1:
            self.model1_skip_reason = "disabled by caller"
        elif model1_path and os.path.exists(model1_path):
            try:
                os.environ.setdefault("KERAS_BACKEND", "torch")
                import keras  # noqa: WPS433

                self.model1 = keras.models.load_model(model1_path)
                if hasattr(self.model1, "to"):
                    self.model1.to(self.device)
                if hasattr(self.model1, "eval"):
                    self.model1.eval()
                self.model1_available = True
            except ImportError:
                self.model1_skip_reason = "keras is not installed"
                print(
                    "[Engine] Note: Optional Reference Model 1 skipped (keras is not installed). "
                    "Running Model 2 (Colab PyTorch) only."
                )
            except Exception as exc:
                self.model1_skip_reason = str(exc)
                print(
                    f"[Engine] Note: Optional Reference Model 1 could not be loaded ({exc}). "
                    "Running Model 2 (Colab PyTorch) only."
                )
        else:
            self.model1_skip_reason = f"checkpoint not found: {model1_path}"
            print(
                "[Engine] Note: Optional Reference Model 1 checkpoint not found. "
                "Running Model 2 (Colab PyTorch) only."
            )

        self.active_models: List[str] = (
            ["model1_ref", "model2_colab"] if self.model1_available else ["model2_colab"]
        )

        # Model 2: Colab PyTorch (primary bundled model)
        if not os.path.exists(model2_path):
            raise FileNotFoundError(f"Model 2 checkpoint not found: {model2_path}")
        ckpt = torch.load(model2_path, map_location=self.device, weights_only=False)
        self.model2 = MobileNetMuzzleEmbeddingNet(
            backbone="mobilenet_v2", embedding_dim=128, dropout_rate=0.0, pretrained=False
        ).to(self.device)
        self.model2.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model2.eval()

        self.tf_model2 = transforms.Compose([
            ApplyCLAHE(clip_limit=2.0, tile_grid_size=(8, 8)),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.galleries: Dict[str, Dict[str, List[Dict]]] = {
            key: self._load_db(self.db_paths[key]) for key in self.active_models
        }
        print(f"[Engine] Ready. Active models: {', '.join(self.active_models)}")

    def _load_db(self, path: str) -> Dict[str, List[Dict]]:
        if not os.path.exists(path):
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_db(self, model_key: str) -> None:
        with open(self.db_paths[model_key], "w", encoding="utf-8") as f:
            json.dump(self.galleries[model_key], f, indent=2)

    def reset_databases(self) -> None:
        """Clears gallery databases for all active models."""
        for key in self.active_models:
            self.galleries[key] = {}
            self._save_db(key)

    def extract_embedding(self, image_path: str, model_key: str) -> Tuple[np.ndarray, float]:
        """Extracts a unit-norm 128-D embedding and returns (embedding, latency_ms)."""
        pil_img = Image.open(image_path).convert("RGB")
        t0 = time.perf_counter()

        if model_key == "model1_ref":
            if not self.model1_available:
                raise RuntimeError(
                    f"Model 1 (Reference Keras) is unavailable ({self.model1_skip_reason})."
                )
            arr = np.array(pil_img.resize((224, 224)), dtype=np.float32)
            inp = torch.tensor(arr[None, ...], device=self.device)
            with torch.no_grad():
                out = self.model1(inp).detach().cpu().numpy()[0]
        elif model_key == "model2_colab":
            tensor = self.tf_model2(pil_img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                out = self.model2(tensor).cpu().numpy()[0]
        else:
            raise ValueError(f"Unknown model_key: {model_key}")

        if self.device == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        norm = float(np.linalg.norm(out))
        if norm > 0:
            out = out / norm
        return out.astype(np.float32), round(latency_ms, 2)

    def enroll_cow(
        self,
        cow_id: str,
        image_paths: List[str],
        enforce_quality_gate: bool = True,
        min_lap_var: float = 15.0,
    ) -> Dict:
        """Enrolls 1 or more images under `cow_id` into all active model gallery DBs."""
        stored = []
        rejected = []

        for img_path in image_paths:
            q = assess_image_quality(img_path, min_lap_var=min_lap_var)
            if enforce_quality_gate and not q["passed"]:
                rejected.append({"image": img_path, "quality": q})
                continue

            abs_path = os.path.abspath(img_path)
            for model_key in self.active_models:
                emb, _ = self.extract_embedding(abs_path, model_key)
                entries = self.galleries[model_key].setdefault(cow_id, [])
                # Replace if same source path already stored for this cow_id
                entries = [e for e in entries if e["source_path"] != abs_path]
                entries.append({
                    "source_path": abs_path,
                    "filename": os.path.basename(abs_path),
                    "lap_var": q["lap_var"],
                    "embedding": emb.tolist(),
                })
                self.galleries[model_key][cow_id] = entries

            stored.append({"image": abs_path, "quality": q})

        if stored:
            for model_key in self.active_models:
                self._save_db(model_key)

        return {
            "cow_id": cow_id,
            "stored_count": len(stored),
            "rejected_count": len(rejected),
            "stored": stored,
            "rejected": rejected,
            "total_templates_for_cow": len(self.galleries["model2_colab"].get(cow_id, [])),
        }

    def _match_single_model(self, query_emb: np.ndarray, model_key: str, top_k: int = 3) -> Dict:
        gallery = self.galleries[model_key]
        cfg = MODEL_CONFIGS[model_key]

        if not gallery:
            return {
                "model": cfg["display_name"],
                "decision": "EMPTY_GALLERY",
                "predicted_id": "UNKNOWN",
                "best_score": 0.0,
                "margin": 0.0,
                "top_matches": [],
            }

        scores = []
        for cid, templates in gallery.items():
            sims = [float(np.dot(query_emb, np.asarray(t["embedding"], dtype=np.float32))) for t in templates]
            scores.append((cid, max(sims)))

        scores.sort(key=lambda x: x[1], reverse=True)
        best_id, best_score = scores[0]
        second_score = scores[1][1] if len(scores) > 1 else 0.0
        margin = best_score - second_score

        if best_score < cfg["t_low"]:
            decision = "UNKNOWN"
            predicted_id = "UNKNOWN"
        elif best_score >= cfg["t_high"] and margin >= cfg["gap_min"]:
            decision = "CONFIDENT MATCH"
            predicted_id = best_id
        else:
            decision = "POSSIBLE MATCH (Confirm / Retake)"
            predicted_id = best_id

        return {
            "model": cfg["display_name"],
            "decision": decision,
            "predicted_id": predicted_id,
            "top1_candidate": best_id,
            "best_score": round(best_score, 4),
            "second_score": round(second_score, 4),
            "margin": round(margin, 4),
            "thresholds": {"t_low": cfg["t_low"], "t_high": cfg["t_high"]},
            "top_matches": [{"cow_id": cid, "similarity": round(sc, 4)} for cid, sc in scores[:top_k]],
        }

    def identify_image(
        self,
        image_path: str,
        enforce_quality_gate: bool = False,
        min_lap_var: float = 15.0,
        top_k: int = 3,
    ) -> Dict:
        """Runs quality assessment + active model identification on one image."""
        q = assess_image_quality(image_path, min_lap_var=min_lap_var)

        if enforce_quality_gate and not q["passed"]:
            result: Dict = {
                "image_path": os.path.abspath(image_path),
                "quality": q,
                "quality_blocked": True,
                "active_models": list(self.active_models),
            }
            for model_key in self.active_models:
                result[model_key] = {"decision": "RETAKE_QUALITY_FAIL", "predicted_id": "RETAKE"}
            return result

        result = {
            "image_path": os.path.abspath(image_path),
            "quality": q,
            "quality_blocked": False,
            "active_models": list(self.active_models),
        }
        for model_key in self.active_models:
            emb, lat = self.extract_embedding(image_path, model_key)
            res = self._match_single_model(emb, model_key, top_k=top_k)
            res["latency_ms"] = lat
            result[model_key] = res

        return result

    def get_db_summary(self) -> Dict:
        return {
            "enrolled_cows": len(self.galleries["model2_colab"]),
            "cows": {
                cid: len(templates) for cid, templates in sorted(self.galleries["model2_colab"].items())
            },
        }
