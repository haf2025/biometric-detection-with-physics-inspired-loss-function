"""
Batch Validation Script for Model 2 (Colab PyTorch) and optional Model 1 (Reference Keras)
on manual_test/sample_dataset (or a custom dataset root).

Tests 3 stages cleanly in an isolated validation DB:
  Stage 1: Closed-Set Identification on enrolled cows (known_queries/)
  Stage 2: Open-Set UNKNOWN Rejection on unseen cows (unknown_queries/ + new_cows_to_enroll/*/probe/)
  Stage 3: Live Zero-Retraining Enrollment of new_cows_to_enroll/ -> Post-Enrollment Recognition

Saves JSON summary & per-image CSV log to manual_test/results/ (or --results-dir).
"""

import argparse
import csv
import json
import os
import shutil
import sys
from typing import Dict, List

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from biometric_engine import DualBiometricEngine, assess_image_quality


def list_images_by_cow(folder: str) -> List[tuple]:
    items = []
    if not os.path.isdir(folder):
        return items
    for cid in sorted(os.listdir(folder)):
        cdir = os.path.join(folder, cid)
        if not os.path.isdir(cdir):
            continue
        for fn in sorted(os.listdir(cdir)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                items.append((cid, os.path.join(cdir, fn)))
    return items


def run_validation(
    dataset_root: str = os.path.join(BASE_DIR, "sample_dataset"),
    results_dir: str = os.path.join(BASE_DIR, "results"),
    engine: DualBiometricEngine = None,
) -> Dict:
    os.makedirs(results_dir, exist_ok=True)
    tmp_db = os.path.join(BASE_DIR, "_validation_db_tmp")
    if os.path.exists(tmp_db):
        shutil.rmtree(tmp_db)

    # Create an engine pointed at tmp_db so user's interactive db/ stays untouched
    val_engine = DualBiometricEngine(db_dir=tmp_db)
    active_models = list(val_engine.active_models)

    gal_dir = os.path.join(dataset_root, "enrolled_gallery")
    known_dir = os.path.join(dataset_root, "known_queries")
    unk_dir = os.path.join(dataset_root, "unknown_queries")
    new_dir = os.path.join(dataset_root, "new_cows_to_enroll")
    blur_dir = os.path.join(dataset_root, "blurry_quality_test")

    # 1. Enroll initial gallery
    enrolled_cows = sorted(d for d in os.listdir(gal_dir) if os.path.isdir(os.path.join(gal_dir, d)))
    for cid in enrolled_cows:
        imgs = [
            os.path.join(gal_dir, cid, f)
            for f in sorted(os.listdir(os.path.join(gal_dir, cid)))
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        val_engine.enroll_cow(cid, imgs, enforce_quality_gate=True)

    known_items = list_images_by_cow(known_dir)
    unk_items = list_images_by_cow(unk_dir)

    new_enroll_items = []
    new_probe_items = []
    if os.path.isdir(new_dir):
        for cid in sorted(os.listdir(new_dir)):
            ep = os.path.join(new_dir, cid, "enroll")
            pp = os.path.join(new_dir, cid, "probe")
            if os.path.isdir(ep):
                imgs = [os.path.join(ep, f) for f in sorted(os.listdir(ep)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
                new_enroll_items.append((cid, imgs))
            if os.path.isdir(pp):
                for f in sorted(os.listdir(pp)):
                    if f.lower().endswith((".jpg", ".jpeg", ".png")):
                        new_probe_items.append((cid, os.path.join(pp, f)))

    # Pre-enrollment impostors = unknown_queries + new_cows_to_enroll probes
    pre_impostors = unk_items + new_probe_items

    rows = []
    metrics = {
        mk: {"cs_r1": 0, "cs_r5": 0, "lat": [], "margins": [], "dir": 0, "frr": 0, "misid": 0, "crr": 0, "far": 0}
        for mk in active_models
    }

    print("\n" + "=" * 82)
    print(f"STAGE 1 & 2: EVALUATING ON {len(known_items)} KNOWN PROBES + {len(pre_impostors)} UNKNOWN IMPOSTORS")
    print("=" * 82)

    for true_cid, img_path in known_items:
        res = val_engine.identify_image(img_path, enforce_quality_gate=False, top_k=5)
        for mk in active_models:
            m = res[mk]
            top_ids = [x["cow_id"] for x in m["top_matches"]]
            metrics[mk]["lat"].append(m["latency_ms"])
            metrics[mk]["margins"].append(m["margin"])
            if m["top1_candidate"] == true_cid:
                metrics[mk]["cs_r1"] += 1
            if true_cid in top_ids[:5]:
                metrics[mk]["cs_r5"] += 1

            if m["decision"] == "UNKNOWN":
                metrics[mk]["frr"] += 1
                outcome = "FALSE_REJECT"
            elif m["predicted_id"] == true_cid:
                metrics[mk]["dir"] += 1
                outcome = "CORRECT_ID"
            else:
                metrics[mk]["misid"] += 1
                outcome = "MISID"

            rows.append({
                "stage": "pre_enroll_known",
                "model": mk,
                "true_id": true_cid,
                "image": os.path.basename(img_path),
                "predicted_id": m["predicted_id"],
                "top1_candidate": m["top1_candidate"],
                "score": m["best_score"],
                "margin": m["margin"],
                "decision": m["decision"],
                "outcome": outcome,
                "latency_ms": m["latency_ms"],
            })

    for true_cid, img_path in pre_impostors:
        res = val_engine.identify_image(img_path, enforce_quality_gate=False, top_k=5)
        for mk in active_models:
            m = res[mk]
            metrics[mk]["lat"].append(m["latency_ms"])
            if m["decision"] == "UNKNOWN":
                metrics[mk]["crr"] += 1
                outcome = "CORRECT_UNKNOWN_REJECT"
            else:
                metrics[mk]["far"] += 1
                outcome = "FALSE_ACCEPT"

            rows.append({
                "stage": "pre_enroll_unknown",
                "model": mk,
                "true_id": f"UNKNOWN({true_cid})",
                "image": os.path.basename(img_path),
                "predicted_id": m["predicted_id"],
                "top1_candidate": m["top1_candidate"],
                "score": m["best_score"],
                "margin": m["margin"],
                "decision": m["decision"],
                "outcome": outcome,
                "latency_ms": m["latency_ms"],
            })

    # Stage 3: Enroll new_cows_to_enroll and re-test new_probe_items + permanent unknown_queries
    print("\n" + "=" * 82)
    print(f"STAGE 3: LIVE ENROLLMENT OF {len(new_enroll_items)} NEW COWS -> POST-ENROLLMENT VERIFICATION")
    print("=" * 82)
    for cid, imgs in new_enroll_items:
        er = val_engine.enroll_cow(cid, imgs, enforce_quality_gate=True)
        print(f"  Enrolled '{cid}' with {er['stored_count']} images (no retraining).")

    post_stats = {
        mk: {"new_dir": 0, "new_r1": 0, "unk_crr": 0}
        for mk in active_models
    }
    for true_cid, img_path in new_probe_items:
        res = val_engine.identify_image(img_path, enforce_quality_gate=False, top_k=5)
        for mk in active_models:
            m = res[mk]
            if m["top1_candidate"] == true_cid:
                post_stats[mk]["new_r1"] += 1
            if m["predicted_id"] == true_cid:
                post_stats[mk]["new_dir"] += 1
            rows.append({
                "stage": "post_enroll_new_cow",
                "model": mk,
                "true_id": true_cid,
                "image": os.path.basename(img_path),
                "predicted_id": m["predicted_id"],
                "top1_candidate": m["top1_candidate"],
                "score": m["best_score"],
                "margin": m["margin"],
                "decision": m["decision"],
                "outcome": "CORRECT_ID" if m["predicted_id"] == true_cid else "FAIL",
                "latency_ms": m["latency_ms"],
            })

    for true_cid, img_path in unk_items:
        res = val_engine.identify_image(img_path, enforce_quality_gate=False, top_k=5)
        for mk in active_models:
            m = res[mk]
            if m["decision"] == "UNKNOWN":
                post_stats[mk]["unk_crr"] += 1

    # Stage 4: Quality Gate check on blurry samples
    blur_results = []
    if os.path.isdir(blur_dir):
        for fn in sorted(os.listdir(blur_dir)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                bp = os.path.join(blur_dir, fn)
                q = assess_image_quality(bp, min_lap_var=15.0)
                blur_results.append({"image": fn, "passed": q["passed"], "lap_var": q["lap_var"], "reasons": q["reasons"]})

    n_k = len(known_items)
    n_u = len(pre_impostors)
    n_tot = n_k + n_u
    n_np = len(new_probe_items)
    n_pu = len(unk_items)

    summary = {
        "dataset": dataset_root,
        "active_models": active_models,
        "counts": {"enrolled_cows": len(enrolled_cows), "known_probes": n_k, "pre_unknown_probes": n_u, "newly_enrolled_cows": len(new_enroll_items), "new_cow_probes": n_np, "perm_unknown_probes": n_pu},
    }
    for mk in active_models:
        d = metrics[mk]
        ps = post_stats[mk]
        summary[mk] = {
            "closed_set_rank1_pct": round(d["cs_r1"] / n_k * 100, 2) if n_k else None,
            "closed_set_rank5_pct": round(d["cs_r5"] / n_k * 100, 2) if n_k else None,
            "avg_top1_top2_margin": round(float(np.mean(d["margins"])), 4) if d["margins"] else None,
            "open_set_DIR_pct": round(d["dir"] / n_k * 100, 2) if n_k else None,
            "open_set_FRR_pct": round(d["frr"] / n_k * 100, 2) if n_k else None,
            "open_set_MisID_pct": round(d["misid"] / n_k * 100, 2) if n_k else None,
            "open_set_CRR_unknown_rej_pct": round(d["crr"] / n_u * 100, 2) if n_u else None,
            "open_set_FAR_pct": round(d["far"] / n_u * 100, 2) if n_u else None,
            "open_set_overall_acc_pct": round((d["dir"] + d["crr"]) / n_tot * 100, 2) if n_tot else None,
            "post_enroll_new_cow_rank1_pct": round(ps["new_r1"] / n_np * 100, 2) if n_np else None,
            "post_enroll_new_cow_DIR_pct": round(ps["new_dir"] / n_np * 100, 2) if n_np else None,
            "post_enroll_perm_unknown_CRR_pct": round(ps["unk_crr"] / n_pu * 100, 2) if n_pu else None,
            "avg_latency_ms": round(float(np.mean(d["lat"])), 2) if d["lat"] else None,
        }
    summary["blur_quality_gate_test"] = blur_results

    json_path = os.path.join(results_dir, "manual_validation_report.json")
    csv_path = os.path.join(results_dir, "manual_validation_details.csv")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    shutil.rmtree(tmp_db, ignore_errors=True)

    # Pretty Print Comparison Table
    def _fmt(val, suffix="", decimals=2):
        if val is None:
            return "N/A"
        return f"{val:.{decimals}f}{suffix}"

    metric_specs = [
        ("Closed-Set Rank-1 Accuracy (%)", "closed_set_rank1_pct", "%", 2),
        ("Closed-Set Rank-5 Accuracy (%)", "closed_set_rank5_pct", "%", 2),
        ("Avg Top-1 to Top-2 Margin", "avg_top1_top2_margin", "", 4),
        ("Open-Set DIR (Known Correct ID %)", "open_set_DIR_pct", "%", 2),
        ("Open-Set FRR (False Reject %)", "open_set_FRR_pct", "%", 2),
        ("Open-Set CRR (Unknown Rejected %)", "open_set_CRR_unknown_rej_pct", "%", 2),
        ("Open-Set FAR (Unknown Accepted %)", "open_set_FAR_pct", "%", 2),
        ("Open-Set Overall Accuracy (%)", "open_set_overall_acc_pct", "%", 2),
        ("Post-Enroll New Cow Rank-1 (%)", "post_enroll_new_cow_rank1_pct", "%", 2),
        ("Post-Enroll New Cow DIR (%)", "post_enroll_new_cow_DIR_pct", "%", 2),
        ("Post-Enroll Unknown CRR (%)", "post_enroll_perm_unknown_CRR_pct", "%", 2),
        ("Avg Inference Latency (ms/img)", "avg_latency_ms", " ms", 2),
    ]
    labels = {"model1_ref": "MODEL 1 (Keras)", "model2_colab": "MODEL 2 (Colab)"}
    header = f"{'METRIC':<42} | " + " | ".join(f"{labels[mk]:>16}" for mk in active_models)
    sep_len = len(header)
    print("\n" + "=" * sep_len)
    print(header)
    print("-" * sep_len)
    for label, field, suffix, dec in metric_specs:
        cols = " | ".join(f"{_fmt(summary[mk][field], suffix, dec):>16}" for mk in active_models)
        print(f"{label:<42} | {cols}")
    print("=" * sep_len)
    print(f"Quality-gate test on blurry samples: {blur_results}")
    print(f"Saved summary JSON -> {json_path}")
    if rows:
        print(f"Saved per-image CSV -> {csv_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate Model 2 (and optional Model 1) on manual_test dataset")
    parser.add_argument("--dataset", default=os.path.join(BASE_DIR, "sample_dataset"))
    parser.add_argument("--results-dir", default=os.path.join(BASE_DIR, "results"))
    args = parser.parse_args()
    run_validation(dataset_root=args.dataset, results_dir=args.results_dir)
