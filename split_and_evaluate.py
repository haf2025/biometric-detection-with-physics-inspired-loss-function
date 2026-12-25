"""
Optional Historical Dataset-Splitting & Reference-Model Evaluation Utility.

Reproduces the identity-disjoint 70/10/20 split (Train=188, Val=27, Test=53, seed=42)
on the full BeefCattle Muzzle Individualized dataset (not bundled in this repo) and
optionally evaluates the omitted Keras reference model.

Examples:
    # Split only (no Keras required):
    python split_and_evaluate.py --data-dir ./BeefCattle_Muzzle_Individualized --split-only

    # Full split + reference Keras evaluation (requires `keras` + `scikit-learn` + checkpoint):
    python split_and_evaluate.py \
        --data-dir ./BeefCattle_Muzzle_Individualized \
        --model-path ./path/to/cow_muzzle_embedding_model.keras
"""

import argparse
import os
import json
import random
import time
from collections import defaultdict
import numpy as np
from PIL import Image
import torch

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def perform_dataset_split(data_dir, output_dir='dataset_splits', train_ratio=0.70, val_ratio=0.10, seed=42):
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Discover all cattle identity folders
    cattles = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    total_cattles = len(cattles)
    print(f"Discovered {total_cattles} cattle identities in {data_dir}")
    
    # Shuffle identities randomly with seed
    shuffled_cattles = list(cattles)
    random.shuffle(shuffled_cattles)
    
    n_train = int(round(total_cattles * train_ratio))
    n_val = int(round(total_cattles * val_ratio))
    n_test = total_cattles - n_train - n_val
    
    train_ids = sorted(shuffled_cattles[:n_train])
    val_ids = sorted(shuffled_cattles[n_train:n_train + n_val])
    test_ids = sorted(shuffled_cattles[n_train + n_val:])
    
    print(f"Identity-Disjoint Split: Train={len(train_ids)} ({len(train_ids)/total_cattles*100:.1f}%), "
          f"Val={len(val_ids)} ({len(val_ids)/total_cattles*100:.1f}%), "
          f"Test={len(test_ids)} ({len(test_ids)/total_cattles*100:.1f}%)")
    
    # Write identity lists
    with open(os.path.join(output_dir, 'train_identities.txt'), 'w') as f:
        f.write('\n'.join(train_ids) + '\n')
    with open(os.path.join(output_dir, 'val_identities.txt'), 'w') as f:
        f.write('\n'.join(val_ids) + '\n')
    with open(os.path.join(output_dir, 'test_identities.txt'), 'w') as f:
        f.write('\n'.join(test_ids) + '\n')
        
    # Build complete manifest and assign gallery / probe roles within each identity
    manifest_rows = []
    split_stats = {
        'train': {'identities': len(train_ids), 'total_images': 0, 'gallery_images': 0, 'probe_images': 0},
        'val': {'identities': len(val_ids), 'total_images': 0, 'gallery_images': 0, 'probe_images': 0},
        'test': {'identities': len(test_ids), 'total_images': 0, 'gallery_images': 0, 'probe_images': 0}
    }
    
    id_to_split = {}
    for cid in train_ids:
        id_to_split[cid] = 'train'
    for cid in val_ids:
        id_to_split[cid] = 'val'
    for cid in test_ids:
        id_to_split[cid] = 'test'
        
    for cid in cattles:
        split_name = id_to_split[cid]
        c_folder = os.path.join(data_dir, cid)
        imgs = sorted([f for f in os.listdir(c_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        
        # Partition into gallery (reference enrollment) and probe (query)
        # Biometric best practice: at least 3 images or ~35-40% as gallery
        n_imgs = len(imgs)
        n_gallery = max(2, min(n_imgs - 1, int(round(n_imgs * 0.35))))
        if n_imgs <= 3:
            n_gallery = 1
            
        for idx, img_name in enumerate(imgs):
            role = 'gallery' if idx < n_gallery else 'probe'
            rel_path = os.path.join(cid, img_name).replace('\\', '/')
            manifest_rows.append({
                'image_path': rel_path,
                'cattle_id': cid,
                'filename': img_name,
                'split': split_name,
                'role': role
            })
            split_stats[split_name]['total_images'] += 1
            if role == 'gallery':
                split_stats[split_name]['gallery_images'] += 1
            else:
                split_stats[split_name]['probe_images'] += 1
                
    # Save manifest CSV
    manifest_path = os.path.join(output_dir, 'manifest.csv')
    with open(manifest_path, 'w', encoding='utf-8') as f:
        f.write('image_path,cattle_id,filename,split,role\n')
        for r in manifest_rows:
            f.write(f"{r['image_path']},{r['cattle_id']},{r['filename']},{r['split']},{r['role']}\n")
            
    summary_path = os.path.join(output_dir, 'split_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump({
            'total_identities': total_cattles,
            'total_images': len(manifest_rows),
            'splits': split_stats,
            'split_ratios': {'train': train_ratio, 'val': val_ratio, 'test': 1.0 - train_ratio - val_ratio},
            'seed': seed
        }, f, indent=2)
        
    print(f"Manifest written to {manifest_path} ({len(manifest_rows)} images total)")
    print(f"Split Summary: {split_stats}")
    return manifest_rows, train_ids, val_ids, test_ids, split_stats

def extract_all_embeddings(model, manifest_rows, data_dir, batch_size=64, device='cuda'):
    print(f"\nExtracting embeddings for all {len(manifest_rows)} images using {device}...")
    t0 = time.time()
    
    embeddings = {}
    
    # Process in batches
    for i in range(0, len(manifest_rows), batch_size):
        batch_rows = manifest_rows[i:i + batch_size]
        batch_tensors = []
        valid_rows = []
        for r in batch_rows:
            p = os.path.join(data_dir, r['cattle_id'], r['filename'])
            try:
                img = Image.open(p).convert('RGB').resize((224, 224))
                arr = np.array(img, dtype=np.float32) # [224, 224, 3] in [0, 255]
                batch_tensors.append(arr)
                valid_rows.append(r)
            except Exception as e:
                print(f"Error loading {p}: {e}")
                
        if not batch_tensors:
            continue
            
        inp = torch.tensor(np.stack(batch_tensors), device=device)
        with torch.no_grad():
            out = model(inp) # [B, 128] L2 normalized
            out_np = out.detach().cpu().numpy()
            
        for r, emb in zip(valid_rows, out_np):
            # Normalize just in case
            norm = np.linalg.norm(emb)
            if norm > 0:
                emb = emb / norm
            embeddings[r['image_path']] = {
                'embedding': emb,
                'cattle_id': r['cattle_id'],
                'split': r['split'],
                'role': r['role']
            }
            
    dt = time.time() - t0
    print(f"Extracted {len(embeddings)} embeddings in {dt:.2f}s ({len(embeddings)/dt:.1f} imgs/s)")
    return embeddings

def evaluate_type1_verification(embeddings, target_identities, name='Test Set', max_pairs_per_type=20000, seed=42):
    """
    Type 1: 1:1 Biometric Verification (Pairwise Genuine vs Impostor Matching)
    Answers: 'Is this muzzle image the claimed animal?'
    """
    set_seed(seed)
    
    # Filter embeddings for target identities
    items_by_id = defaultdict(list)
    for p, meta in embeddings.items():
        if meta['cattle_id'] in target_identities:
            items_by_id[meta['cattle_id']].append(meta['embedding'])
            
    cattles = [cid for cid, embs in items_by_id.items() if len(embs) >= 2]
    
    # 1. Generate Genuine Pairs (same animal, different images)
    genuine_pairs = []
    for cid in cattles:
        embs = items_by_id[cid]
        for i in range(len(embs)):
            for j in range(i + 1, len(embs)):
                genuine_pairs.append((embs[i], embs[j]))
                
    if len(genuine_pairs) > max_pairs_per_type:
        genuine_pairs = random.sample(genuine_pairs, max_pairs_per_type)
        
    # 2. Generate Impostor Pairs (different animals)
    impostor_pairs = []
    c_list = list(cattles)
    num_impostors = min(len(genuine_pairs) * 2, max_pairs_per_type)
    for _ in range(num_impostors):
        c1, c2 = random.sample(c_list, 2)
        e1 = random.choice(items_by_id[c1])
        e2 = random.choice(items_by_id[c2])
        impostor_pairs.append((e1, e2))
        
    # Compute Cosine Similarities (vectors are L2 normalized, so dot product = cosine similarity)
    gen_sims = np.array([float(np.dot(p[0], p[1])) for p in genuine_pairs])
    imp_sims = np.array([float(np.dot(p[0], p[1])) for p in impostor_pairs])
    
    from sklearn.metrics import roc_curve, auc

    # Metrics
    y_true = np.concatenate([np.ones_like(gen_sims), np.zeros_like(imp_sims)])
    y_scores = np.concatenate([gen_sims, imp_sims])
    
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = float(auc(fpr, tpr))
    
    # Calculate EER (Equal Error Rate)
    fnr = 1.0 - tpr
    eer_idx = np.nanargmin(np.absolute(fnr - fpr))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    eer_threshold = float(thresholds[eer_idx])
    
    # Calculate TAR at FAR = 1% (0.01) and FAR = 0.1% (0.001)
    idx_far_1 = np.where(fpr <= 0.01)[0]
    tar_at_1pct_far = float(tpr[idx_far_1[-1]]) if len(idx_far_1) > 0 else 0.0
    
    idx_far_01 = np.where(fpr <= 0.001)[0]
    tar_at_01pct_far = float(tpr[idx_far_01[-1]]) if len(idx_far_01) > 0 else 0.0
    
    # Decidability / Separation Index d'
    mu_gen, std_gen = float(np.mean(gen_sims)), float(np.std(gen_sims))
    mu_imp, std_imp = float(np.mean(imp_sims)), float(np.std(imp_sims))
    d_prime = float(abs(mu_gen - mu_imp) / np.sqrt(0.5 * (std_gen**2 + std_imp**2)))
    
    results = {
        'evaluation_type': '1:1 Biometric Verification',
        'dataset_split': name,
        'num_identities': len(cattles),
        'num_genuine_pairs': len(genuine_pairs),
        'num_impostor_pairs': len(impostor_pairs),
        'genuine_sim_mean': round(mu_gen, 4),
        'genuine_sim_std': round(std_gen, 4),
        'impostor_sim_mean': round(mu_imp, 4),
        'impostor_sim_std': round(std_imp, 4),
        'separation_margin': round(mu_gen - mu_imp, 4),
        'decidability_d_prime': round(d_prime, 4),
        'roc_auc': round(roc_auc, 4),
        'eer': round(eer * 100, 2),  # percentage
        'eer_threshold': round(eer_threshold, 4),
        'tar_at_1pct_far': round(tar_at_1pct_far * 100, 2), # percentage
        'tar_at_01pct_far': round(tar_at_01pct_far * 100, 2) # percentage
    }
    return results

def evaluate_type2_closed_set_identification(embeddings, target_identities, name='Test Set', strategy='multi_template'):
    """
    Type 2: 1:N Closed-Set Biometric Identification (Gallery vs Probe)
    Answers: 'Which enrolled animal does this probe image belong to?'
    """
    # 1. Build Gallery and Probe sets
    gallery_by_id = defaultdict(list)
    probes = [] # (embedding, true_cid, img_path)
    
    for p, meta in embeddings.items():
        cid = meta['cattle_id']
        if cid in target_identities:
            if meta['role'] == 'gallery':
                gallery_by_id[cid].append(meta['embedding'])
            else:
                probes.append((meta['embedding'], cid, p))
                
    enrolled_cattles = sorted(list(gallery_by_id.keys()))
    
    # If any cattle has no probe, move 1 gallery to probe, or if no gallery move 1 probe to gallery
    # (our partition guarantees at least 1 of each for len >= 2)
    
    # Precompute gallery templates
    # If strategy == 'centroid': 1 mean normalized vector per cattle
    # If strategy == 'multi_template': keep all gallery vectors, score = max similarity
    centroid_gallery = {}
    for cid in enrolled_cattles:
        embs = np.stack(gallery_by_id[cid])
        mean_emb = np.mean(embs, axis=0)
        centroid_gallery[cid] = mean_emb / np.linalg.norm(mean_emb)
        
    rank1_hits_multi = 0
    rank5_hits_multi = 0
    rank1_hits_centroid = 0
    rank5_hits_centroid = 0
    rr_multi = []
    
    sim_correct = []
    sim_incorrect = []
    margin_scores = []
    
    for p_emb, true_cid, _ in probes:
        # Multi-template scoring: for each enrolled cattle, max cosine sim
        scores_multi = {}
        for cid in enrolled_cattles:
            sims = [float(np.dot(p_emb, g_emb)) for g_emb in gallery_by_id[cid]]
            scores_multi[cid] = max(sims)
            
        ranked_multi = sorted(scores_multi.items(), key=lambda x: x[1], reverse=True)
        pred_cids_multi = [item[0] for item in ranked_multi]
        top1_score = ranked_multi[0][1]
        top2_score = ranked_multi[1][1] if len(ranked_multi) > 1 else 0.0
        margin_scores.append(top1_score - top2_score)
        
        # Rank hits
        if pred_cids_multi[0] == true_cid:
            rank1_hits_multi += 1
            sim_correct.append(top1_score)
        else:
            sim_incorrect.append(top1_score)
            
        if true_cid in pred_cids_multi[:5]:
            rank5_hits_multi += 1
            
        rank_idx = pred_cids_multi.index(true_cid) + 1
        rr_multi.append(1.0 / rank_idx)
        
        # Centroid scoring
        scores_centroid = {cid: float(np.dot(p_emb, c_emb)) for cid, c_emb in centroid_gallery.items()}
        ranked_centroid = sorted(scores_centroid.items(), key=lambda x: x[1], reverse=True)
        pred_cids_centroid = [item[0] for item in ranked_centroid]
        if pred_cids_centroid[0] == true_cid:
            rank1_hits_centroid += 1
        if true_cid in pred_cids_centroid[:5]:
            rank5_hits_centroid += 1

    n_probes = len(probes)
    results = {
        'evaluation_type': '1:N Closed-Set Identification',
        'dataset_split': name,
        'enrolled_gallery_identities': len(enrolled_cattles),
        'total_gallery_templates': sum(len(v) for v in gallery_by_id.values()),
        'total_probe_queries': n_probes,
        'multi_template_rank1_accuracy': round((rank1_hits_multi / n_probes) * 100, 2),
        'multi_template_rank5_accuracy': round((rank5_hits_multi / n_probes) * 100, 2),
        'multi_template_mrr': round(float(np.mean(rr_multi)), 4),
        'centroid_template_rank1_accuracy': round((rank1_hits_centroid / n_probes) * 100, 2),
        'centroid_template_rank5_accuracy': round((rank5_hits_centroid / n_probes) * 100, 2),
        'avg_correct_match_similarity': round(float(np.mean(sim_correct)), 4) if sim_correct else None,
        'avg_incorrect_match_similarity': round(float(np.mean(sim_incorrect)), 4) if sim_incorrect else None,
        'avg_top1_to_top2_margin': round(float(np.mean(margin_scores)), 4)
    }
    return results

def evaluate_type3_open_set_identification(embeddings, enrolled_identities, impostor_identities, name='Test Enrolled vs Impostors', threshold=0.60):
    """
    Type 3: 1:N Open-Set Identification & UNKNOWN Rejection
    Answers: 'Is this animal enrolled in the gallery? If yes, who is it? If not enrolled, correctly reject as UNKNOWN.'
    """
    # 1. Enrolled Gallery
    gallery_by_id = defaultdict(list)
    genuine_probes = []
    impostor_probes = []
    
    for p, meta in embeddings.items():
        cid = meta['cattle_id']
        if cid in enrolled_identities:
            if meta['role'] == 'gallery':
                gallery_by_id[cid].append(meta['embedding'])
            else:
                genuine_probes.append((meta['embedding'], cid, p))
        elif cid in impostor_identities:
            # Impostor: non-enrolled animal attempting identification
            impostor_probes.append((meta['embedding'], cid, p))
            
    enrolled_cattles = sorted(list(gallery_by_id.keys()))
    
    # Evaluate Genuine Queries
    # Must: 1) reach or exceed threshold, and 2) predict correct enrolled cattle_id
    gen_correct_id = 0
    gen_false_reject_unknown = 0
    gen_wrong_id = 0
    gen_max_sims = []
    
    for p_emb, true_cid, _ in genuine_probes:
        # Max similarity to enrolled gallery
        scores = {cid: max([float(np.dot(p_emb, g_emb)) for g_emb in gallery_by_id[cid]]) for cid in enrolled_cattles}
        best_cid, best_score = max(scores.items(), key=lambda x: x[1])
        gen_max_sims.append(best_score)
        
        if best_score < threshold:
            gen_false_reject_unknown += 1 # Mistakenly classified as UNKNOWN
        else:
            if best_cid == true_cid:
                gen_correct_id += 1 # Correct identification
            else:
                gen_wrong_id += 1   # Enrolled confusion
                
    # Evaluate Impostor Queries
    # Must: score < threshold -> classified as UNKNOWN (Correct Rejection)
    # If score >= threshold -> False Accept (FAR_open)
    imp_correct_reject_unknown = 0
    imp_false_accept = 0
    imp_max_sims = []
    
    for p_emb, true_cid, _ in impostor_probes:
        scores = {cid: max([float(np.dot(p_emb, g_emb)) for g_emb in gallery_by_id[cid]]) for cid in enrolled_cattles}
        best_cid, best_score = max(scores.items(), key=lambda x: x[1])
        imp_max_sims.append(best_score)
        
        if best_score < threshold:
            imp_correct_reject_unknown += 1 # Correctly rejected as UNKNOWN
        else:
            imp_false_accept += 1           # Incorrectly matched to an enrolled cattle
            
    n_gen = len(genuine_probes)
    n_imp = len(impostor_probes)
    total_queries = n_gen + n_imp
    
    dir_rate = (gen_correct_id / n_gen) * 100 if n_gen > 0 else 0.0 # Detection & Identification Rate
    frr_rate = (gen_false_reject_unknown / n_gen) * 100 if n_gen > 0 else 0.0 # False Reject Rate
    crr_rate = (imp_correct_reject_unknown / n_imp) * 100 if n_imp > 0 else 0.0 # Correct Rejection Rate of Unknowns
    far_open_rate = (imp_false_accept / n_imp) * 100 if n_imp > 0 else 0.0 # Open-set False Accept Rate
    
    overall_accuracy = ((gen_correct_id + imp_correct_reject_unknown) / total_queries) * 100 if total_queries > 0 else 0.0
    
    results = {
        'evaluation_type': '1:N Open-Set Identification & UNKNOWN Rejection',
        'dataset_split': name,
        'operating_threshold': threshold,
        'enrolled_gallery_identities': len(enrolled_cattles),
        'enrolled_gallery_templates': sum(len(v) for v in gallery_by_id.values()),
        'num_genuine_probes': n_gen,
        'num_impostor_probes': n_imp,
        'total_evaluated_queries': total_queries,
        'correct_identification_rate_DIR': round(dir_rate, 2),
        'genuine_false_reject_rate_FRR': round(frr_rate, 2),
        'impostor_correct_reject_rate_CRR': round(crr_rate, 2),
        'open_set_false_accept_rate_FAR': round(far_open_rate, 2),
        'overall_open_set_accuracy': round(overall_accuracy, 2),
        'avg_genuine_max_similarity': round(float(np.mean(gen_max_sims)), 4) if gen_max_sims else None,
        'avg_impostor_max_similarity': round(float(np.mean(imp_max_sims)), 4) if imp_max_sims else None
    }
    return results

def parse_args():
    parser = argparse.ArgumentParser(
        description="Identity-disjoint dataset splitter and optional reference Keras evaluator."
    )
    parser.add_argument(
        "--data-dir",
        default=os.path.join(".", "BeefCattle_Muzzle_Individualized"),
        help="Path to the full BeefCattle Muzzle dataset folder (one subfolder per cattle ID).",
    )
    parser.add_argument(
        "--model-path",
        default=os.path.join(".", "reference", "cow_muzzle_embedding_model.keras"),
        help="Optional path to the legacy Keras reference checkpoint (ignored with --split-only).",
    )
    parser.add_argument("--output-dir", default="dataset_splits", help="Output folder for split files.")
    parser.add_argument(
        "--eval-output-dir", default="evaluation_outputs", help="Output folder for evaluation JSON."
    )
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train identity fraction.")
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Validation identity fraction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for identity split.")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size.")
    parser.add_argument(
        "--split-only",
        action="store_true",
        help="Only generate dataset_splits/ without loading Keras or running reference evaluation.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = args.data_dir
    model_path = args.model_path
    output_dir = args.output_dir
    eval_output_dir = args.eval_output_dir

    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}. "
            "Download the full BeefCattle Muzzle dataset and pass --data-dir <path>."
        )

    print("=" * 80)
    print("STEP 1: PERFORMING ROBUST BIOMETRIC DATASET SPLIT (IDENTITY-DISJOINT)")
    print("=" * 80)
    manifest_rows, train_ids, val_ids, test_ids, split_stats = perform_dataset_split(
        data_dir,
        output_dir=output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    if args.split_only:
        print("\n[Done] --split-only set; skipped optional Keras reference model evaluation.")
        return

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Reference Keras model not found: {model_path}. "
            "Pass --split-only to generate splits only, or --model-path <keras_file>."
        )

    os.environ.setdefault("KERAS_BACKEND", "torch")
    import keras

    os.makedirs(eval_output_dir, exist_ok=True)
    
    print("\n" + "=" * 80)
    print("STEP 2: LOADING REFERENCE MODEL & EXTRACTING BIOMETRIC EMBEDDINGS")
    print("=" * 80)
    print(f"Loading reference model from: {model_path}")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = keras.models.load_model(model_path)
    print(f"Model loaded successfully on {device}!")
    
    embeddings = extract_all_embeddings(model, manifest_rows, data_dir, batch_size=args.batch_size, device=device)
    
    print("\n" + "=" * 80)
    print("STEP 3: RUNNING THE 3 TYPES OF BIOMETRIC TESTING PROCESSES")
    print("=" * 80)
    
    # -------------------------------------------------------------
    # TYPE 1: 1:1 BIOMETRIC VERIFICATION (ROC, EER, FAR, FRR)
    # -------------------------------------------------------------
    print("\n--- [TEST TYPE 1] 1:1 Pairwise Verification ---")
    verif_train = evaluate_type1_verification(embeddings, train_ids, name='Training Sample (Seen Identities)')
    verif_test = evaluate_type1_verification(embeddings, test_ids, name='Testing Sample (Unseen Identities)')
    
    print("\nVerification Results:")
    print(f"  Training Set: AUC={verif_train['roc_auc']}, EER={verif_train['eer']}%, EER Threshold={verif_train['eer_threshold']}, "
          f"TAR@1%FAR={verif_train['tar_at_1pct_far']}%, Gen_Sim={verif_train['genuine_sim_mean']}, Imp_Sim={verif_train['impostor_sim_mean']}")
    print(f"  Testing Set:  AUC={verif_test['roc_auc']}, EER={verif_test['eer']}%, EER Threshold={verif_test['eer_threshold']}, "
          f"TAR@1%FAR={verif_test['tar_at_1pct_far']}%, Gen_Sim={verif_test['genuine_sim_mean']}, Imp_Sim={verif_test['impostor_sim_mean']}")
    
    calibrated_threshold = verif_test['eer_threshold']
    print(f"\nCalibrated Optimal Verification Threshold from Test Set: {calibrated_threshold}")
    
    # -------------------------------------------------------------
    # TYPE 2: 1:N CLOSED-SET IDENTIFICATION (Rank-1, Rank-5, CMC, MRR)
    # -------------------------------------------------------------
    print("\n--- [TEST TYPE 2] 1:N Closed-Set Identification ---")
    id_train = evaluate_type2_closed_set_identification(embeddings, train_ids, name='Training Sample (Seen Identities)')
    id_test = evaluate_type2_closed_set_identification(embeddings, test_ids, name='Testing Sample (Unseen Identities)')
    
    print("\nClosed-Set Identification Results:")
    print(f"  Training Set ({id_train['enrolled_gallery_identities']} cattle, {id_train['total_probe_queries']} probes): "
          f"Rank-1={id_train['multi_template_rank1_accuracy']}%, Rank-5={id_train['multi_template_rank5_accuracy']}%, MRR={id_train['multi_template_mrr']}")
    print(f"  Testing Set  ({id_test['enrolled_gallery_identities']} cattle, {id_test['total_probe_queries']} probes): "
          f"Rank-1={id_test['multi_template_rank1_accuracy']}%, Rank-5={id_test['multi_template_rank5_accuracy']}%, MRR={id_test['multi_template_mrr']}")
    
    # -------------------------------------------------------------
    # TYPE 3: 1:N OPEN-SET IDENTIFICATION & UNKNOWN REJECTION
    # -------------------------------------------------------------
    print("\n--- [TEST TYPE 3] 1:N Open-Set Identification & UNKNOWN Rejection ---")
    # Scenario A: Gallery = Test Enrolled Cattle (53), Impostors = Non-enrolled Cattle from Validation (27)
    open_test = evaluate_type3_open_set_identification(
        embeddings, enrolled_identities=test_ids, impostor_identities=val_ids,
        name='Test Enrolled vs Val Impostor Queries', threshold=calibrated_threshold
    )
    # Scenario B: Gallery = Train Enrolled Cattle (188), Impostors = Non-enrolled Cattle from Test (53)
    open_train = evaluate_type3_open_set_identification(
        embeddings, enrolled_identities=train_ids, impostor_identities=test_ids,
        name='Train Enrolled vs Test Impostor Queries', threshold=calibrated_threshold
    )
    
    print("\nOpen-Set Identification & UNKNOWN Rejection Results (at threshold = " + str(calibrated_threshold) + "):")
    print(f"  Test Enrolled vs Val Impostors: DIR={open_test['correct_identification_rate_DIR']}%, "
          f"FRR={open_test['genuine_false_reject_rate_FRR']}%, CRR (Unknown Rejection)={open_test['impostor_correct_reject_rate_CRR']}%, "
          f"Open FAR={open_test['open_set_false_accept_rate_FAR']}%, Overall Acc={open_test['overall_open_set_accuracy']}%")
    print(f"  Train Enrolled vs Test Impostors: DIR={open_train['correct_identification_rate_DIR']}%, "
          f"FRR={open_train['genuine_false_reject_rate_FRR']}%, CRR (Unknown Rejection)={open_train['impostor_correct_reject_rate_CRR']}%, "
          f"Open FAR={open_train['open_set_false_accept_rate_FAR']}%, Overall Acc={open_train['overall_open_set_accuracy']}%")

    # Also test threshold sensitivity on Test Enrolled set (e.g. thresholds from 0.50 to 0.75)
    threshold_sweep = []
    for th in [0.50, 0.55, 0.60, 0.62, 0.65, 0.70, 0.75]:
        sw = evaluate_type3_open_set_identification(
            embeddings, enrolled_identities=test_ids, impostor_identities=val_ids,
            name=f'Sweep_th_{th}', threshold=th
        )
        threshold_sweep.append({
            'threshold': th,
            'DIR': sw['correct_identification_rate_DIR'],
            'FRR': sw['genuine_false_reject_rate_FRR'],
            'CRR_unknown_rejection': sw['impostor_correct_reject_rate_CRR'],
            'FAR_open': sw['open_set_false_accept_rate_FAR'],
            'overall_accuracy': sw['overall_open_set_accuracy']
        })

    # Save all results to comprehensive JSON report
    all_results = {
        'model_name': 'cow_muzzle_embedding_model',
        'model_path': model_path,
        'embedding_dim': 128,
        'backbone': 'MobileNetV2',
        'dataset_split_summary': split_stats,
        'test_type_1_verification': {
            'train_sample': verif_train,
            'test_sample': verif_test
        },
        'test_type_2_closed_set_identification': {
            'train_sample': id_train,
            'test_sample': id_test
        },
        'test_type_3_open_set_identification': {
            'test_enrolled_vs_val_impostors': open_test,
            'train_enrolled_vs_test_impostors': open_train,
            'threshold_sweep': threshold_sweep
        }
    }
    
    res_path = os.path.join(eval_output_dir, 'biometric_evaluation_results.json')
    with open(res_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved complete evaluation results to {res_path}")

if __name__ == '__main__':
    main()
