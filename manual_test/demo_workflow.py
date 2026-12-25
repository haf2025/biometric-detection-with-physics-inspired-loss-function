"""
Interactive & CLI Cattle Muzzle Biometric Demonstration Tool.

Runs Model 2 (Colab PyTorch: best_disjoint_cosface_physics.pth) out of the box.
If the optional Reference Keras model and `keras` are installed, runs both side by side.

Run without arguments for an interactive menu:
    python demo_workflow.py

Or run direct CLI commands (from manual_test/):
    python demo_workflow.py init-db
    python demo_workflow.py identify --image sample_dataset/known_queries/cattle_0200/cattle_0200_DSCF3870.jpg
    python demo_workflow.py enroll --cow-id cattle_1800 --images sample_dataset/new_cows_to_enroll/cattle_1800/enroll/*.jpg
    python demo_workflow.py two-image-check \
        --existing-img sample_dataset/known_queries/cattle_0200/cattle_0200_DSCF3870.jpg \
        --new-img sample_dataset/new_cows_to_enroll/cattle_1800/enroll/cattle_1800_DSCF7535.jpg \
        --new-id cattle_1800 \
        --verify-img sample_dataset/new_cows_to_enroll/cattle_1800/probe/cattle_1800_DSCF7543.jpg
"""

import argparse
import glob
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from biometric_engine import DualBiometricEngine


SAMPLE_GALLERY_DIR = os.path.join(BASE_DIR, "sample_dataset", "enrolled_gallery")


def clean_path(p: str) -> str:
    return p.strip().strip('"').strip("'")


def print_result_card(res: dict) -> None:
    q = res["quality"]
    print("\n" + "=" * 78)
    print(f"IMAGE: {res['image_path']}")
    q_status = "PASS" if q["passed"] else f"FAIL ({', '.join(q['reasons'])})"
    print(
        f"QUALITY CHECK: {q_status} | "
        f"lap_var={q['lap_var']} | brightness={q['brightness']} | size={q['width']}x{q['height']}"
    )
    if res["quality_blocked"]:
        print("  [!] Blocked by quality gate. Retake a sharper / better-lit muzzle photo.")
        print("=" * 78)
        return

    active_keys = res.get("active_models", [k for k in ("model1_ref", "model2_colab") if k in res])
    for key in active_keys:
        m = res[key]
        print("-" * 78)
        print(f"  {m['model']}")
        print(
            f"    Decision    : {m['decision']}  -->  Predicted ID: {m['predicted_id']}"
        )
        if "thresholds" in m:
            print(
                f"    Best Score  : {m['best_score']:.4f} "
                f"(T_low={m['thresholds']['t_low']}, T_high={m['thresholds']['t_high']}) | "
                f"Margin={m['margin']:.4f} | Latency={m['latency_ms']:.2f} ms"
            )
            top_str = ", ".join(f"{x['cow_id']} ({x['similarity']:.4f})" for x in m["top_matches"])
            print(f"    Top Matches : {top_str}")
    print("=" * 78)


def init_demo_gallery(engine: DualBiometricEngine, gallery_dir: str = SAMPLE_GALLERY_DIR) -> None:
    if not os.path.isdir(gallery_dir):
        print(f"[Error] Sample gallery directory not found: {gallery_dir}")
        return
    engine.reset_databases()
    cow_dirs = sorted(
        d for d in os.listdir(gallery_dir) if os.path.isdir(os.path.join(gallery_dir, d))
    )
    total_imgs = 0
    for cid in cow_dirs:
        imgs = sorted(
            os.path.join(gallery_dir, cid, f)
            for f in os.listdir(os.path.join(gallery_dir, cid))
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        res = engine.enroll_cow(cid, imgs, enforce_quality_gate=True)
        total_imgs += res["stored_count"]
    summary = engine.get_db_summary()
    db_label = (
        "both Model 1 & Model 2 gallery DBs"
        if len(engine.active_models) == 2
        else "Model 2 gallery DB"
    )
    print(
        f"[Init DB] Enrolled {summary['enrolled_cows']} cows "
        f"({total_imgs} images) into {db_label}."
    )


def run_two_image_check(
    engine: DualBiometricEngine,
    existing_img: str,
    new_img: str,
    new_id: str,
    verify_img: str = "",
    enforce_quality_gate: bool = False,
) -> None:
    print("\n" + "#" * 78)
    print("TWO-IMAGE CHECK MODE: Existing Cow Recognition + New Cow Store & Recognize")
    print("#" * 78)

    print("\n[Step 1/4] Checking Image 1 (Expected: Already Registered Cow)...")
    res1 = engine.identify_image(existing_img, enforce_quality_gate=enforce_quality_gate)
    print_result_card(res1)

    print("\n[Step 2/4] Checking Image 2 (Expected: New / Unregistered Cow -> UNKNOWN)...")
    res2 = engine.identify_image(new_img, enforce_quality_gate=enforce_quality_gate)
    print_result_card(res2)

    db_label = "both galleries" if len(engine.active_models) == 2 else "the Model 2 gallery"
    print(f"\n[Step 3/4] Storing Image 2 into {db_label} as new Cow ID '{new_id}'...")
    enroll_res = engine.enroll_cow(new_id, [new_img], enforce_quality_gate=True)
    if enroll_res["stored_count"] == 0:
        print(f"  [!] Quality gate rejected {new_img}: {enroll_res['rejected'][0]['quality']['reasons']}")
        print("  Retrying with quality gate bypassed for demonstration...")
        enroll_res = engine.enroll_cow(new_id, [new_img], enforce_quality_gate=False)
    print(
        f"  [+] Stored {enroll_res['stored_count']} template(s) for '{new_id}' "
        f"(total templates for {new_id}: {enroll_res['total_templates_for_cow']})."
    )

    query_after = verify_img if verify_img else new_img
    label = "new probe photo" if verify_img else "newly stored photo"
    print(f"\n[Step 4/4] Re-recognizing '{new_id}' using {label}: {query_after}")
    res3 = engine.identify_image(query_after, enforce_quality_gate=enforce_quality_gate)
    print_result_card(res3)


def interactive_menu(engine: DualBiometricEngine) -> None:
    while True:
        summary = engine.get_db_summary()
        print("\n" + "=" * 78)
        print(f"CATTLE MUZZLE BIOMETRIC DEMO  |  Enrolled Cows in DB: {summary['enrolled_cows']}")
        print("=" * 78)
        print("  1. Identify 1 Cow Image (Model 2, plus optional Model 1 if installed)")
        print("  2. Enroll / Store New Cow (1 or more images)")
        print("  3. Two-Image Check Mode (Existing Cow + New Cow -> Store -> Recognize)")
        print("  4. View Enrolled Cows in Database")
        print("  5. Reset & Initialize Sample Demo Gallery (10 unseen test cows)")
        print("  6. Run Full Sample Validation & Accuracy Report")
        print("  0. Exit")

        choice = input("\nSelect option [0-6]: ").strip()
        if choice == "0":
            break
        elif choice == "1":
            p = clean_path(input("Enter image path: "))
            qg = input("Enforce blur quality gate? [y/N]: ").strip().lower() == "y"
            try:
                res = engine.identify_image(p, enforce_quality_gate=qg)
                print_result_card(res)
            except Exception as e:
                print(f"[Error] {e}")
        elif choice == "2":
            cid = input("Enter Cow ID to store (e.g., cattle_1800 or my_cow_01): ").strip()
            raw_paths = input("Enter image path(s) separated by comma (or glob like folder\\*.jpg): ")
            img_paths = []
            for token in raw_paths.split(","):
                t = clean_path(token)
                if not t:
                    continue
                matched = glob.glob(t)
                img_paths.extend(matched if matched else [t])
            try:
                res = engine.enroll_cow(cid, img_paths, enforce_quality_gate=True)
                print(
                    f"[Enroll] Cow '{cid}': stored={res['stored_count']}, "
                    f"rejected={res['rejected_count']}, total_templates={res['total_templates_for_cow']}"
                )
                for r in res["rejected"]:
                    print(f"  Rejected {r['image']}: {r['quality']['reasons']}")
            except Exception as e:
                print(f"[Error] {e}")
        elif choice == "3":
            p1 = clean_path(input("Image 1 (Already registered cow): "))
            p2 = clean_path(input("Image 2 (New unregistered cow): "))
            new_id = input("New Cow ID to assign & store for Image 2 (e.g., cattle_1800): ").strip() or "cattle_new_01"
            p3 = clean_path(input("Optional verification probe image of the new cow (Enter to use Image 2): "))
            try:
                run_two_image_check(engine, p1, p2, new_id, verify_img=p3)
            except Exception as e:
                print(f"[Error] {e}")
        elif choice == "4":
            print("\nEnrolled Cows:")
            for cid, cnt in summary["cows"].items():
                print(f"  - {cid}: {cnt} template(s)")
        elif choice == "5":
            init_demo_gallery(engine)
        elif choice == "6":
            import validate_manual_set
            validate_manual_set.run_validation(engine=engine)
        else:
            print("Invalid option.")


def main():
    parser = argparse.ArgumentParser(description="Cattle Muzzle Biometric Demo (PyTorch + optional Keras)")
    parser.add_argument("--db-dir", default=None, help="Override gallery DB directory (default: manual_test/db)")
    parser.add_argument("--device", default=None, help="Force inference device: 'cpu' or 'cuda'")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("init-db", help="Reset and populate gallery DB from sample_dataset/enrolled_gallery")
    sub.add_parser("list-db", help="List enrolled cattle IDs and template counts")

    p_id = sub.add_parser("identify", help="Identify one cow image using active model(s)")
    p_id.add_argument("--image", required=True, help="Path to muzzle image")
    p_id.add_argument("--quality-gate", action="store_true", help="Block blurry/dark images")

    p_en = sub.add_parser("enroll", help="Enroll/store a cow into active gallery DB(s)")
    p_en.add_argument("--cow-id", required=True, help="Cow ID")
    p_en.add_argument("--images", nargs="+", required=True, help="One or more image paths or globs")
    p_en.add_argument("--skip-quality-gate", action="store_true")

    p_two = sub.add_parser("two-image-check", help="Existing cow + New cow -> Store -> Recognize demo")
    p_two.add_argument("--existing-img", required=True, help="Image of an already enrolled cow")
    p_two.add_argument("--new-img", required=True, help="Image of a new unregistered cow")
    p_two.add_argument("--new-id", default="cattle_new_demo", help="Cow ID to store Image 2 under")
    p_two.add_argument("--verify-img", default="", help="Optional second photo of the new cow to verify recognition")
    p_two.add_argument("--quality-gate", action="store_true")

    args = parser.parse_args()
    engine_kwargs = {}
    if args.db_dir:
        engine_kwargs["db_dir"] = clean_path(args.db_dir)
    if args.device:
        engine_kwargs["device"] = args.device
    engine = DualBiometricEngine(**engine_kwargs)

    if args.cmd == "init-db":
        init_demo_gallery(engine)
    elif args.cmd == "list-db":
        s = engine.get_db_summary()
        print(f"Enrolled cows ({s['enrolled_cows']}): {s['cows']}")
    elif args.cmd == "identify":
        res = engine.identify_image(clean_path(args.image), enforce_quality_gate=args.quality_gate)
        print_result_card(res)
    elif args.cmd == "enroll":
        imgs = []
        for pat in args.images:
            c = clean_path(pat)
            m = glob.glob(c)
            imgs.extend(m if m else [c])
        res = engine.enroll_cow(args.cow_id, imgs, enforce_quality_gate=not args.skip_quality_gate)
        print(res)
    elif args.cmd == "two-image-check":
        run_two_image_check(
            engine,
            existing_img=clean_path(args.existing_img),
            new_img=clean_path(args.new_img),
            new_id=args.new_id,
            verify_img=clean_path(args.verify_img) if args.verify_img else "",
            enforce_quality_gate=args.quality_gate,
        )
    else:
        if engine.get_db_summary()["enrolled_cows"] == 0:
            print("[Info] Gallery DB is empty — initializing with sample_dataset/enrolled_gallery...")
            init_demo_gallery(engine)
        interactive_menu(engine)


if __name__ == "__main__":
    main()
