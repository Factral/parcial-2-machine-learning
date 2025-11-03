from __future__ import annotations

import argparse
import json
import os
from datetime import datetime

import numpy as np
from sklearn.metrics import classification_report
import warnings

from datasets import prepare_splits
from pipelines import build_pipeline1_hog_multiscale, build_pipeline3_dino_voting
from evaluation import compute_threshold_by_youden, compute_metrics, plot_roc, plot_confusion, plot_calibration


def run_pipeline(name: str, model, X_train, y_train, X_val, y_val, X_test, y_test, out_dir: str):

    print(f"\n=== Training {name} ===")
    model.fit(X_train, y_train)

    # Validation for threshold
    val_proba = model.predict_proba(X_val)[:, 1]
    thr = compute_threshold_by_youden(y_val, val_proba)
    print(f"{name} | Youden threshold on val: {thr:.4f}")

    # Test evaluation
    test_proba = model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= thr).astype(int)

    mets = compute_metrics(y_test, test_pred, test_proba)
    print(f"{name} | Metrics: {mets}")

    # Save metrics and report
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}_metrics.json"), "w") as f:
        json.dump(mets, f, indent=2)
    with open(os.path.join(out_dir, f"{name}_report.txt"), "w") as f:
        f.write(classification_report(y_test, test_pred, target_names=["ok", "defect"]))

    # Plots
    plot_roc(y_test, test_proba, title=f"ROC - {name}", out_path=os.path.join(out_dir, f"{name}_roc.png"))
    plot_confusion(y_test, test_pred, title=f"Confusion - {name}", out_path=os.path.join(out_dir, f"{name}_cm.png"))
    plot_calibration(y_test, test_proba, title=f"Calibration - {name}", out_path=os.path.join(out_dir, f"{name}_calibration.png"))

    return mets


def main():

    # Silence noisy numeric RuntimeWarnings from downstream libs during PCA matmul
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    np.seterr(divide='ignore', invalid='ignore', over='ignore')

    parser = argparse.ArgumentParser(description="Casting Defect Classification - Pipelines 1/2/3")
    parser.add_argument(
        "--data-root",
        type=str,
        default=os.path.join("data", "casting_512x512", "casting_512x512"),
        help="Root folder of dataset (with ok_front/def_front or train/test subfolders)",
    )
    parser.add_argument("--outdir", type=str, default="outputs", help="Directory to save results")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splits")
    parser.add_argument("--skip-deep", action="store_true", help="Skip DINOv2 deep features pipeline")
    args = parser.parse_args()

    exp_dir = os.path.join(args.outdir, datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(exp_dir, exist_ok=True)

    print("Preparing data...")
    splits = prepare_splits(
        args.data_root,
        val_size=0.10,
        test_size=0.20,
        random_state=args.seed,
        preprocess_output_size=(512, 512),
    )
    X_train, y_train = splits.X_train, splits.y_train
    X_val, y_val = splits.X_val, splits.y_val
    X_test, y_test = splits.X_test, splits.y_test

    results = {}

    # Pipeline 1: HOG multiscale
    p1 = build_pipeline1_hog_multiscale()
    results["pipeline1_hog"] = run_pipeline("pipeline1_hog", p1, X_train, y_train, X_val, y_val, X_test, y_test, exp_dir)

    # Pipeline 2: Textures (LBP+GLCM+Gabor) Stacking
    #p2 = build_pipeline2_textures_stacking()
    #results["pipeline2_textures"] = run_pipeline("pipeline2_textures", p2, X_train, y_train, X_val, y_val, X_test, y_test, exp_dir)

    # Pipeline 3: Deep features (DINOv2)
    if not args.skip_deep:
        p3 = build_pipeline3_dino_voting()
        results["pipeline3_dino"] = run_pipeline("pipeline3_dino", p3, X_train, y_train, X_val, y_val, X_test, y_test, exp_dir)
    else:
        print("Skipping Pipeline 2 (DINOv2)")

    # Save combined results
    with open(os.path.join(exp_dir, "summary_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nAll done. Results saved to: {exp_dir}")

if __name__ == "__main__":
    main()
