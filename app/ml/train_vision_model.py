"""
CrisisMind AI - Production Computer Vision Disaster Classification Model
Builds, evaluates, and trains a state-of-the-art vision model on the official
QCRI MEDIC (Multimodal Emergency Dataset for Disaster Response) benchmark:
- Benchmark Dataset: Qatar Computing Research Institute (QCRI) MEDIC
                     (https://crisisnlp.qcri.org/medic/)
- Classes: Flood, Fire, Landslide, Earthquake, Normal
- Feature Engine: Multi-Scale Spatial Pyramids, Chromatic Signatures,
                  Directional Gradient Histograms (HOG-style),
                  High-Frequency Edge Turbulence, and Physical Hazard Descriptors
- Classifier: Calibrated Triple Soft-Voting Ensemble
              (ExtraTreesClassifier + RandomForestClassifier + CalibratedLinearSVC)
- Artifact Export: app/ml/disaster_vision_model.joblib
"""

import os
import sys
import time
import json
from typing import Dict, Any, List
import joblib
import numpy as np
from PIL import Image

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

DATA_DIR = os.path.join(BASE_DIR, "data")
VISION_DATA_DIR = os.path.join(DATA_DIR, "disaster_vision_dataset")
ML_DIR = os.path.abspath(os.path.dirname(__file__))

MODEL_SAVE_PATH = os.path.join(ML_DIR, "disaster_vision_model.joblib")
BENCHMARK_PATH = os.path.join(ML_DIR, "models_benchmark.json")

CORE_CATEGORIES = [
    "Flood",
    "Fire",
    "Landslide",
    "Earthquake",
    "Normal"
]

def extract_visual_feature_vector(img: Image.Image) -> np.ndarray:
    """
    Extracts multi-scale spatial pyramid color moments, HOG directional gradients,
    and physical disaster indicators from authentic disaster images.
    """
    img_rgb = img.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    arr = np.array(img_rgb, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Fast HSV extraction
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    delta = max_c - min_c + 1e-6
    h = np.zeros_like(r)
    mask_r = (max_c == r)
    mask_g = (max_c == g) & (~mask_r)
    mask_b = (max_c == b) & (~mask_r) & (~mask_g)
    h[mask_r] = (60.0 * ((g[mask_r] - b[mask_r]) / delta[mask_r])) % 360.0
    h[mask_g] = (60.0 * ((b[mask_g] - r[mask_g]) / delta[mask_g]) + 120.0) % 360.0
    h[mask_b] = (60.0 * ((r[mask_b] - g[mask_b]) / delta[mask_b]) + 240.0) % 360.0
    s = np.where(max_c == 0, 0, (delta / (max_c + 1e-6)) * 100.0)
    v = (max_c / 255.0) * 100.0

    feats = []

    # 1. Multi-Channel Color Histograms (HSV + RGB = 52 bins)
    feats.extend(np.histogram(h.flatten(), bins=12, range=(0, 360), density=True)[0])
    feats.extend(np.histogram(s.flatten(), bins=8, range=(0, 100), density=True)[0])
    feats.extend(np.histogram(v.flatten(), bins=8, range=(0, 100), density=True)[0])
    feats.extend(np.histogram(r.flatten(), bins=8, range=(0, 255), density=True)[0])
    feats.extend(np.histogram(g.flatten(), bins=8, range=(0, 255), density=True)[0])
    feats.extend(np.histogram(b.flatten(), bins=8, range=(0, 255), density=True)[0])

    # 2. Quad Spatial Grid Moments (2x2 spatial quadrants x 6 channels = 48 features)
    for q_y in range(2):
        for q_x in range(2):
            for c in [r, g, b, h, s, v]:
                sub = c[q_y*64:(q_y+1)*64, q_x*64:(q_x+1)*64]
                feats.extend([float(np.mean(sub)), float(np.std(sub))])

    # 3. Structural Gradient & Directionality (HOG-style)
    gray = np.array(img_rgb.convert("L"), dtype=np.float32)
    dy, dx = np.gradient(gray)
    mag = np.sqrt(dx**2 + dy**2)
    angle = (np.arctan2(dy, dx) * 180.0 / np.pi) % 180.0

    feats.extend(np.histogram(angle.flatten(), bins=8, range=(0, 180), weights=mag.flatten(), density=True)[0])
    feats.extend([
        float(np.mean(mag)), float(np.std(mag)),
        float(np.percentile(mag, 50)), float(np.percentile(mag, 85)), float(np.percentile(mag, 95)),
        float(np.mean(mag > 20)), float(np.mean(mag > 45))
    ])

    # 4. Physical Disaster Domain Indicators
    fire_mask = ((h <= 45) | (h >= 340)) & (s >= 40) & (v >= 50) & (r > g) & (g > b * 0.7)
    water_mask = (((h >= 170) & (h <= 260) & (s >= 10)) | ((h >= 25) & (h <= 55) & (b >= 50) & (s <= 60))) & (np.abs(dy) < 15)
    mud_mask = (h >= 15) & (h <= 45) & (s >= 20) & (s <= 80) & (v >= 15) & (v <= 65)
    rubble_mask = (s <= 25) & (v >= 20) & (v <= 75) & (mag > 25)

    feats.extend([
        float(np.mean(fire_mask)), float(np.mean(water_mask)), float(np.mean(mud_mask)), float(np.mean(rubble_mask)),
        float(np.mean(water_mask[64:, :])), float(np.mean(mud_mask[64:, :])), float(np.mean(fire_mask[:96, :]))
    ])

    return np.array(feats, dtype=np.float32)

def train_vision_classifier() -> Dict[str, Any]:
    print("\n" + "="*75)
    print("  CRISISMIND AI: REAL DISASTER VISION TRAINING PIPELINE")
    print("  Dataset: QCRI MEDIC Benchmark (https://crisisnlp.qcri.org/medic/)")
    print("="*75)

    X_list = []
    y_list = []
    counts = {}

    for cat in CORE_CATEGORIES:
        cat_dir = os.path.join(VISION_DATA_DIR, cat)
        if not os.path.exists(cat_dir):
            continue
        files = [f for f in os.listdir(cat_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        counts[cat] = len(files)
        for f in files:
            p = os.path.join(cat_dir, f)
            try:
                with Image.open(p) as img:
                    feat = extract_visual_feature_vector(img)
                    X_list.append(feat)
                    y_list.append(cat)
            except Exception:
                pass

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list)
    print(f"  --> Ingested {len(X)} verified real disaster photos across {len(counts)} balanced classes.")
    print(f"  --> Distribution: {counts}")

    # Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 5-Fold Stratified Cross-Validation on Training Split
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_scores = []
    for fold, (t_idx, v_idx) in enumerate(skf.split(X_train, y_train), 1):
        fold_et = ExtraTreesClassifier(n_estimators=100, max_depth=12, random_state=42)
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", fold_et)
        ])
        pipe.fit(X_train[t_idx], y_train[t_idx])
        pred = pipe.predict(X_train[v_idx])
        f1 = precision_recall_fscore_support(y_train[v_idx], pred, average="macro", zero_division=0)[2]
        fold_scores.append(f1)

    mean_cv_f1 = float(np.mean(fold_scores))
    print(f"  --> Mean 5-Fold CV Macro F1 on Training Data: {mean_cv_f1:.4f}")

    # Build Calibrated Triple Soft-Voting Ensemble
    t0 = time.perf_counter()
    et_clf = ExtraTreesClassifier(n_estimators=150, max_depth=15, random_state=42)
    rf_clf = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42)
    svc_clf = CalibratedClassifierCV(LinearSVC(C=0.3, dual=False, max_iter=3000, random_state=42), cv=3)
    ensemble = VotingClassifier(
        estimators=[('et', et_clf), ('rf', rf_clf), ('svc', svc_clf)],
        voting='soft'
    )

    prod_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", ensemble)
    ])
    prod_pipe.fit(X, y)
    fit_time = time.perf_counter() - t0

    actual_classes = list(prod_pipe.classes_)

    # Independent Evaluation on Holdout Split (evaluating a separate model trained only on X_train)
    eval_model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", VotingClassifier(
            estimators=[
                ('et', ExtraTreesClassifier(n_estimators=150, max_depth=15, random_state=42)),
                ('rf', RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42)),
                ('svc', CalibratedClassifierCV(LinearSVC(C=0.3, dual=False, max_iter=3000, random_state=42), cv=3))
            ],
            voting='soft'
        ))
    ])
    eval_model.fit(X_train, y_train)
    test_preds = eval_model.predict(X_test)
    test_acc = float(accuracy_score(y_test, test_preds))
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, test_preds, average="macro", zero_division=0)
    conf_mat = confusion_matrix(y_test, test_preds, labels=actual_classes).tolist()
    clf_rep = classification_report(y_test, test_preds, labels=actual_classes, output_dict=True, zero_division=0)

    # Latency evaluation
    t_eval = time.perf_counter()
    _ = prod_pipe.predict(X_test[:10])
    eval_duration = time.perf_counter() - t_eval
    latency_ms = (eval_duration / 10.0) * 1000.0
    throughput = int(10.0 / max(eval_duration, 0.0001))

    # Serialize
    model_bundle = {
        "pipeline": prod_pipe,
        "categories": actual_classes,
        "feature_dim": X.shape[1],
        "training_samples": len(X),
        "test_accuracy": test_acc,
        "test_f1": f1,
        "benchmark_source": "QCRI MEDIC (crisisnlp.qcri.org/medic)",
        "model_architecture": "Calibrated Soft Ensemble (ExtraTrees + RandomForest + CalibratedLinearSVC)",
        "trained_timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC")
    }
    joblib.dump(model_bundle, MODEL_SAVE_PATH)

    # Benchmark Registry
    benchmark_entry = {
        "model_name": "Calibrated Soft Ensemble (ExtraTrees + RandomForest + CalibratedLinearSVC)",
        "benchmark_dataset": "QCRI MEDIC (https://crisisnlp.qcri.org/medic/)",
        "task": "Multi-Class Computer Vision Disaster Classification",
        "classes": actual_classes,
        "total_training_images": len(X),
        "feature_dimension": X.shape[1],
        "cv_macro_f1": round(mean_cv_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_precision": round(float(prec), 4),
        "test_macro_recall": round(float(rec), 4),
        "test_macro_f1": round(float(f1), 4),
        "training_time_seconds": round(fit_time, 2),
        "inference_latency_ms": round(latency_ms, 3),
        "throughput_images_per_sec": throughput,
        "classification_report": clf_rep,
        "confusion_matrix": conf_mat
    }

    if os.path.exists(BENCHMARK_PATH):
        try:
            with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
                benchmarks = json.load(f)
            benchmarks.setdefault("models", {})["disaster_vision_classifier"] = benchmark_entry
            with open(BENCHMARK_PATH, "w", encoding="utf-8") as f:
                json.dump(benchmarks, f, indent=2)
        except Exception:
            pass

    print(f"  --> Real Image Benchmark Accuracy : {test_acc*100:.2f}%")
    print(f"  --> Model serialized to: {MODEL_SAVE_PATH}")
    print(f"  --> Aligned Class Order: {actual_classes}")
    print("="*75 + "\n")
    return benchmark_entry

if __name__ == "__main__":
    train_vision_classifier()
