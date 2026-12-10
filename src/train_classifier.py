"""
train_classifier.py — Phase 3: Train and honestly evaluate the gesture classifier.

Run:
    python src\\train_classifier.py

What it does
────────────
1. Loads data/raw_landmarks/landmarks.csv and checks that all configured gestures exist.
2. Uses a chronological split (last 20% of each gesture's recording = test set),
   avoiding data leakage between nearly identical consecutive webcam frames.
3. Applies left/right MIRROR AUGMENTATION to training data so both hands work.
4. Trains StandardScaler -> MLP(128-64-32) and evaluates on held-out test frames
   (both original hand and mirrored = simulated other hand).
5. Saves report to docs/training_report.txt and matrix to docs/confusion_matrix.png.
6. Retrains on ALL data (+ mirror), computes dual-hand OOD centroids & radii
   for false-positive rejection, and saves gesture_classifier.pkl + label_map.json.
"""

import json
import shutil
import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

import config

TEST_FRACTION = 0.20
DOCS_DIR = config.ROOT_DIR / "docs"


def _make_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            solver="adam",
            max_iter=500,
            random_state=42,
            early_stopping=True,
            n_iter_no_change=20,
            verbose=False,
        )),
    ])


def _mirror_x(X: np.ndarray) -> np.ndarray:
    """Flip the hand left<->right: features are [x0,y0,x1,y1,...], so negate every x."""
    Xm = X.copy()
    Xm[:, 0::2] *= -1
    return Xm


def _with_mirror(X: np.ndarray, y: np.ndarray):
    return np.vstack([X, _mirror_x(X)]), np.concatenate([y, y])


def _confusion_matrix_text(cm: np.ndarray, labels: list[str]) -> str:
    col_w = max(len(l) for l in labels) + 2
    lines = ["Confusion matrix (rows = true, cols = predicted):",
             " " * col_w + "".join(f"{l:>{col_w}}" for l in labels)]
    for i, name in enumerate(labels):
        lines.append(f"{name:<{col_w}}" + "".join(f"{cm[i, j]:>{col_w}}" for j in range(len(labels))))
    return "\n".join(lines)


def _save_confusion_image(cm: np.ndarray, labels: list[str], path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 7))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Gesture Genix — Confusion Matrix (held-out test set)")
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"[SAVED] Confusion matrix image -> {path}")
    except Exception as e:
        print(f"[WARN] Could not save confusion matrix image ({e})")


def _compute_dual_ood_bounds(pipeline: Pipeline, X: np.ndarray, y: np.ndarray, classes: list[str]):
    """
    Compute scaled centroids & 98th-percentile radii separately for original
    and mirrored hand orientations so left/right hands each match their own cluster.
    """
    scaler = pipeline.named_steps["scaler"]
    X_orig_scaled = scaler.transform(X)
    X_mirr_scaled = scaler.transform(_mirror_x(X))

    centroids: dict[str, list[np.ndarray]] = {}
    radii: dict[str, list[float]] = {}
    for class_idx, cls in enumerate(classes):
        mask = y == class_idx
        if not np.any(mask):
            continue
        cls_centroids = []
        cls_radii = []
        for pts in (X_orig_scaled[mask], X_mirr_scaled[mask]):
            c = pts.mean(axis=0)
            dists = np.linalg.norm(pts - c, axis=1)
            r = float(np.percentile(dists, 98)) if len(dists) >= 5 else float(np.max(dists))
            cls_centroids.append(c)
            cls_radii.append(max(r, 1e-3))
        centroids[cls] = cls_centroids
        radii[cls] = cls_radii
    return centroids, radii


def main() -> None:
    # ── 1. Load and validate dataset ──────────────────────────────────────
    if not config.LANDMARKS_CSV.exists():
        print(f"[ERROR] Dataset not found: {config.LANDMARKS_CSV}")
        print("        Run  python src\\data_collector.py  first.")
        sys.exit(1)

    df = pd.read_csv(config.LANDMARKS_CSV)
    before = len(df)
    df = df.dropna().reset_index(drop=True)
    if len(df) != before:
        print(f"[WARN] Removed {before - len(df)} rows with missing values.")
    print(f"[INFO] Loaded {len(df)} samples from {config.LANDMARKS_CSV}")

    counts = df["label"].value_counts()
    print("\n--- Sample counts --------------------------------------")
    for label in list(config.GESTURE_LABELS.values()) + ([config.NONE_LABEL] if config.NONE_LABEL in counts else []):
        n = int(counts.get(label, 0))
        note = "  [MISSING]" if n == 0 else ("  [WARN] low (<50)" if n < 50 else "")
        print(f"  {label:14s} {n:5d}{note}")
    print()

    missing = [g for g in config.GESTURE_LABELS.values() if counts.get(g, 0) == 0]
    if missing:
        print(f"[ERROR] No data for: {missing}")
        print("        Record these with  python src\\data_collector.py  and run again.")
        sys.exit(1)

    X = df.drop(columns=["label"]).values.astype(np.float32)
    le = LabelEncoder()
    y = le.fit_transform(df["label"].values)
    classes = le.classes_.tolist()

    # ── 2. Chronological split: last 20% of each gesture = test ──────────
    train_idx, test_idx = [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        cut = int(len(idx) * (1 - TEST_FRACTION))
        train_idx.extend(idx[:cut])
        test_idx.extend(idx[cut:])
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # ── 3. Mirror augmentation (train only) ──────────────────────────────
    X_train_aug, y_train_aug = _with_mirror(X_train, y_train)
    print(f"[INFO] Train: {len(X_train)} (+ mirrored copies = {len(X_train_aug)})"
          f"  |  Test (held-out, latest recordings): {len(X_test)}\n")

    # ── 4. Train + evaluate ──────────────────────────────────────────────
    print("[INFO] Training for evaluation …")
    eval_model = _make_pipeline()
    eval_model.fit(X_train_aug, y_train_aug)

    y_pred = eval_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    y_pred_m = eval_model.predict(_mirror_x(X_test))
    acc_m = accuracy_score(y_test, y_pred_m)

    report = classification_report(y_test, y_pred, target_names=classes, digits=3, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    cm_text = _confusion_matrix_text(cm, classes)

    print(f"\nHeld-out test accuracy (original hand)       : {acc * 100:.2f}%")
    print(f"Held-out test accuracy (mirrored = other hand): {acc_m * 100:.2f}%\n")
    print("Classification report (precision / recall / F1):")
    print(report)
    print(cm_text + "\n")

    # ── 5. Save report files ─────────────────────────────────────────────
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = DOCS_DIR / "training_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Gesture Genix — Training Report\n")
        f.write(f"Dataset: {config.LANDMARKS_CSV.name}  ({len(df)} samples)\n")
        f.write(f"Train: {len(X_train)} (+ mirror augmentation)  |  "
                f"Test (last {int(TEST_FRACTION*100)}% of each gesture): {len(X_test)}\n\n")
        f.write(f"Held-out test accuracy (original hand): {acc * 100:.2f}%\n")
        f.write(f"Held-out test accuracy (mirrored / other hand): {acc_m * 100:.2f}%\n\n")
        f.write(report + "\n" + cm_text + "\n")
    print(f"[SAVED] Report -> {report_path}")
    _save_confusion_image(cm, classes, DOCS_DIR / "confusion_matrix.png")

    # ── 6. Backup old model, train final model on ALL data, save ─────────
    if config.MODEL_PATH.exists():
        backup = config.MODEL_PATH.with_name("gesture_classifier_OLD_synthetic.pkl")
        if not backup.exists():
            shutil.copy2(config.MODEL_PATH, backup)
            print(f"[BACKUP] Old model kept at -> {backup}")

    print("\n[INFO] Training final model on all data (+ mirror) …")
    X_all, y_all = _with_mirror(X, y)
    final_model = _make_pipeline()
    final_model.fit(X_all, y_all)

    centroids, radii = _compute_dual_ood_bounds(final_model, X, y, classes)

    model_bundle = {
        "pipeline": final_model,
        "label_encoder": le,
        "centroids": centroids,
        "radii": radii,
    }
    joblib.dump(model_bundle, config.MODEL_PATH)
    print(f"[SAVED] Model -> {config.MODEL_PATH}")

    label_map = {int(i): cls for i, cls in enumerate(classes)}
    with open(config.LABEL_MAP_PATH, "w") as f:
        json.dump(label_map, f, indent=2)
    print(f"[SAVED] Label map -> {config.LABEL_MAP_PATH}")
    print("\n[OK] Done. Run  python src\\inference.py  or  python src\\web\\app.py  to test live.")


if __name__ == "__main__":
    main()
