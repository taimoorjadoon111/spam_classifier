"""
main.py
-------
Entry point — runs the full spam classifier pipeline in order:

  1. Preprocess  (load → check → split → normalize)
  2. Train       (build MLP → fit → save)
  3. Evaluate    (predict → metrics)
  4. Visualize   (charts → save to outputs/)

Run:
    python main.py
"""

import os
import sys

# ── make sure src/ is on the path ──────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocess import run_preprocessing
from train      import run_training
from evaluate   import evaluate_model
from visualize  import run_visualization


# ── configuration ──────────────────────────────────────────────────────────
DATA_PATH  = os.path.join(os.path.dirname(__file__), "data", "Spam.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")


def main():
    print("\n" + "="*50)
    print("   SPAM EMAIL CLASSIFIER  —  MLP Model")
    print("="*50 + "\n")

    # ── Step 1: Preprocess ─────────────────────────────────────────────────
    print("── STEP 1: PREPROCESSING ──────────────────────")
    X_train, X_test, y_train, y_test, scaler = run_preprocessing(DATA_PATH)

    # ── Step 2: Train ──────────────────────────────────────────────────────
    print("\n── STEP 2: TRAINING ───────────────────────────")
    model = run_training(X_train, y_train, scaler, OUTPUT_DIR)

    # ── Step 3: Evaluate ───────────────────────────────────────────────────
    print("\n── STEP 3: EVALUATION ─────────────────────────")
    metrics = evaluate_model(model, X_test, y_test)

    # ── Step 4: Visualize ──────────────────────────────────────────────────
    print("\n── STEP 4: VISUALIZATION ──────────────────────")
    run_visualization(model, metrics, y_train, y_test, OUTPUT_DIR)

    print("\n" + "="*50)
    print("   PIPELINE COMPLETE")
    print(f"   Charts saved in → {OUTPUT_DIR}/")
    print("="*50 + "\n")


if __name__ == "__main__":
    main()