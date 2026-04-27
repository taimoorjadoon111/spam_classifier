"""
evaluate.py
-----------
Evaluate model performance using standard classification metrics.

Metrics explained:
  Accuracy  : what % of all emails were labelled correctly
  Precision : of all emails we called 'spam', how many were actually spam?
  Recall    : of all actual spam emails, how many did we catch?
  F1 Score  : harmonic mean of precision and recall (best single metric)
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def evaluate_model(model, X_test, y_test) -> dict:
    """Run predictions and compute all metrics."""
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy"  : accuracy_score(y_test, y_pred),
        "precision" : precision_score(y_test, y_pred),
        "recall"    : recall_score(y_test, y_pred),
        "f1_score"  : f1_score(y_test, y_pred),
        "confusion_matrix" : confusion_matrix(y_test, y_pred),
        "y_pred"    : y_pred,
        "y_test"    : np.array(y_test),
    }

    print("\n" + "="*50)
    print("        MODEL EVALUATION RESULTS")
    print("="*50)
    print(f"  Accuracy   :  {metrics['accuracy']  * 100:.2f} %")
    print(f"  Precision  :  {metrics['precision'] * 100:.2f} %")
    print(f"  Recall     :  {metrics['recall']    * 100:.2f} %")
    print(f"  F1 Score   :  {metrics['f1_score']  * 100:.2f} %")
    print("="*50)

    print("\n--- Confusion Matrix ---")
    cm = metrics["confusion_matrix"]
    print(f"  True  Ham  (correct) : {cm[0][0]}")
    print(f"  False Spam (wrong)   : {cm[0][1]}")
    print(f"  False Ham  (wrong)   : {cm[1][0]}")
    print(f"  True  Spam (correct) : {cm[1][1]}")

    print("\n--- Full Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

    return metrics


def predict_single(model, scaler, feature_values: list) -> str:
    """
    Predict if a single email is spam or ham.
    feature_values : list of 57 numeric features in the same order as the dataset columns
    """
    import numpy as np
    X = np.array(feature_values).reshape(1, -1)
    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0]
    label = "SPAM" if prediction == 1 else "HAM"
    confidence = probability[prediction] * 100
    print(f"\n[predict] Result → {label}  (confidence: {confidence:.1f}%)")
    return label