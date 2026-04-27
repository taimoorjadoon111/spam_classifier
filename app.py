"""
app.py
------
Flask web server for the Spam Email Classifier UI.
Run: python app.py
Then open: http://localhost:5000
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from flask import Flask, request, jsonify, send_from_directory
from train import load_model

app = Flask(__name__, static_folder="ui", static_url_path="")

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")

# Load model once on startup
try:
    model, scaler = load_model(OUTPUT_DIR)
    print("[app] Model loaded and ready ✓")
except Exception as e:
    print(f"[app] ERROR loading model: {e}")
    print("[app] Run main.py first to train and save the model.")
    model, scaler = None, None


# Column names in exact order (must match training data)
FEATURE_NAMES = [
    "word_freq_make","word_freq_address","word_freq_all","word_freq_3d",
    "word_freq_our","word_freq_over","word_freq_remove","word_freq_internet",
    "word_freq_order","word_freq_mail","word_freq_receive","word_freq_will",
    "word_freq_people","word_freq_report","word_freq_addresses","word_freq_free",
    "word_freq_business","word_freq_email","word_freq_you","word_freq_credit",
    "word_freq_your","word_freq_font","word_freq_000","word_freq_money",
    "word_freq_hp","word_freq_hpl","word_freq_george","word_freq_650",
    "word_freq_lab","word_freq_labs","word_freq_telnet","word_freq_857",
    "word_freq_data","word_freq_415","word_freq_85","word_freq_technology",
    "word_freq_1999","word_freq_parts","word_freq_pm","word_freq_direct",
    "word_freq_cs","word_freq_meeting","word_freq_original","word_freq_project",
    "word_freq_re","word_freq_edu","word_freq_table","word_freq_conference",
    "char_freq_;","char_freq_(","char_freq_[","char_freq_!","char_freq_$",
    "char_freq_hash","capital_run_length_average","capital_run_length_longest",
    "capital_run_length_total"
]

# Words that are strong spam indicators (from the dataset features)
SPAM_WORDS = ["free","money","credit","order","remove","your","you",
              "000","business","email","internet","addresses","over","our"]

HAM_WORDS  = ["george","hp","hpl","meeting","re","edu","lab","labs",
              "telnet","conference","project","data","technology","table"]


def text_to_features(text: str) -> np.ndarray:
    """
    Convert raw email text to the 57 numeric features the model expects.
    Computes word frequencies, char frequencies, and capital run lengths.
    """
    words = text.lower().split()
    total_words = max(len(words), 1)
    chars = list(text)
    total_chars = max(len(chars), 1)

    features = []

    # Word frequency features (48)
    word_feature_names = [f.replace("word_freq_", "") for f in FEATURE_NAMES
                          if f.startswith("word_freq_")]
    for word in word_feature_names:
        count = sum(1 for w in words if w.strip(".,!?;:()[]$#") == word)
        features.append(round(count / total_words * 100, 2))

    # Char frequency features (6)
    char_map = {";": 0, "(": 0, "[": 0, "!": 0, "$": 0, "#": 0}
    for c in chars:
        if c in char_map:
            char_map[c] += 1
    for c in [";", "(", "[", "!", "$", "#"]:
        features.append(round(char_map[c] / total_chars * 100, 2))

    # Capital run length features (3)
    runs = []
    current_run = 0
    for c in text:
        if c.isupper():
            current_run += 1
        else:
            if current_run > 0:
                runs.append(current_run)
            current_run = 0
    if current_run > 0:
        runs.append(current_run)

    avg_caps = round(sum(runs) / max(len(runs), 1), 2)
    longest  = max(runs) if runs else 0
    total    = sum(runs)
    features.extend([avg_caps, longest, total])

    return np.array(features).reshape(1, -1)


def get_triggered_words(text: str) -> dict:
    """Return which spam/ham indicator words appeared in the text."""
    words_lower = set(text.lower().split())
    found_spam = [w for w in SPAM_WORDS if w in words_lower]
    found_ham  = [w for w in HAM_WORDS  if w in words_lower]
    return {"spam_words": found_spam, "ham_words": found_ham}


@app.route("/")
def index():
    return send_from_directory("ui", "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Run main.py first."}), 500

    data = request.get_json()
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No email text provided."}), 400

    try:
        features   = text_to_features(text)
        scaled     = scaler.transform(features)
        prediction = int(model.predict(scaled)[0])
        proba      = model.predict_proba(scaled)[0]
        confidence = round(float(proba[prediction]) * 100, 1)
        triggered  = get_triggered_words(text)

        return jsonify({
            "prediction" : prediction,           # 0 = ham, 1 = spam
            "label"      : "SPAM" if prediction == 1 else "HAM",
            "confidence" : confidence,
            "spam_prob"  : round(float(proba[1]) * 100, 1),
            "ham_prob"   : round(float(proba[0]) * 100, 1),
            "spam_words" : triggered["spam_words"],
            "ham_words"  : triggered["ham_words"],
            "word_count" : len(text.split()),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/status")
def status():
    return jsonify({"model_loaded": model is not None})


if __name__ == "__main__":
    print("\n" + "="*50)
    print("  Spam Classifier — Web UI")
    print("  Open: http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=False, port=5000)