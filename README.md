# 🛡️ SpamShield — Email Spam Classifier

A machine learning project that classifies emails as **Spam** or **Ham (legitimate)** using a Multi-Layer Perceptron (MLP) Neural Network. Includes a full web UI built with Flask.

---

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | **94.25%** |
| Precision | **93.06%** |
| Recall | **92.29%** |
| F1 Score | **92.67%** |

---

## 📁 Project Structure

```
spam_classifier/
├── data/
│   └── Spam.csv               # Dataset (4,601 emails, 57 features)
├── src/
│   ├── preprocess.py          # Load, clean, normalize data
│   ├── train.py               # Build and train MLP model
│   ├── evaluate.py            # Accuracy, precision, recall, F1
│   └── visualize.py           # Generate charts
├── ui/
│   └── index.html             # Web UI frontend
├── outputs/                   # Saved model, scaler, charts
│   ├── mlp_model.pkl
│   ├── scaler.pkl
│   ├── 1_distribution.png
│   ├── 2_confusion_matrix.png
│   ├── 3_metrics.png
│   └── 4_loss_curve.png
├── notebooks/
│   └── exploration.ipynb      # (optional) EDA notebook
├── app.py                     # Flask web server
├── main.py                    # Full training pipeline
└── requirements.txt           # Python dependencies
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/spam_classifier.git
cd spam_classifier
```

### 2. Create virtual environment
```bash
python -m venv myvenv
myvenv\Scripts\activate       # Windows
source myvenv/bin/activate    # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add the dataset
Download `Spam.csv` and place it inside the `data/` folder:
```
spam_classifier/data/Spam.csv
```

---

## 🚀 How to Run

### Train the model
```bash
python main.py
```
This will:
- Load and preprocess the data
- Train the MLP model
- Evaluate and print results
- Save 4 charts to `outputs/`

### Launch the Web UI
```bash
python app.py
```
Then open your browser and go to:
```
http://localhost:5000
```

---

## 🌐 Web UI Features

- Paste any email text and get instant spam/ham prediction
- Confidence score with probability bars
- Spam and ham indicator word detection
- 4 sample emails to test (2 spam, 2 ham)
- `Ctrl + Enter` shortcut to analyze

---

## 🧠 Why MLP?

| Algorithm | Accuracy |
|-----------|----------|
| **MLP (chosen)** | **94.25%** |
| Bernoulli Naive Bayes | ~88% |
| Multinomial Naive Bayes | ~87% |
| Logistic Regression | ~92% |

MLP learns complex non-linear patterns between word frequencies which makes it more accurate than simpler algorithms on this dataset.

---

## 📦 Dataset

- **Source**: [Spambase Dataset — Kaggle](https://www.kaggle.com/datasets)
- **Size**: 4,601 emails
- **Features**: 57 numeric features (word frequencies, character frequencies, capital run lengths)
- **Target**: `spam` column (0 = Ham, 1 = Spam)
- **Class split**: 2,788 Ham · 1,813 Spam

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.12 | Core language |
| scikit-learn | MLP model, preprocessing, metrics |
| pandas | Data loading and manipulation |
| numpy | Numerical operations |
| matplotlib / seaborn | Charts and visualizations |
| Flask | Web server |
| joblib | Model saving and loading |

---

## 📈 Charts Generated

After running `main.py`, four charts are saved in `outputs/`:

1. **Email class distribution** — Spam vs Ham count
2. **Confusion matrix** — True/False positives and negatives
3. **Metrics comparison** — Accuracy, Precision, Recall, F1
4. **Training loss curve** — MLP convergence over iterations

---

## 👤 Author

Built as a machine learning learning project — step by step from data understanding to full web deployment.