# ❤️ Heart Disease Risk Predictor

A Flask web application that predicts heart disease risk from patient health data using machine learning. Trained on the UCI Heart Disease dataset with five different ML algorithms, selected through hyperparameter tuning and cross-validation — not just a single lucky train/test split.

> ⚠️ **Disclaimer:** This project is for educational purposes only. It is **not** a substitute for professional medical diagnosis. Always consult a qualified healthcare provider for medical concerns.

---

## 🔍 Overview

Given 13 clinical inputs (age, chest pain type, cholesterol, resting ECG, etc.), the app predicts the likelihood of heart disease and displays a risk level (Low / Moderate / High) along with the model's confidence.

Five models are trained and compared — **KNN, Logistic Regression, SVM, Decision Tree, and Random Forest** — plus a soft-voting ensemble of all five. The best-performing model is automatically selected and served through a clean, responsive web UI.

**Current best model:** Logistic Regression
**Cross-validated ROC-AUC:** ≈ 0.91
**Held-out test accuracy:** ≈ 84%

---

## ✨ Features

- 🧠 Trains and compares **5 ML models** with `GridSearchCV` hyperparameter tuning
- 📊 Model selection based on **repeated stratified cross-validation** (50 evaluations), not a single split
- 🔒 **Leak-free preprocessing** — scaler is fit only on training data
- 🖥️ Clean, form-based web UI with real-time input validation and progress tracking
- 📈 Animated ECG-style visualization that reacts to predicted risk level
- ✅ Server-side validation on every field (type + allowed range)
- 🧪 CLI tool to test predictions without running the web server

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Backend | Flask (Python) |
| ML / Data | scikit-learn, pandas, numpy |
| Frontend | HTML, CSS, vanilla JavaScript |
| Model persistence | pickle |

---

## 📁 Project Structure

```
heart-disease-predictor/
├── app/
│   ├── app.py              # Flask server + routes
│   ├── predict.py          # HeartDiseasePredictor class
│   └── models/              # Trained model artifacts (.pkl)
├── templates/
│   └── index.html           # Form UI
├── static/
│   ├── css/style.css
│   └── js/script.js
├── training/
│   └── training_model.py    # Trains all 5 models, saves the best
├── data/
│   └── heart.csv            # Training dataset (303 patients)
├── tests/
│   └── test_prediction.py   # CLI tool to test predictions manually
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- pip

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/heart-disease-predictor.git
cd heart-disease-predictor
```

### 2. Set up a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
python app/app.py
```

Open **http://127.0.0.1:5000** in your browser. 🎉

Trained model artifacts are already included in `app/models/`, so the app works right out of the box — no training required.

---

## 🔁 (Re)training the models

Only needed if you change the dataset or want to retrain from scratch:

```bash
python training/training_model.py
```

This reads `data/heart.csv`, tunes all 5 models with cross-validation, prints a full comparison table + confusion matrix, and saves fresh artifacts to `app/models/`:
`heartmodel.pkl`, `scaler.pkl`, `feature_names.pkl`, `all_models.pkl`, `model_info.pkl`.

---

## 🧪 Test predictions from the terminal

No need to spin up the web server to sanity-check the model:

```bash
python tests/test_prediction.py
```

---

## 📊 Model Performance

| Metric | Score |
|---|---|
| Cross-validated ROC-AUC | ~0.91 |
| Held-out test accuracy | ~84% |
| Evaluation method | 5-fold × 10-repeat stratified cross-validation |

No model trained on 303 patient records can be 100% accurate — and no real diagnostic tool, AI or clinical, is either. This project prioritizes an **honest, leak-free** evaluation over an inflated accuracy number, so the reported metrics reflect real generalization performance.

---

## 🖼️ Input Features

| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | 0 = Female, 1 = Male |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mmHg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (0/1) |
| `restecg` | Resting ECG results (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (0/1) |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of peak exercise ST segment (0–2) |
| `ca` | Number of major vessels colored by fluoroscopy (0–4) |
| `thal` | Thalassemia (0–3) |

---

## 🗺️ Roadmap / Ideas for future improvement

- [ ] Add a REST API endpoint returning raw JSON (no form) for programmatic use
- [ ] Dockerize the app for easier deployment
- [ ] Add model explainability (e.g. SHAP values) to the result screen
- [ ] Deploy a live demo (Render / Railway / Hugging Face Spaces)

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome. Feel free to open an issue or submit a pull request.

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgements

- Dataset: [UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)
- Built with [scikit-learn](https://scikit-learn.org/) and [Flask](https://flask.palletsprojects.com/)
