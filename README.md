# ❤️ Heart Disease Risk Predictor
### End-to-End Machine Learning Classification Web App

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-name.streamlit.app)

---

## 📌 Project Overview

A complete machine learning pipeline that predicts whether a patient is at risk of **heart disease** based on clinical features — from raw data to a deployed interactive web application.

| Item | Details |
|------|---------|
| **Problem Type** | Binary Classification |
| **Dataset** | Cleveland Heart Disease (UCI ML Repository) |
| **Model** | Random Forest Classifier |
| **Accuracy** | ~85% |
| **ROC-AUC** | ~0.91 |
| **Deployment** | Streamlit Cloud |

---

## 🗂️ Project Structure

```
heart-disease-predictor/
│
├── heart_disease_classification.ipynb   # Full EDA + Training notebook
├── app.py                               # Streamlit web application
├── model.pkl                            # Trained Random Forest model
├── scaler.pkl                           # Fitted StandardScaler
├── requirements.txt                     # Python dependencies
└── README.md
```

---

## 📊 Dataset

**Cleveland Heart Disease Dataset**
- **Source:** [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/Heart+Disease) / [Kaggle](https://www.kaggle.com/datasets/cherngs/heart-disease-cleveland-uci)
- **Rows:** 303 patients
- **Features:** 13 clinical features
- **Target:** 0 = No Heart Disease, 1 = Heart Disease Present

### Features Description

| Feature | Description |
|---------|-------------|
| `age` | Age in years |
| `sex` | Sex (1=Male, 0=Female) |
| `cp` | Chest pain type (1–4) |
| `trestbps` | Resting blood pressure (mmHg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (1=True) |
| `restecg` | Resting ECG results (0–2) |
| `thalach` | Max heart rate achieved |
| `exang` | Exercise induced angina (1=Yes) |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of peak exercise ST segment |
| `ca` | Number of major vessels (0–3) |
| `thal` | Thalassemia (3=Normal, 6=Fixed, 7=Reversible) |

---

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/heart-disease-predictor.git
cd heart-disease-predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate model files (run notebook)
Open and run `heart_disease_classification.ipynb` in Jupyter to generate `model.pkl` and `scaler.pkl`.

### 4. Launch the app
```bash
streamlit run app.py
```

---

## ☁️ Deploy to Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set **Main file:** `app.py`
5. Click **Deploy!**

---

## 🔬 ML Pipeline

```
Raw Data → EDA → Preprocessing → Train/Test Split
    → StandardScaler → Random Forest → Evaluation → Save (.pkl)
                                                         ↓
                                               Streamlit Web App
```

### Model Performance
| Metric | Score |
|--------|-------|
| Accuracy | ~85% |
| Precision | ~84% |
| Recall | ~86% |
| F1-Score | ~85% |
| ROC-AUC | ~0.91 |
| CV Score (5-fold) | ~84% |

---

## ⚠️ Disclaimer

This application is **for educational purposes only**. It is not a substitute for professional medical advice, diagnosis, or treatment.

---

## 🛠️ Built With

- Python 3.10
- Scikit-learn
- Pandas & NumPy
- Matplotlib & Seaborn
- Streamlit

---

*Made with ❤️ as a Machine Learning portfolio project.*
"# heart-disease-predictor" 
