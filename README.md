# MedPredict ML — Multi-Category Disease Prediction & Clinical Triage

**[Open the free MedPredict research demo](https://mak-t800.github.io/disease-prediction/)** | [Split Cloud Deploy Guide (Vercel + Render / Railway)](DEPLOY.md) | [Local Flask setup and study details](screening/README.md) | [Web build notes](pages_src/README.md)

Use fictional inputs only. The public site processes cases in the browser and is intended for noncommercial education. No diagnosis, clinical care or live monitoring. The browser version supports the symptom picker, twelve research models and Print / Save PDF. Free-text extraction, automated symptom triage and server-generated PDFs remain in the local app.

An end-to-end Machine Learning pipeline and interactive Flask web application that predicts diseases from symptoms across **66 clinical conditions** and **168 unified symptoms**, spanning:

- **Day-to-Day & Common (15 conditions):** Common Cold, Influenza (Seasonal Flu), Allergy, Acute Sinusitis, Acute Bronchitis, GERD, Gastroenteritis, UTI, Iron Deficiency Anemia, Anxiety/Panic Disorder, Acne, Fungal Infection, Peptic Ulcer Disease, Hemorrhoids, Drug Reaction.
- **Oncology / Cancer (10 conditions):** Brain Tumor (Intracranial Neoplasm), Lung Cancer, Colorectal Cancer, Breast Cancer, Leukemia, Lymphoma, Pancreatic Cancer, Stomach (Gastric) Cancer, Melanoma (Skin Cancer), Bladder Cancer.
- **Brain & Neurological (14 conditions):** Ischemic Stroke / TIA, Brain Hemorrhage (Intracerebral), Meningitis, Encephalitis, Epilepsy, Parkinson's Disease, Alzheimer's Disease / Dementia, Multiple Sclerosis (MS), Concussion (Mild TBI), Bell's Palsy, Cluster Headache, Migraine, Cervical Spondylosis, Benign Paroxysmal Positional Vertigo.
- **Infectious & Tropical (13 conditions):** Malaria, Dengue, Typhoid, Tuberculosis, Pneumonia, Chicken Pox, Hepatitis A/B/C/D/E, AIDS, Impetigo.
- **Chronic, Metabolic & Organ (14 conditions):** Heart Attack, Type 2 Diabetes, Hypertension, Hypoglycemia, Hypothyroidism, Hyperthyroidism, Bronchial Asthma, Jaundice, Chronic Cholestasis, Alcoholic Hepatitis, Osteoarthritis, Arthritis, Psoriasis, Varicose Veins.

> **Medical Disclaimer:** This project is strictly for educational and informational symptom screening. It does **not** diagnose cancer, neurological disorders, or any medical condition and is not a substitute for professional medical evaluation or emergency care.

---

## Architecture

- **`scripts/fetch_public_data.py`** — Downloads the open-source `itachi9604/healthcare-chatbot` symptom-disease CSVs into `data/raw/`.
- **`ml/clinical_catalog.py`** — Canonical symptom/disease normalization, body-system taxonomy, and clinical profiles for the 25 augmented Oncology, Brain/Neurological, and Day-to-Day diseases.
- **`ml/build_dataset.py`** — Cleans raw CSVs, unifies 168 symptom features, synthesizes realistic full and partial (2–4 symptom) patient presentations (8,448 train / 2,112 test / 2,112 partial-test samples), and writes JSON catalogs.
- **`ml/nlp_extractor.py`** — Hybrid free-text symptom extractor combining 200+ clinical synonyms, clause-aware negation detection (`"no fever"`, `"not vomiting"`), and TF-IDF character n-gram fuzzy matching for typos.
- **`ml/train.py`** — Trains and compares `LogisticRegression`, `RandomForest`, `LightGBM`, and a calibrated `SoftVotingEnsemble`, exporting `models/disease_model.joblib` and `models/metrics.json`.
- **`ml/predictor.py`** — Unified inference engine with per-disease supporting symptom attribution, interactive missing hallmark symptom suggestions, Oncology/Neurological screening watch, and red-flag urgency triage.
- **`app.py` + `templates/` + `static/`** — Flask REST API and interactive symptom-checker web UI.

---

## Verified Model Benchmarks (`models/metrics.json`)

Evaluated on **2,112 held-out full-presentation test cases** and **2,112 held-out partial-symptom test cases** (2–3 symptoms per case):

| Model | Full Top-1 | Full Top-3 | Full Top-5 | Full Macro F1 | Partial (2–3 Sym) Top-3 | Partial Log-Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LogisticRegression | 96.3% | 99.3% | 99.7% | 96.3% | 93.7% | 0.8248 |
| RandomForest | 94.5% | 99.0% | 99.7% | 94.4% | 91.7% | 1.0647 |
| LightGBM | 94.5% | 98.4% | 99.3% | 94.5% | 89.4% | 1.4089 |
| **SoftVotingEnsemble (Deployed)** | **95.5%** | **98.9%** | **99.7%** | **95.5%** | **91.9%** | **0.8072** |

### Per-Category Held-Out Accuracy (`SoftVotingEnsemble`)
- **Day-to-Day & Common:** 97.9% Top-1 / 100.0% Top-3
- **Oncology (Cancer):** 97.2% Top-1 / 99.4% Top-3
- **Brain & Neurological:** 96.4% Top-1 / 99.6% Top-3
- **Chronic, Metabolic & Organ:** 97.8% Top-1 / 99.8% Top-3
- **Infectious & Tropical:** 88.0% Top-1 / 95.4% Top-3

---

## Running Locally (Windows PowerShell)

Use your Python 3.13 installation:

```powershell
$PY = "C:\Users\mak\AppData\Local\Programs\Python\Python313\python.exe"

# 1. (Optional) Re-download public raw CSVs
& $PY scripts/fetch_public_data.py

# 2. Rebuild cleaned + augmented datasets
& $PY ml/build_dataset.py

# 3. Retrain models & refresh metrics.json
& $PY ml/train.py

# 4. Run end-to-end automated verification tests
& $PY -m unittest discover -s tests -v

# 5. Launch the web application on http://127.0.0.1:5000
& $PY app.py
```

---

## REST API Endpoints

- `GET /` — Interactive Symptom Checker & Triage UI
- `GET /api/health` — Model readiness status & class/feature counts
- `GET /api/symptoms` — Categorized symptom catalog, body systems, and 1-click clinical test presets
- `GET /api/model-info` — Held-out evaluation metrics and classifier comparison
- `POST /api/extract-symptoms` — Free-text NLP symptom & negation extraction (`{"text": "..."}`)
- `POST /api/predict` — Unified prediction (`{"symptoms": [...], "text": "...", "top_k": 5}`)
