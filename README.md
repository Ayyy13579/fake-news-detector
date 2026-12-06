# Fake News Detector

A machine-learning pipeline that classifies news headlines and articles as **Fake** or **Real**, with an interactive command-line tool for single, batch, and multi-model predictions.

Built with Python, NLTK, and scikit-learn.

---

## Features

- **Full NLP preprocessing**: lowercasing, URL/number/punctuation removal, tokenisation, stop-word removal, and POS-aware lemmatisation
- **Hybrid TF-IDF features**: word n-grams (1–2) capture *vocabulary*; character n-grams (3–5) capture *writing style*; the two are stacked into one feature matrix
- **Three models compared**: Logistic Regression, Multinomial Naive Bayes, Random Forest. The best one (by F1) is saved automatically
- **Evaluation report**: accuracy, precision, recall, F1, confusion matrix, and the top words that push a prediction toward Fake or Real
- **Interactive CLI** with confidence scores and a probability breakdown for every prediction

---

## How it works

```
Raw text
  → Preprocessing (clean → tokenise → remove stop-words → lemmatise)
  → TF-IDF  (word 1–2 grams  +  char 3–5 grams, stacked)
  → Logistic Regression / Naive Bayes / Random Forest
  → Evaluation + plots → best model saved with joblib
```

## Project structure

```
fake-news-detector/
├── fakenews_train.py        # preprocessing, training, evaluation, saving the model
├── fakenews_cli.py          # interactive prediction menu
├── fakenews_dataset.csv     # dataset (columns: text, label) – see "Dataset"
├── requirements.txt
├── README.md
├── .gitignore
└── (generated, git-ignored) *.pkl model files, fakenews_test_predictions.csv, outputs/
```

---

## Getting started

```bash
# 1. Clone
git clone https://github.com/<your-username>/fake-news-detector.git
cd fake-news-detector

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the models
python fakenews_train.py

# 5. Run the CLI
python fakenews_cli.py
```

NLTK data (stopwords, WordNet, tokenizer, POS tagger) is downloaded automatically on first run.

---

## CLI usage

```
══════════════════════════════════════════════════
   FAKE NEWS DETECTION SYSTEM
══════════════════════════════════════════════════
  1.  Check a single headline / article
  2.  Batch prediction from CSV file
  3.  Compare all models on one sentence
  4.  Exit
```

| Option | What it does |
|---|---|
| **1. Single check** | Enter a headline or article; get the label, confidence, and a Fake/Real probability bar |
| **2. Batch mode** | Provide a CSV with a `text` column; get a results CSV with prediction and confidence per row |
| **3. Compare models** | Retrains all three models in memory and shows each model's verdict side by side |

**Example output**

```
  Prediction  : 🛑 FAKE NEWS
  Confidence  : 91.4%

  Probability breakdown:
    🛑 Fake   91.4%  ████████████████████████████████████
    ✅ Real    8.6%  ███
```

---

## Dataset

The scripts expect a CSV with two columns:

| Column | Description |
|---|---|
| `text` | Headline or article text |
| `label` | `Fake` or `Real` |

Describe your data source here (name, size, class balance, link). If the dataset is too large or its licence forbids redistribution, don't commit it. Link to it instead and tell users where to place the file.


---

## Tech stack

Python · pandas · NumPy · scikit-learn · NLTK · SciPy · matplotlib · seaborn · joblib

---

## 📄 License

MIT. See `LICENSE`.

---

## Web app (React + FastAPI)

Paste any headline or article into the browser and get a Fake/Real verdict, a confidence bar, a side-by-side comparison of all three models, and the words that influenced the result. Low-confidence predictions are shown as **Not sure** instead of being forced into a label.

```
React (Vite)  ──POST /api/predict──▶  FastAPI (api.py)  ──▶  TF-IDF + sklearn models
```

**Run in development** (two terminals):

```bash
pip install -r requirements.txt
uvicorn api:app --reload              # terminal 1: API on :8000 (trains automatically on first run)

cd frontend && npm install && npm run dev   # terminal 2: UI on :5173
```

**Run as one server:** `cd frontend && npm run build`, then `uvicorn api:app` and open http://localhost:8000.

| Endpoint | Description |
|---|---|
| `POST /api/predict` | Body `{"text": "...", "model": "Naive Bayes"}` (`model` optional). Returns verdict, probabilities, per-model comparison and influential words |
| `GET /api/models` | Model names, test metrics and training-set size |

### Limitations

The model learns vocabulary and writing style from its training data. It does **not** check facts, and the bundled dataset is small (about 200 headlines), so results on arbitrary real-world text will be unreliable. To improve it, train on a larger labelled dataset (e.g. ISOT or WELFake from Kaggle) with `text` and `label` (`Fake`/`Real`) columns: `python fakenews_train.py path/to/data.csv`, then restart the API.
