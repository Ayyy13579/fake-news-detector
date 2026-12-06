# Fake News Detector

A full-stack machine-learning app that classifies news headlines and articles as **Fake** or **Real**. Paste any text into the React web interface and get a verdict, a confidence score, a comparison of three models, and the words that influenced the result.

Built with **React (Vite)**, **FastAPI**, **scikit-learn** and **NLTK**. A command-line interface is also included.

> **Important:** the model judges *vocabulary and writing style*, not factual accuracy. See [Limitations](#limitations).

---

## Features

### Web app (React)

- Paste any headline or article (up to 20,000 characters) and click **Analyze**, or press **Ctrl + Enter**
- **Verdict card** with a Fake / Real probability bar. Predictions below 60% confidence are shown as **Not sure** instead of being forced into a label
- **Model selector**: use the best model automatically, or pick Logistic Regression, Naive Bayes or Random Forest
- **Model comparison table** showing all three models' verdicts and probabilities side by side
- **Influential words**: the words that pushed the result toward Fake or Real
- Example headlines you can try with one click
- **Recent checks** (last 6, saved in your browser) that you can click to re-run
- Dark / light mode toggle, responsive layout, loading and error states

### Machine-learning pipeline

- **NLP preprocessing**: lowercasing, URL/number/punctuation removal, tokenisation, stop-word removal, POS-aware lemmatisation
- **Hybrid TF-IDF features**: word n-grams (1–2) capture *vocabulary*; character n-grams (3–5) capture *writing style*; both are stacked into one feature matrix
- **Three models**: Logistic Regression, Multinomial Naive Bayes, Random Forest. The best one by F1 score is chosen automatically
- **Evaluation report**: accuracy, precision, recall, F1, confusion matrix and plots

### Command-line tool

- Single prediction, batch prediction from a CSV file, and a model comparison mode

---

## How it works

```
Browser (React)
   │  POST /api/predict  { "text": "...", "model": "..." }
   ▼
FastAPI (api.py)
   → Preprocess (clean → tokenise → remove stop-words → lemmatise)
   → TF-IDF (word 1–2 grams + char 3–5 grams, stacked)
   → Logistic Regression / Naive Bayes / Random Forest
   ▼
JSON: verdict, confidence, per-model comparison, influential words
```

The influential words come from the Logistic Regression coefficients multiplied by each word's TF-IDF value in your text.

## Project structure

```
fake-news-detector/
├── api.py                   # FastAPI server (prediction endpoints, serves the built React app)
├── fakenews_train.py        # preprocessing, training, evaluation, saving the models
├── fakenews_cli.py          # command-line prediction menu
├── fakenews_dataset.csv     # bundled dataset (columns: text, label)
├── requirements.txt         # Python dependencies
├── frontend/                # React app (Vite)
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js       # dev server + proxy to the API
│   └── src/
│       ├── main.jsx
│       ├── App.jsx          # UI: input, result card, comparison, history
│       └── App.css          # styles and dark mode
├── README.md
└── .gitignore
```

Generated files (`*.pkl`, `fakenews_metrics.json`, `outputs/`) are created when you train and are not committed.

---

## Getting started

### Requirements

- Python 3.9 or newer
- Node.js 18 or newer (LTS recommended), from [nodejs.org](https://nodejs.org)

### 1. Clone and set up the backend

```bash
git clone https://github.com/Ayyy13579/fake-news-detector.git
cd fake-news-detector

python -m venv venv
```

Activate the virtual environment:

- **Windows (PowerShell):** `venv\Scripts\activate`
- **macOS / Linux:** `source venv/bin/activate`

Then install the dependencies and start the API:

```bash
pip install -r requirements.txt
uvicorn api:app --reload
```

On the first run the API trains the models automatically, so wait until the terminal shows `Application startup complete`. NLTK data is downloaded automatically too. Leave this terminal running.

### 2. Start the frontend

Open a **second terminal** in the same folder:

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** in your browser.

### Run as a single server (optional)

```bash
cd frontend
npm install
npm run build
cd ..
uvicorn api:app
```

Open **http://localhost:8000**. FastAPI now serves the built React app and the API together.

---

## API

Interactive docs are available at **http://localhost:8000/docs** while the server is running.

| Endpoint | Description |
|---|---|
| `POST /api/predict` | Classify a text. Returns the verdict, confidence, per-model comparison and influential words |
| `GET /api/models` | Model names, test metrics, best model and training-set size |

**Request**

```json
{ "text": "Scientists discover new species of deep-sea fish", "model": "Naive Bayes" }
```

`model` is optional. Leave it out to use the best model.

**Response (shortened)**

```json
{
  "model": "Logistic Regression",
  "label": "Real",
  "verdict": "Real",
  "confidence": 0.87,
  "fake": 0.13,
  "real": 0.87,
  "words": 8,
  "comparison": [{ "model": "Naive Bayes", "label": "Real", "fake": 0.2, "real": 0.8, "confidence": 0.8 }],
  "fake_words": [{ "word": "secret", "weight": 0.41 }],
  "real_words": [{ "word": "scientist", "weight": 0.33 }]
}
```

`verdict` is `Fake`, `Real` or `Uncertain` (confidence below 60%).

---

## Command-line usage

Train first, then run the menu (with the virtual environment active):

```bash
python fakenews_train.py
python fakenews_cli.py
```

```
  1.  Check a single headline / article
  2.  Batch prediction from CSV file
  3.  Compare all models on one sentence
  4.  Exit
```

| Option | What it does |
|---|---|
| **1. Single check** | Enter a headline or article; get the label, confidence and a probability bar |
| **2. Batch mode** | Provide a CSV with a `text` column; get a results CSV with a prediction and confidence per row |
| **3. Compare models** | Retrains all three models in memory and shows each model's verdict side by side |

---

## Dataset

The scripts expect a CSV with two columns:

| Column | Description |
|---|---|
| `text` | Headline or article text |
| `label` | `Fake` or `Real` |

The bundled `fakenews_dataset.csv` is small (about 200 labelled headlines), which is enough to demonstrate the pipeline but not to classify arbitrary real-world text reliably.

To train on your own or a larger dataset (for example ISOT or WELFake from Kaggle, converted to the two columns above):

```bash
python fakenews_train.py path/to/your_dataset.csv
```

Then restart the API (`Ctrl + C`, then `uvicorn api:app --reload`) so it loads the new models.

---

## Limitations

- The model learns **vocabulary and writing style** from its training data. It does not check facts, so a carefully worded false claim can be labelled Real, and an accurate but sensational headline can be labelled Fake.
- The bundled dataset is small, so results on arbitrary text are unreliable until you train on a larger dataset.

---

## Tech stack

**Frontend:** React 18 · Vite · plain CSS
**Backend:** Python · FastAPI · Uvicorn · scikit-learn · NLTK · pandas · NumPy · SciPy · joblib
**Visualisation:** matplotlib · seaborn

---

## License

MIT
