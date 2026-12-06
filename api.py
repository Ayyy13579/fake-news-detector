"""FastAPI server for the Fake News Detector. Run: uvicorn api:app --reload"""
import os, json
from typing import Optional
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from scipy.sparse import hstack
import fakenews_train as ft

BASE = os.path.dirname(os.path.abspath(__file__))
P = lambda f: os.path.join(BASE, f)
FILES = ["fakenews_all_models.pkl", "fakenews_word_vec.pkl", "fakenews_char_vec.pkl", "fakenews_metrics.json"]
if not all(os.path.exists(P(f)) for f in FILES):
    ft.main(P("fakenews_dataset.csv"))  # first run: train automatically

MODELS, WV, CV = (joblib.load(P(f)) for f in FILES[:3])
META = json.load(open(P(FILES[3])))
NAMES = WV.get_feature_names_out()
UNSURE_BELOW = 0.60

app = FastAPI(title="Fake News Detector API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Req(BaseModel):
    text: str = Field(min_length=1, max_length=20000)
    model: Optional[str] = None  # None -> best model


def run(name, X):
    clf = MODELS[name]
    fake = float(clf.predict_proba(X)[0][list(clf.classes_).index("Fake")])
    return {"model": name, "fake": fake, "real": 1 - fake,
            "label": "Fake" if fake >= 0.5 else "Real", "confidence": max(fake, 1 - fake)}


@app.get("/api/models")
def models():
    return META


@app.post("/api/predict")
def predict(r: Req):
    clean = ft.preprocess(r.text)
    if not clean:
        raise HTTPException(422, "Not enough meaningful words to classify. Try a full headline or sentence.")
    name = r.model or META["best"]
    if name not in MODELS:
        raise HTTPException(422, f"Unknown model: {name}")
    w = WV.transform([clean])
    X = hstack([w, CV.transform([clean])]).tocsr()
    main = run(name, X)
    verdict = main["label"] if main["confidence"] >= UNSURE_BELOW else "Uncertain"

    # Words that pushed the Logistic Regression toward Fake (+) or Real (-)
    c = w.multiply(-MODELS["Logistic Regression"].coef_[0][: len(NAMES)]).tocoo()
    pairs = sorted(zip(c.col, c.data), key=lambda p: -p[1])
    fake_w = [{"word": NAMES[i], "weight": float(v)} for i, v in pairs if v > 0][:6]
    real_w = [{"word": NAMES[i], "weight": float(-v)} for i, v in reversed(pairs) if v < 0][:6]

    return {**main, "verdict": verdict, "words": len(r.text.split()),
            "comparison": [run(n, X) for n in MODELS],
            "fake_words": fake_w, "real_words": real_w}


DIST = P("frontend/dist")
if os.path.isdir(DIST):  # serve the built React app from the same server
    app.mount("/", StaticFiles(directory=DIST, html=True), name="web")
