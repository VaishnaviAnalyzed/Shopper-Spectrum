"""Backend: loads the trained models and serves predictions to the Streamlit app."""
from difflib import get_close_matches
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

MODELS = Path(__file__).parent / "models"


def load_models():
    return (joblib.load(MODELS / "segmentation.joblib"),
            joblib.load(MODELS / "recommender.joblib"))


def predict_segment(seg, recency, frequency, monetary):
    row = pd.DataFrame([[recency, frequency, monetary]],
                       columns=["Recency", "Frequency", "Monetary"])
    cluster = int(seg["kmeans"].predict(seg["scaler"].transform(np.log1p(row)))[0])
    return cluster, seg["labels"][cluster]


def find_product(neighbours, text):
    """Return matching product names: exact, then partial, then close spelling."""
    query = text.strip().upper()
    if not query:
        return []
    names = {n.upper(): n for n in neighbours}
    if query in names:
        return [names[query]]
    hits = [n for u, n in names.items() if query in u]
    return hits or [names[u] for u in get_close_matches(query, names, n=5)]


def recommend(neighbours, product, n=5):
    return neighbours[product][:n]
