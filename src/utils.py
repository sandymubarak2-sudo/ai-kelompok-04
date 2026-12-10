"""utils.py - fungsi bersama untuk seluruh skrip."""
import os
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier

SEED = 42
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HASIL = os.path.join(ROOT, "results")
MODEL_DIR = os.path.join(ROOT, "models")
os.makedirs(HASIL, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def muat_data():
    """Split 80/20 stratified (random_state=42) sesuai panduan."""
    d = load_digits()
    return train_test_split(d.data, d.target, test_size=0.2,
                            stratify=d.target, random_state=SEED)


def buat_model():
    """Empat model wajib. Scaling berada di dalam Pipeline (tanpa kebocoran data)."""
    return {
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(32,), max_iter=2000, random_state=SEED)),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=SEED),
    }


def buat_cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def pasangan_tertukar(y_true, y_pred, top=5):
    """Pasangan (benar -> prediksi) paling sering salah, urut menurun."""
    from collections import Counter
    c = Counter((int(a), int(b)) for a, b in zip(y_true, y_pred) if a != b)
    return c.most_common(top)


def buat_mlp(**kw):
    """MLP dalam Pipeline (scaling di dalam Pipeline). Dipakai bersama oleh skrip yang butuh MLP hasil tuning."""
    p = dict(hidden_layer_sizes=(32,), max_iter=2000, random_state=SEED)
    p.update(kw)
    return make_pipeline(StandardScaler(), MLPClassifier(**p))