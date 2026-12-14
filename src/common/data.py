"""Încărcarea datelor – partea comună, o folosește toată echipa.

Trei surse de date:
  1. MNIST / Fashion-MNIST (imagini 28x28)       -> load_image_dataset()
  2. features extrase de rețeaua lui Marius      -> load_features()
  3. set înlocuitor mic (sklearn digits 8x8)     -> load_toy()

Pentru fine-tuning folosiți mereu load_finetune_data(sursa), unde sursa e
"toy" (ziua, cât nu aveți încă features) sau "features" (seara, datele reale).
Toate întorc același format, deci codul vostru nu se schimbă când schimbați sursa.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
FEATURES_DIR = DATA_DIR / "features"


def load_image_dataset(name: str, split: str):
    """Încarcă MNIST sau Fashion-MNIST (le descarcă automat prima dată în data/raw/).

    name:  "mnist" sau "fashion"
    split: "train" sau "test"
    Întoarce X: (N, 784) float32 cu valori în [0, 1], y: (N,) int64 cu etichete 0..9
    """
    from torchvision import datasets

    clase = {"mnist": datasets.MNIST, "fashion": datasets.FashionMNIST}
    if name not in clase:
        raise ValueError(f"name trebuie să fie 'mnist' sau 'fashion', nu {name!r}")
    if split not in ("train", "test"):
        raise ValueError(f"split trebuie să fie 'train' sau 'test', nu {split!r}")

    ds = clase[name](root=RAW_DIR, train=(split == "train"), download=True)
    X = ds.data.numpy().reshape(len(ds), -1).astype(np.float32) / 255.0
    y = ds.targets.numpy().astype(np.int64)
    return X, y


# Numele claselor, utile la EDA și la grafice
MNIST_CLASSES = [str(i) for i in range(10)]
FASHION_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def save_features(split: str, X: np.ndarray, y: np.ndarray):
    """Salvează features (ieșirea stratului ascuns de 128) – o folosește Marius."""
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.save(FEATURES_DIR / f"fashion_{split}_X.npy", X.astype(np.float32))
    np.save(FEATURES_DIR / f"fashion_{split}_y.npy", y.astype(np.int64))


def load_features(split: str):
    """Încarcă features Fashion-MNIST: X (N, 128) float32, y (N,) int64."""
    fx = FEATURES_DIR / f"fashion_{split}_X.npy"
    fy = FEATURES_DIR / f"fashion_{split}_y.npy"
    if not fx.exists():
        raise FileNotFoundError(
            f"Lipsește {fx}.\n"
            "Rulează întâi:  python -m src.pretrain.extract_features\n"
            "(sau folosește sursa 'toy' până atunci)"
        )
    return np.load(fx), np.load(fy)


def load_toy(seed: int = 0):
    """Set înlocuitor mic: sklearn digits (1797 imagini 8x8 -> 64 features), 10 clase.

    Merge instant, fără download. Îl folosiți cât timp nu există încă features reale.
    """
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)
    y = y.astype(np.int64)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )
    return X_tr, y_tr, X_te, y_te


def load_finetune_data(sursa: str = "toy"):
    """Datele pentru fine-tuning-ul ultimului strat, în format comun.

    sursa: "toy" sau "features"
    Întoarce dict cu X_train, y_train, X_test, y_test, d (nr. features), k (nr. clase).
    """
    if sursa == "toy":
        X_tr, y_tr, X_te, y_te = load_toy()
    elif sursa == "features":
        X_tr, y_tr = load_features("train")
        X_te, y_te = load_features("test")
    else:
        raise ValueError("sursa trebuie să fie 'toy' sau 'features'")
    return {
        "X_train": X_tr, "y_train": y_tr,
        "X_test": X_te, "y_test": y_te,
        "d": X_tr.shape[1], "k": 10,
    }
