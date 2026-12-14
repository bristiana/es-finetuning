"""[BOGDAN] Analiza exploratorie a datelor (EDA) pentru MNIST și Fashion-MNIST.

Rulare:
    python -m src.eda.eda
Scrie figurile în figures/eda/ și un rezumat în figures/eda/rezumat.md
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # salvează imagini fără să deschidă ferestre
import matplotlib.pyplot as plt
import numpy as np

from src.common.data import FASHION_CLASSES, MNIST_CLASSES, load_image_dataset

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures" / "eda"


def distributie_clase(y, nume_clase, titlu, fisier):
    """TODO (Bogdan): bar chart cu câte exemple are fiecare clasă (np.bincount(y)).
    Titlu, etichete pe axe, nume_clase pe axa X. plt.savefig(OUT / fisier, dpi=150)."""
    raise NotImplementedError


def grila_exemple(X, y, nume_clase, fisier, pe_clasa=8):
    """TODO (Bogdan): grilă 10 rânduri (clase) x `pe_clasa` coloane cu imagini 28x28.
    X[i].reshape(28, 28), cmap="gray", fără axe. Numele clasei la începutul rândului."""
    raise NotImplementedError


def imagini_medii(X, y, nume_clase, fisier):
    """TODO (Bogdan): pentru fiecare clasă, media pixelilor: X[y == c].mean(axis=0) -> 28x28.
    10 imagini una lângă alta. Ce observi? (cifrele medii arată ca niște cifre „încețoșate”)"""
    raise NotImplementedError


def statistici(X, y, nume):
    """TODO (Bogdan): întoarce un text cu: nr. exemple, dimensiune, nr. clase,
    min/max/medie pixeli, cât la sută din pixeli sunt 0, clasa cea mai mică/mare."""
    raise NotImplementedError


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rezumat = []
    for nume, clase in (("mnist", MNIST_CLASSES), ("fashion", FASHION_CLASSES)):
        Xtr, ytr = load_image_dataset(nume, "train")
        Xte, yte = load_image_dataset(nume, "test")
        distributie_clase(ytr, clase, f"{nume} – train", f"{nume}_clase_train.png")
        grila_exemple(Xtr, ytr, clase, f"{nume}_exemple.png")
        imagini_medii(Xtr, ytr, clase, f"{nume}_medii.png")
        rezumat.append(f"## {nume}\n\n" + statistici(Xtr, ytr, f"{nume} train")
                       + "\n\n" + statistici(Xte, yte, f"{nume} test"))
    # Opțional (bonus): PCA 2D pe 2000 de exemple, colorat pe clase (sklearn.decomposition.PCA)
    (OUT / "rezumat.md").write_text("\n\n".join(rezumat), encoding="utf-8")
    print(f"Gata, vezi {OUT}")


if __name__ == "__main__":
    main()
