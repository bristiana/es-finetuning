# EDA pentru MNIST si Fashion-MNIST
# Rulare: python -m src.eda.eda
# Salveaza figurile si rezumat.md in figures/eda/

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")   # salveaza pozele fara sa deschida ferestre
import matplotlib.pyplot as plt

from src.common.data import FASHION_CLASSES, MNIST_CLASSES, load_image_dataset

OUT = Path(__file__).resolve().parents[2] / "figures" / "eda"


def count_examples_per_class(labels):
    # cate exemple are fiecare clasa (0..9)
    counts = [0] * 10

    for label in labels:
        counts[label] += 1

    return counts


def distributie_clase(y, nume_clase, titlu, fisier):
    counts = count_examples_per_class(y)

    plt.figure(figsize=(9, 4))
    plt.bar(nume_clase, counts)
    plt.title(titlu)
    plt.xlabel("Clasa")
    plt.ylabel("Nr. exemple")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUT / fisier, dpi=150)
    plt.close()


def grila_exemple(X, y, nume_clase, fisier, pe_clasa=8):
    # 10 randuri (cate unul pe clasa), pe_clasa poze pe rand
    fig, axes = plt.subplots(10, pe_clasa, figsize=(pe_clasa, 10))

    for current_class in range(10):
        # primele pe_clasa poze din clasa curenta
        class_indices = [i for i in range(len(y)) if y[i] == current_class][:pe_clasa]

        for column in range(pe_clasa):
            image = X[class_indices[column]].reshape(28, 28)
            axes[current_class][column].imshow(image, cmap="gray", interpolation="nearest")   # pixeli clari, fara netezire
            axes[current_class][column].set_xticks([])
            axes[current_class][column].set_yticks([])

        # numele clasei in stanga randului
        axes[current_class][0].set_ylabel(nume_clase[current_class], rotation=0, ha="right", va="center")

    plt.tight_layout()
    plt.savefig(OUT / fisier, dpi=150)
    plt.close()


def imagini_medii(X, y, nume_clase, fisier):
    # poza medie pe fiecare clasa
    fig, axes = plt.subplots(1, 10, figsize=(15, 2))

    for current_class in range(10):
        class_images = X[y == current_class]
        mean_image = class_images.mean(axis=0).reshape(28, 28)

        axes[current_class].imshow(mean_image, cmap="gray")
        axes[current_class].set_title(nume_clase[current_class], fontsize=9)
        axes[current_class].axis("off")

    plt.tight_layout()
    plt.savefig(OUT / fisier, dpi=150)
    plt.close()


def statistici(X, y, nume):
    # intoarce un text cu statisticile setului
    counts = count_examples_per_class(y)
    smallest_class = counts.index(min(counts))
    largest_class = counts.index(max(counts))
    zero_pixels_percent = (X == 0).mean() * 100

    text = f"### {nume}\n\n"
    text += f"- nr. exemple: {X.shape[0]}\n"
    text += f"- dimensiune: {X.shape[1]} pixeli (28x28)\n"
    text += f"- nr. clase: {len(counts)}\n"
    text += f"- pixeli: min {X.min():.2f}, max {X.max():.2f}, medie {X.mean():.3f}\n"
    text += f"- pixeli egali cu 0: {zero_pixels_percent:.1f}%\n"
    text += f"- clasa cea mai mica: {smallest_class} ({min(counts)} exemple)\n"
    text += f"- clasa cea mai mare: {largest_class} ({max(counts)} exemple)\n"

    return text


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rezumat = []

    for nume, clase in [("mnist", MNIST_CLASSES), ("fashion", FASHION_CLASSES)]:
        X_train, y_train = load_image_dataset(nume, "train")
        X_test, y_test = load_image_dataset(nume, "test")

        distributie_clase(y_train, clase, f"{nume} - train", f"{nume}_clase_train.png")
        grila_exemple(X_train, y_train, clase, f"{nume}_exemple.png")
        imagini_medii(X_train, y_train, clase, f"{nume}_medii.png")

        rezumat.append(f"## {nume}\n\n"
                       + statistici(X_train, y_train, f"{nume} train") + "\n\n"
                       + statistici(X_test, y_test, f"{nume} test"))

    (OUT / "rezumat.md").write_text("\n\n".join(rezumat), encoding="utf-8")
    print("Gata, vezi", OUT)


if __name__ == "__main__":
    main()
