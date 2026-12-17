# Control: chiar ajuta pre-antrenarea pe MNIST la haine?
# Rulare (dupa train_mlp): python -m src.pretrain.control_features
# Compara acelasi strat liniar (Adam, 2000 pasi) pe 3 intrari si salveaza 2 figuri in figures/pretrain/

from pathlib import Path

import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.common.data import load_image_dataset
from src.pretrain.train_mlp import MLP, MODEL_PATH

OUT = Path(__file__).resolve().parents[2] / "figures" / "pretrain"


def linear_probe(Xtr, ytr, Xte, yte, steps=2000, lr=1e-2, batch=1000, seed=0):
    # aceleasi setari ca in adam_finetune
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    W = (torch.randn(Xtr.shape[1], 10) * 0.01).requires_grad_()
    b = torch.zeros(10, requires_grad=True)
    optimizer = torch.optim.Adam([W, b], lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    Xtr, ytr, Xte, yte = map(torch.from_numpy, (Xtr, ytr, Xte, yte))

    for step in range(steps):
        idx = torch.from_numpy(rng.choice(len(Xtr), size=batch, replace=False))
        loss = loss_fn(Xtr[idx] @ W + b, ytr[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return ((Xte @ W + b).argmax(1) == yte).float().mean().item()


def features(model, X):
    with torch.no_grad():
        return model.corp(torch.from_numpy(X)).numpy()


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    Xtr, ytr = load_image_dataset("fashion", "train")
    Xte, yte = load_image_dataset("fashion", "test")
    X_mnist, _ = load_image_dataset("mnist", "train")

    trained = MLP()
    trained.load_state_dict(torch.load(MODEL_PATH))
    trained.eval()

    # acelasi MLP, dar cu greutatile de la inceput (neantrenat)
    torch.manual_seed(0)
    random_body = MLP().eval()

    print("pixeli bruti (784)         :", linear_probe(Xtr, ytr, Xte, yte))
    print("corp aleator (128)         :", linear_probe(features(random_body, Xtr), ytr, features(random_body, Xte), yte))
    print("corp antrenat pe MNIST (128):", linear_probe(features(trained, Xtr), ytr, features(trained, Xte), yte))

    # figura 1: cei 128 de neuroni din primul strat, ca poze 28x28
    W1 = trained.corp[0].weight.detach().numpy()
    fig, axes = plt.subplots(8, 16, figsize=(16, 8))

    for neuron, ax in enumerate(axes.flat):
        w = W1[neuron].reshape(28, 28)
        limit = np.abs(w).max()
        ax.imshow(w, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUT / "neuroni_strat1.png", dpi=100)
    plt.close()

    # figura 2: cat de des are cerneala fiecare pixel, in MNIST si in Fashion
    ink_mnist = (X_mnist > 0).mean(axis=0)
    ink_fashion = (Xtr > 0).mean(axis=0)
    # pixeli aproape mereu goi in MNIST (<1% din cifre), deci primul strat n-a invatat mare lucru acolo
    rare = ink_mnist < 0.01
    print(f"pixeli rari in MNIST: {rare.sum()} din 784, cu {100 * Xtr[:, rare].sum() / Xtr.sum():.1f}% din cerneala hainelor")

    panels = [
        (ink_mnist, "MNIST: how often a pixel has ink"),
        (ink_fashion, "Fashion-MNIST: how often a pixel has ink"),
        (rare * ink_fashion, "rare in MNIST, used by clothes"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))

    for ax, (image, title) in zip(axes, panels):
        ax.imshow(image.reshape(28, 28), cmap="magma", vmin=0, vmax=1)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUT / "centru_vs_haine.png", dpi=150)
    plt.close()

    print("Gata, vezi", OUT)


if __name__ == "__main__":
    main()
