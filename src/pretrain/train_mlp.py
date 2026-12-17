"""[MARIUS] Pre-antrenare: MLP 784 -> 128 -> 10 pe MNIST, cu Adam (PyTorch).

Rulare:
    python -m src.pretrain.train_mlp
Salvează:  models/mlp_mnist.pt  (~400 KB, se pune în git, ca toți să aibă aceeași rețea)
"""
from pathlib import Path

import torch
from torch import nn

from src.common.data import load_image_dataset

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "mlp_mnist.pt"
HIDDEN = 128  # NU schimba: e în contractul echipei (features de 128)


class MLP(nn.Module):
    """Rețeaua folosită de toată echipa.

    self.corp  = 784 -> 128 + ReLU   (rămâne înghețat la fine-tuning, din el ies features)
    self.cap   = 128 -> 10           (ultimul strat, cel pe care îl ajustează toate metodele)
    """

    def __init__(self):
        super().__init__()
        self.corp = nn.Sequential(nn.Linear(784, HIDDEN), nn.ReLU())
        self.cap = nn.Linear(HIDDEN, 10)

    def forward(self, x):
        return self.cap(self.corp(x))


def main(epoci=5, batch=128, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    X, y = load_image_dataset("mnist", "train")
    Xte, yte = load_image_dataset("mnist", "test")
    X, y = torch.from_numpy(X), torch.from_numpy(y)
    Xte, yte = torch.from_numpy(Xte), torch.from_numpy(yte)

    model = MLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epoci):
        model.train()
        # alta ordine a pozelor la fiecare epoca
        order = torch.randperm(len(X))

        for start in range(0, len(X), batch):
            idx = order[start:start + batch]

            loss = loss_fn(model(X[idx]), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # acuratetea pe test dupa fiecare epoca
        model.eval()
        with torch.no_grad():
            predictions = model(Xte).argmax(1)
            acc = (predictions == yte).float().mean().item()

        print(f"epoch {epoch + 1}: MNIST test accuracy = {acc:.4f}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model salvat în {MODEL_PATH}")


if __name__ == "__main__":
    main()
