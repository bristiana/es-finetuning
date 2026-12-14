"""[MARIUS] Extrage features pentru Fashion-MNIST cu rețeaua pre-antrenată pe MNIST.

Rulare (după train_mlp):
    python -m src.pretrain.extract_features
Scrie (local, NU în git):
    data/features/fashion_{train,test}_{X,y}.npy     X: (N, 128) float32, y: (N,) int64

Ideea: „corpul” rețelei (784 -> 128 + ReLU) rămâne înghețat. Ieșirea lui de 128 de
numere pentru fiecare imagine = features. Fine-tuning-ul ultimului strat devine
atunci o clasificare liniară pe aceste features, pe care o face fiecare metodă.
"""
import torch

from src.common.data import load_image_dataset, save_features
from src.pretrain.train_mlp import MLP, MODEL_PATH


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Lipsește {MODEL_PATH}. Rulează: python -m src.pretrain.train_mlp")
    model = MLP()
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    for split in ("train", "test"):
        X, y = load_image_dataset("fashion", split)
        # TODO (Marius): cu torch.no_grad(), calculează feats = model.corp(torch.from_numpy(X))
        #   apoi save_features(split, feats.numpy(), y) și printează forma (trebuie (N, 128))
        raise NotImplementedError("TODO Marius: extrage features")


if __name__ == "__main__":
    main()
