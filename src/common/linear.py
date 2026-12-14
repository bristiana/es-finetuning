"""Ultimul strat ca vector de parametri – „contractul” comun al echipei.

Toate metodele (Adam, ES, CMA-ES, random search) antrenează ACELAȘI lucru:
un strat liniar  logits = X @ W + b,  cu W de formă (d, k) și b de formă (k,).

Ca metodele evolutive să lucreze ușor cu el, tot stratul e ținut ca un singur
vector numpy `theta` de lungime d*k + k:
    theta[:d*k]  -> W (citit rând cu rând, reshape la (d, k))
    theta[d*k:]  -> b
Pentru features reale: d = 128, k = 10  ->  1290 de parametri.
"""
import numpy as np


def n_params(d: int, k: int = 10) -> int:
    return d * k + k


def init_theta(d: int, k: int = 10, seed: int = 0, scale: float = 0.01) -> np.ndarray:
    """Pornire comună pentru toate metodele: valori mici aleatoare, același seed."""
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(n_params(d, k)) * scale).astype(np.float64)


def unpack(theta: np.ndarray, d: int, k: int = 10):
    """theta -> (W, b)"""
    W = theta[: d * k].reshape(d, k)
    b = theta[d * k:]
    return W, b


def pack(W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(W, b) -> theta. Util pentru Marius, ca să transforme stratul din PyTorch."""
    return np.concatenate([np.asarray(W).reshape(-1), np.asarray(b).reshape(-1)]).astype(np.float64)


def logits(theta: np.ndarray, X: np.ndarray, k: int = 10) -> np.ndarray:
    W, b = unpack(theta, X.shape[1], k)
    return X @ W + b


def accuracy(theta: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """Procentul de exemple clasificate corect (între 0 și 1)."""
    return float((logits(theta, X).argmax(axis=1) == y).mean())


def cross_entropy(theta: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """Loss-ul de clasificare (mai mic = mai bine).

    Pentru ES e un fitness mai bun decât acuratețea: acuratețea se schimbă în
    trepte, loss-ul se schimbă lin, deci zgomotul mic chiar „se simte”.
    Fitness recomandat pentru metodele evolutive:  fitness = -cross_entropy(...)
    """
    z = logits(theta, X)
    z = z - z.max(axis=1, keepdims=True)  # stabilitate numerică
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-log_p[np.arange(len(y)), y].mean())
