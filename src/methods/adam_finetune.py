"""[MARIUS] Reperul: fine-tuning al ultimului strat cu backprop + Adam.

Rulare:
    python -m src.methods.adam_finetune --sursa toy        # ziua, fără features
    python -m src.methods.adam_finetune --sursa features   # seara / după extract_features
"""
import argparse
import time

import numpy as np
import torch
from torch import nn

from src.common.data import load_finetune_data
from src.common.linear import accuracy, init_theta, pack, unpack
from src.common.results import save_results


def ruleaza(sursa, pasi, lr, batch, eval_la, seed):
    date = load_finetune_data(sursa)
    Xtr, ytr, Xte, yte = date["X_train"], date["y_train"], date["X_test"], date["y_test"]
    d, k = date["d"], date["k"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Pornim din ACELAȘI theta ca toate celelalte metode (corect la comparație)
    W0, b0 = unpack(init_theta(d, k, seed=seed), d, k)
    W = torch.tensor(W0, dtype=torch.float32, requires_grad=True)   # (d, k)
    b = torch.tensor(b0, dtype=torch.float32, requires_grad=True)   # (k,)

    istoric, n_eval, t0 = [], 0, time.time()
    # antrenam doar ultimul strat (W si b)
    optimizer = torch.optim.Adam([W, b], lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for step in range(pasi):
        # batch aleator din train
        idx = rng.choice(len(Xtr), size=batch, replace=False)
        Xb = torch.from_numpy(Xtr[idx])
        yb = torch.from_numpy(ytr[idx])

        loss = loss_fn(Xb @ W + b, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # un pas Adam = o evaluare
        n_eval += 1

        if (step + 1) % eval_la == 0:
            theta = pack(W.detach().numpy(), b.detach().numpy())
            istoric.append((n_eval, accuracy(theta, Xte, yte)))

    theta = pack(W.detach().numpy(), b.detach().numpy())
    save_results("adam", istoric, accuracy(theta, Xte, yte), n_eval, time.time() - t0,
                 {"lr": lr, "batch": batch, "pasi": pasi, "seed": seed}, sursa=sursa)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sursa", default="toy", choices=["toy", "features"])
    p.add_argument("--pasi", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--eval-la", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    ruleaza(a.sursa, a.pasi, a.lr, a.batch, a.eval_la, a.seed)
