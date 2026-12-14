"""[CRISTIANA] Random search – reperul cel mai simplu („dacă ES nu-l bate, ES nu merge”).

Rulare:
    python -m src.methods.random_search --sursa toy
    python -m src.methods.random_search --sursa features
"""
import argparse
import time

import numpy as np

from src.common.data import load_finetune_data
from src.common.linear import accuracy, cross_entropy, init_theta
from src.common.results import save_results


def ruleaza(sursa, iteratii, sigma, batch, eval_la, seed):
    date = load_finetune_data(sursa)
    Xtr, ytr, Xte, yte = date["X_train"], date["y_train"], date["X_test"], date["y_test"]
    rng = np.random.default_rng(seed)
    theta_best = init_theta(date["d"], date["k"], seed=seed)

    istoric, n_eval, t0 = [], 0, time.time()
    # TODO (Cristiana): random search „local” (hill climbing):
    #   la fiecare iterație:
    #     1. ia un batch aleator din train (ca în es.py)
    #     2. candidat = theta_best + sigma * zgomot gaussian
    #     3. dacă loss-ul candidatului pe batch < loss-ul lui theta_best pe același batch,
    #        păstrează candidatul
    #     4. n_eval += 2  (ai evaluat 2 vectori)
    #     5. din `eval_la` în `eval_la` iterații, adaugă (n_eval, accuracy pe test) în istoric
    raise NotImplementedError("TODO Cristiana: implementează random search")

    save_results("random_search", istoric, accuracy(theta_best, Xte, yte), n_eval,
                 time.time() - t0, {"sigma": sigma, "batch": batch, "iteratii": iteratii,
                                    "seed": seed}, sursa=sursa)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sursa", default="toy", choices=["toy", "features"])
    p.add_argument("--iteratii", type=int, default=12500)
    p.add_argument("--sigma", type=float, default=0.02)
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--eval-la", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    ruleaza(a.sursa, a.iteratii, a.sigma, a.batch, a.eval_la, a.seed)
