"""[MARIUS] Fine-tuning al ultimului strat cu CMA-ES (biblioteca `cma`, Hansen).

Rulare:
    python -m src.methods.cma_finetune --sursa toy
    python -m src.methods.cma_finetune --sursa features

Atenție: CMA-ES ține o matrice de covarianță n x n. Pentru n = 1290 parametri
e ok, dar e mai lent decât ES. Dacă e prea lent, încearcă opțiunea
'CMA_diagonal': True (variantă care ține doar diagonala) și notează în raport.
"""
import argparse
import time

import numpy as np

from src.common.data import load_finetune_data
from src.common.linear import accuracy, cross_entropy, init_theta
from src.common.results import save_results


def ruleaza(sursa, generatii, sigma0, batch, eval_la, seed, diagonal):
    import cma

    date = load_finetune_data(sursa)
    Xtr, ytr, Xte, yte = date["X_train"], date["y_train"], date["X_test"], date["y_test"]
    rng = np.random.default_rng(seed)
    theta0 = init_theta(date["d"], date["k"], seed=seed)

    opts = {"seed": seed + 1, "verbose": -9}
    if diagonal:
        opts["CMA_diagonal"] = True
    es = cma.CMAEvolutionStrategy(theta0, sigma0, opts)

    istoric, n_eval, t0 = [], 0, time.time()
    # TODO (Marius): bucla „ask-and-tell” din biblioteca cma:
    #   pentru gen în range(generatii):
    #     1. batch aleator din train (ca în es.py)
    #     2. solutii = es.ask()                       -> listă de vectori theta candidați
    #     3. valori = [cross_entropy(s, Xb, yb) for s in solutii]   (CMA MINIMIZEAZĂ)
    #     4. es.tell(solutii, valori)
    #     5. n_eval += len(solutii)
    #     6. din eval_la în eval_la: istoric.append((n_eval, accuracy(es.result.xfavorite, Xte, yte)))
    #   Citește README-ul bibliotecii cma (exemplul cu ask/tell) înainte.
    raise NotImplementedError("TODO Marius: bucla CMA-ES")

    theta = es.result.xfavorite
    save_results("cma_es", istoric, accuracy(theta, Xte, yte), n_eval, time.time() - t0,
                 {"sigma0": sigma0, "batch": batch, "generatii": generatii,
                  "populatie": es.popsize, "diagonal": diagonal, "seed": seed}, sursa=sursa)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sursa", default="toy", choices=["toy", "features"])
    p.add_argument("--generatii", type=int, default=500)
    p.add_argument("--sigma0", type=float, default=0.05)
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--eval-la", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--diagonal", action="store_true")
    a = p.parse_args()
    ruleaza(a.sursa, a.generatii, a.sigma0, a.batch, a.eval_la, a.seed, a.diagonal)
