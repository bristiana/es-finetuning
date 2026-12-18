"""random search (cautare aleatoare), cea mai simpla metoda de comparatie

ideea pe scurt:
fac o singura copie a lui theta, putin modificata la intamplare
daca copia are loss mai mic decat theta, devine noul theta; altfel o arunc
nu calculez niciun gradient, la fel ca la es
daca es nu bate metoda asta, inseamna ca es nu merge cum trebuie

cum rulez:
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
    """rulez random search si salvez rezultatele in results/random_search.json

    theta_best = cel mai bun theta gasit pana acum; il pornesc de la numere mici la intamplare
    la fiecare iteratie incerc o singura copie si o pastrez doar daca e mai buna
    """
    # incarc datele: caracteristicile pozelor (x) si clasele lor (y), pentru train si test
    date = load_finetune_data(sursa)
    Xtr, ytr, Xte, yte = date["X_train"], date["y_train"], date["X_test"], date["y_test"]
    rng = np.random.default_rng(seed)
    theta_best = init_theta(date["d"], date["k"], seed=seed)

    # istoric = lista cu (evaluari facute, acuratete pe test), pentru grafice
    # n_eval = cate evaluari am facut in total; t0 = momentul de start, pentru timp
    istoric, n_eval, t0 = [], 0, time.time()
    for it in range(iteratii):
        # pasul 1: iau un batch de poze la intamplare din train (in proiect, 1000)
        # compar theta si copia pe aceleasi poze, altfel comparatia n ar fi corecta
        idx = rng.choice(len(Xtr), size=min(batch, len(Xtr)), replace=False)
        Xb, yb = Xtr[idx], ytr[idx]

        # pasul 2: fac o singura copie = theta + sigma * o perturbare la intamplare
        # perturbarea are cate un numar din distributia normala pentru fiecare parametru
        # inmultesc cu sigma ca sa o micsorez si sa raman aproape de theta
        candidat = theta_best + sigma * rng.standard_normal(theta_best.size)

        # pasul 3: calculez loss (cross entropy) pentru copie si pentru theta si le compar
        # daca copia greseste mai putin, o fac noul theta; altfel nu fac nimic (o arunc)
        if cross_entropy(candidat, Xb, yb) < cross_entropy(theta_best, Xb, yb):
            theta_best = candidat

        # pasul 4: am calculat loss de 2 ori (o data pentru copie, o data pentru theta)
        n_eval += 2

        # pasul 5: din eval_la in eval_la iteratii masor acuratetea pe test si o tin minte
        if it % eval_la == 0 or it == iteratii - 1:
            acc = accuracy(theta_best, Xte, yte)
            istoric.append((n_eval, acc))
            print(f"iter {it:5d} | evaluari {n_eval:7d} | acc test {acc:.4f}")

    # salvez acuratetea finala, numarul de evaluari, timpul si setarile
    save_results("random_search", istoric, accuracy(theta_best, Xte, yte), n_eval,
                 time.time() - t0, {"sigma": sigma, "batch": batch, "iteratii": iteratii,
                                    "seed": seed}, sursa=sursa)


if __name__ == "__main__":
    # setarile implicite; le pot schimba cand rulez scriptul
    # sigma = marimea perturbarii, batch = cate poze pe pas, eval_la = cat de des masor
    # rezultatul de pe haine (67,9%) l am obtinut cu 25000 de iteratii, adica 50000 de evaluari,
    # la fel ca la es, ca sa le compar corect
    p = argparse.ArgumentParser()
    p.add_argument("--sursa", default="toy", choices=["toy", "features"])
    p.add_argument("--iteratii", type=int, default=12500)
    p.add_argument("--sigma", type=float, default=0.02)
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--eval-la", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    ruleaza(a.sursa, a.iteratii, a.sigma, a.batch, a.eval_la, a.seed)
