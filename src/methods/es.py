"""[CRISTIANA] Strategii Evolutive (OpenAI-ES, Salimans et al. 2017) – scris de la zero, în numpy.

Rulare:
    python -m src.methods.es --test-patrat          # pasul 1: verificare pe f(x) = sum(x^2)
    python -m src.methods.es --sursa toy            # pasul 2: pe setul mic (ziua)
    python -m src.methods.es --sursa features       # pasul 3: pe datele reale (seara)

Vezi docs/TASK_Cristiana.md pentru explicații pas cu pas.
"""
import argparse
import time

import numpy as np

from src.common.data import load_finetune_data
from src.common.linear import accuracy, cross_entropy, init_theta
from src.common.results import save_results


def es_step(theta, fitness_fn, sigma, populatie, lr, rng):
    """Un singur pas de ES. Întoarce (theta_nou, nr_evaluari_folosite).

    TODO (Cristiana):
      1. generează `populatie` vectori de zgomot epsilon_i ~ N(0, I), de aceeași lungime cu theta
      2. pentru fiecare i calculează f_i = fitness_fn(theta + sigma * epsilon_i)
      3. normalizează f-urile (scade media, împarte la deviația standard + 1e-8)
      4. gradient estimat:  g = (1 / (populatie * sigma)) * sum_i f_i * epsilon_i
      5. theta_nou = theta + lr * g        (PLUS: maximizăm fitness-ul)
    """
    raise NotImplementedError("TODO Cristiana: implementează es_step")


def test_patrat():
    """Verificare: ES trebuie să găsească minimul lui f(x) = sum(x^2), adică x = 0.

    Fitness-ul e -sum(x^2) (vrem să-l maximizăm). Dacă norma lui x scade spre 0, ES merge.
    """
    rng = np.random.default_rng(0)
    x = rng.standard_normal(20) * 3
    # TODO (Cristiana): apelează es_step de ~300 ori și printează np.linalg.norm(x) din 20 în 20
    raise NotImplementedError("TODO Cristiana: scrie testul pe pătrat")


def ruleaza(sursa, iteratii, sigma, populatie, lr, batch, eval_la, seed):
    date = load_finetune_data(sursa)
    Xtr, ytr, Xte, yte = date["X_train"], date["y_train"], date["X_test"], date["y_test"]
    rng = np.random.default_rng(seed)
    theta = init_theta(date["d"], date["k"], seed=seed)

    istoric, n_eval, t0 = [], 0, time.time()
    for it in range(iteratii):
        # batch aleator din train, același pentru toată populația din pasul ăsta
        idx = rng.choice(len(Xtr), size=min(batch, len(Xtr)), replace=False)
        Xb, yb = Xtr[idx], ytr[idx]

        def fitness_fn(t):
            return -cross_entropy(t, Xb, yb)

        theta, folosite = es_step(theta, fitness_fn, sigma, populatie, lr, rng)
        n_eval += folosite

        if it % eval_la == 0 or it == iteratii - 1:
            acc = accuracy(theta, Xte, yte)
            istoric.append((n_eval, acc))
            print(f"iter {it:4d} | evaluari {n_eval:7d} | acc test {acc:.4f}")

    save_results("es", istoric, accuracy(theta, Xte, yte), n_eval, time.time() - t0,
                 {"sigma": sigma, "populatie": populatie, "lr": lr, "batch": batch,
                  "iteratii": iteratii, "seed": seed}, sursa=sursa)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sursa", default="toy", choices=["toy", "features"])
    p.add_argument("--iteratii", type=int, default=500)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--populatie", type=int, default=50)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--eval-la", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test-patrat", action="store_true")
    a = p.parse_args()
    if a.test_patrat:
        test_patrat()
    else:
        ruleaza(a.sursa, a.iteratii, a.sigma, a.populatie, a.lr, a.batch, a.eval_la, a.seed)
