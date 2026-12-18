"""strategii evolutive (openai es, salimans et al. 2017), scrise de la zero in numpy

ideea pe scurt:
theta = lista cu parametrii ultimului strat (in proiect, 1290 de numere)
la fiecare pas fac mai multe copii ale lui theta, fiecare putin modificata la intamplare
le testez pe toate si mut theta spre copiile care au mers bine
nu calculez niciun gradient (nu fac backpropagation), doar incerc variante

cum rulez:
    python -m src.methods.es --test-patrat
    python -m src.methods.es --sursa toy
    python -m src.methods.es --sursa features
"""
import argparse
import time

import numpy as np

from src.common.data import load_finetune_data
from src.common.linear import accuracy, cross_entropy, init_theta
from src.common.results import save_results


def es_step(theta, fitness_fn, sigma, populatie, lr, rng):
    """fac un singur pas de es; intorc theta nou si cate evaluari am folosit

    ce primeste functia:
    theta: parametrii de acum (lista de 1290 de numere)
    fitness_fn: functia care da nota unei variante de theta (in proiect, nota = minus loss)
    sigma: cat de mari sunt modificarile la intamplare, adica cat de departe de theta caut
    populatie: cate copii fac la un pas (in proiect, 50 sau 100)
    lr: cat de mult mut theta la final, adica marimea pasului
    rng: generatorul de numere aleatoare
    """
    # pasul 1: fac perturbarile
    # eps e o matrice cu populatie randuri si 1290 de coloane
    # fiecare rand e o perturbare: cate un numar la intamplare pentru fiecare parametru
    # iau numerele din distributia normala (media 0, abaterea 1), asa cere teoria
    eps = rng.standard_normal((populatie, theta.size))

    # pasul 2: calculez nota (fitness) pentru fiecare copie
    # o copie (candidat) = theta + sigma * perturbarea ei
    # inmultesc cu sigma ca sa micsorez perturbarea si sa raman aproape de theta
    # fitness_fn imi da nota copiei: cu cat e mai mare, cu atat copia e mai buna
    f = np.array([fitness_fn(theta + sigma * e) for e in eps])

    # pasul 3: normalizez notele (in teorie se numeste fitness shaping)
    # scad media: copiile peste medie primesc nota pozitiva, deci trag theta spre ele
    # iar copiile sub medie primesc nota negativa, deci imping theta in sens opus
    # impart la abaterea standard ca notele sa aiba mereu aceeasi marime, indiferent cat de mare e loss
    # numarul foarte mic de la final (0.00000001) il pun doar ca sa nu impart la zero
    # daca toate notele ies egale
    f = (f - f.mean()) / (f.std() + 1e-8)

    # pasul 4: calculez directia in care mut theta (in teorie: estimarea gradientului)
    # asta e formula din teorie: g = suma(nota_i * perturbarea_i) / (populatie * sigma)
    # f @ eps face exact suma asta: inmulteste fiecare perturbare cu nota ei si le aduna
    # rezultatul g are tot 1290 de numere: pentru fiecare parametru, in ce sens si cat il mut
    # impart la populatie * sigma ca marimea lui g sa nu depinda de cate copii am
    g = (f @ eps) / (populatie * sigma)

    # pasul 5: mut theta un pas mic in directia g
    # lr spune cat de mare e pasul; adun (plus) pentru ca vreau nota cat mai mare
    # intorc si populatie, adica numarul de evaluari pe care le am folosit la pasul asta
    return theta + lr * g, populatie


def test_patrat():
    """verific ca es merge, inainte sa il folosesc pe haine

    iau f(x) = suma patratelor lui x, care are minimul in x = 0
    nota (fitness) e minus f(x), deci cea mai mare nota e in x = 0
    daca es merge, distanta lui x fata de 0 trebuie sa scada de la pas la pas
    """
    # pornesc x de la 20 de numere la intamplare, departe de 0
    rng = np.random.default_rng(0)
    x = rng.standard_normal(20) * 3

    # fac 300 de pasi de es si din 20 in 20 de pasi afisez distanta pana la 0
    for pas in range(301):
        if pas % 20 == 0:
            print(f"pas {pas:3d} | distanta lui x fata de 0 = {np.linalg.norm(x):.4f}")
        x, _ = es_step(x, lambda t: -np.sum(t ** 2), sigma=0.1, populatie=50, lr=0.05, rng=rng)


def ruleaza(sursa, iteratii, sigma, populatie, lr, batch, eval_la, seed):
    """rulez es pe datele de fine tuning si salvez rezultatele in results/es.json

    pornesc theta de la numere mici la intamplare
    la fiecare iteratie iau un batch de poze din train si fac un pas de es pe el
    din cand in cand masor acuratetea pe test
    """
    # incarc datele: caracteristicile pozelor (x) si clasele lor (y), pentru train si test
    date = load_finetune_data(sursa)
    Xtr, ytr, Xte, yte = date["X_train"], date["y_train"], date["X_test"], date["y_test"]
    rng = np.random.default_rng(seed)
    theta = init_theta(date["d"], date["k"], seed=seed)

    # istoric = lista cu (evaluari facute, acuratete pe test), pentru grafice
    # n_eval = cate evaluari am facut in total; t0 = momentul de start, pentru timp
    istoric, n_eval, t0 = [], 0, time.time()
    for it in range(iteratii):
        # iau un batch de poze la intamplare din train (in proiect, 1000)
        # folosesc aceleasi poze pentru toate copiile din pasul asta, ca sa le compar corect
        idx = rng.choice(len(Xtr), size=min(batch, len(Xtr)), replace=False)
        Xb, yb = Xtr[idx], ytr[idx]

        # nota unei variante t = minus loss (cross entropy) pe batch
        # loss mic inseamna nota mare; folosesc loss si nu acuratetea pentru ca
        # loss se schimba si la modificari foarte mici, acuratetea de obicei nu
        def fitness_fn(t):
            return -cross_entropy(t, Xb, yb)

        # fac un pas de es; folosite = cate evaluari am facut la pasul asta
        theta, folosite = es_step(theta, fitness_fn, sigma, populatie, lr, rng)
        n_eval += folosite

        # din eval_la in eval_la iteratii masor acuratetea pe test si o tin minte
        if it % eval_la == 0 or it == iteratii - 1:
            acc = accuracy(theta, Xte, yte)
            istoric.append((n_eval, acc))
            print(f"iter {it:4d} | evaluari {n_eval:7d} | acc test {acc:.4f}")

    # salvez acuratetea finala, numarul de evaluari, timpul si setarile
    save_results("es", istoric, accuracy(theta, Xte, yte), n_eval, time.time() - t0,
                 {"sigma": sigma, "populatie": populatie, "lr": lr, "batch": batch,
                  "iteratii": iteratii, "seed": seed}, sursa=sursa)


if __name__ == "__main__":
    # setarile implicite; le pot schimba cand rulez scriptul
    # sigma = marimea perturbarilor, populatie = cate copii pe pas, lr = marimea pasului
    # batch = cate poze pe pas, eval_la = cat de des masor acuratetea pe test
    # cel mai bun rezultat pe haine (71,7%) l am obtinut cu sigma 0.05, lr 0.005, populatie 100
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
