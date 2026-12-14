"""Salvarea și citirea rezultatelor – formatul comun.

Fiecare metodă salvează un fișier  results/<metoda>.json  cu:
{
  "metoda": "es",
  "sursa": "features",                 # sau "toy"
  "istoric": [[n_eval, acc_test], ...], # cum a evoluat acuratețea pe test
  "acc_test_final": 0.83,
  "n_eval_total": 25000,
  "timp_sec": 41.2,
  "setari": {"sigma": 0.05, "populatie": 50, ...}
}

Ce e o „evaluare” (n_eval): o rulare a funcției de fitness/loss pe un batch.
  - ES / random search / CMA-ES: fiecare individ evaluat = 1 evaluare
  - Adam: fiecare pas de gradient = 1 evaluare (notați asta în raport!)
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
FAKE_DIR = RESULTS_DIR / "fake"


def save_results(metoda, istoric, acc_test_final, n_eval_total, timp_sec,
                 setari=None, sursa="features", folder=None):
    folder = Path(folder) if folder else RESULTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    data = {
        "metoda": metoda,
        "sursa": sursa,
        "istoric": [[int(n), float(a)] for n, a in istoric],
        "acc_test_final": float(acc_test_final),
        "n_eval_total": int(n_eval_total),
        "timp_sec": float(timp_sec),
        "setari": setari or {},
    }
    path = folder / f"{metoda}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Rezultate salvate în {path}")
    return path


def load_all_results(folder=None):
    """Citește toate results/*.json și le întoarce ca listă de dict-uri."""
    folder = Path(folder) if folder else RESULTS_DIR
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]


def make_fake_results():
    """Rezultate INVENTATE, ca Bogdan să-și testeze graficele înainte de cele reale.

    Se scriu în results/fake/, nu se amestecă cu cele reale.
    """
    rng = np.random.default_rng(0)
    # (metoda, acuratețe finală aproximativă, câte evaluări, cât de repede crește)
    configs = [("adam", 0.85, 2000, 300), ("es", 0.80, 30000, 6000),
               ("cma_es", 0.82, 20000, 4000), ("random_search", 0.45, 30000, 15000)]
    for metoda, final, n_max, viteza in configs:
        n = np.linspace(0, n_max, 40).astype(int)
        acc = 0.1 + (final - 0.1) * (1 - np.exp(-n / viteza)) + rng.normal(0, 0.01, len(n))
        save_results(metoda, list(zip(n, acc)), acc[-1], n_max, rng.uniform(5, 60),
                     {"FAKE": True}, sursa="fake", folder=FAKE_DIR)


if __name__ == "__main__":
    make_fake_results()
