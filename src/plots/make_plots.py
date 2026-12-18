# Graficul principal si tabelul cu rezultate
# Rulare:
#   python -m src.common.results            -> o data, face rezultate false in results/fake/
#   python -m src.plots.make_plots --fake   -> test pe rezultatele false
#   python -m src.plots.make_plots          -> pe rezultatele reale din results/

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.common.results import FAKE_DIR, RESULTS_DIR, load_all_results

FIG = Path(__file__).resolve().parents[2] / "figures"

NUME = {"adam": "Adam (backprop)", "es": "ES (ours)",
        "cma_es": "CMA-ES", "random_search": "Random search"}


def grafic_acuratete(rezultate, fisier):
    # o linie pe metoda: nr. evaluari pe X, acuratete pe test pe Y
    plt.figure(figsize=(9, 5))

    for result in rezultate:
        # sarim peste punctul cu 0 evaluari, pe scara log nu exista log(0)
        evaluations = [n_eval for n_eval, acc in result["istoric"] if n_eval > 0]
        accuracies = [acc for n_eval, acc in result["istoric"] if n_eval > 0]

        method_name = NUME.get(result["metoda"], result["metoda"])
        plt.plot(evaluations, accuracies, label=method_name)

    # log pe X: Adam face cateva mii de evaluari, ES zeci de mii
    plt.xscale("log")
    plt.xlabel("Evaluations (log scale)")
    plt.ylabel("Test accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fisier, dpi=150)
    plt.close()


def tabel(rezultate, fisier):
    # tabel markdown, cea mai buna metoda sus
    sorted_results = sorted(rezultate, key=lambda result: result["acc_test_final"], reverse=True)

    text = "| Metodă | Acuratețe test | Nr. evaluări | Timp (s) |\n"
    text += "|---|---|---|---|\n"

    for result in sorted_results:
        method_name = NUME.get(result["metoda"], result["metoda"])
        text += (f"| {method_name} | {result['acc_test_final']:.3f} "
                 f"| {result['n_eval_total']} | {result['timp_sec']:.1f} |\n")

    Path(fisier).write_text(text, encoding="utf-8")


def main(fake):
    rezultate = load_all_results(FAKE_DIR if fake else RESULTS_DIR)
    if not rezultate:
        raise SystemExit("Nu am gasit rezultate. Pentru test: python -m src.common.results")

    FIG.mkdir(exist_ok=True)
    sufix = "_FAKE" if fake else ""
    grafic_acuratete(rezultate, FIG / f"acuratete_vs_evaluari{sufix}.png")
    tabel(rezultate, FIG / f"tabel_rezultate{sufix}.md")
    print("Gata, vezi", FIG)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fake", action="store_true")
    main(p.parse_args().fake)
