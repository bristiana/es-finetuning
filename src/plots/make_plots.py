"""[BOGDAN] Graficul principal și tabelul cu rezultate, pentru toate metodele.

Rulare:
    python -m src.common.results            # o dată: generează rezultate FALSE în results/fake/
    python -m src.plots.make_plots --fake   # ziua: testezi pe rezultatele false
    python -m src.plots.make_plots          # seara: pe rezultatele reale din results/
Scrie: figures/acuratete_vs_evaluari.png, figures/tabel_rezultate.md
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.common.results import FAKE_DIR, RESULTS_DIR, load_all_results

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "figures"

NUME_FRUMOASE = {"adam": "Adam (backprop)", "es": "ES (al nostru)",
                 "cma_es": "CMA-ES", "random_search": "Random search"}


def grafic_acuratete(rezultate, fisier):
    """TODO (Bogdan): pe același grafic, câte o linie pentru fiecare metodă:
    axa X = nr. evaluări (r["istoric"][i][0]), axa Y = acuratețe pe test (r["istoric"][i][1]).
    Legendă cu NUME_FRUMOASE, titlu, etichete pe axe, grid.
    Gândește-te: axa X pe scară logaritmică (plt.xscale("log")) arată mai bine? De ce?"""
    raise NotImplementedError


def tabel(rezultate, fisier):
    """TODO (Bogdan): tabel markdown cu coloanele:
    | Metodă | Acuratețe test | Nr. evaluări | Timp (s) |
    sortat descrescător după acuratețe. Îl scrii în `fisier`."""
    raise NotImplementedError


def main(fake):
    rezultate = load_all_results(FAKE_DIR if fake else RESULTS_DIR)
    if not rezultate:
        raise SystemExit("Nu am găsit rezultate. Pentru test: python -m src.common.results")
    FIG.mkdir(exist_ok=True)
    sufix = "_FAKE" if fake else ""
    grafic_acuratete(rezultate, FIG / f"acuratete_vs_evaluari{sufix}.png")
    tabel(rezultate, FIG / f"tabel_rezultate{sufix}.md")
    print(f"Gata, vezi {FIG}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fake", action="store_true")
    main(p.parse_args().fake)
