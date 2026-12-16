# Fine-tuning rețele neuronale cu Strategii Evolutive

Proiect la **Arheologia Mașinilor Inteligente 2026–2027**. Echipa: Bogdan, Cristiana, Marius.

**Întrebarea:** poate o metodă evolutivă, fără gradient, să facă fine-tuning la fel de bine ca backprop, și cu ce cost?

**Experimentul:**
1. Antrenăm o rețea mică (MLP 784 → 128 → 10) pe **MNIST** (cifre).
2. Înghețăm „corpul” rețelei și ajustăm **doar ultimul strat** (1.290 de parametri) pe **Fashion-MNIST** (haine).
3. Comparăm 4 metode de fine-tuning: **Adam** (backprop), **ES** scris de noi, **CMA-ES** și **random search**.
4. Le evaluăm după **acuratețea pe test** și după **cost** (număr de evaluări și timp).

**Mid-term: vineri, 18 decembrie, la ora laboratorului nostru** (răspunsul lui Sergiu; e posibil să facă și o listă cu ore, urmăriți Teams-ul).

**Etapa 2 (după mid-term):** Sergiu a propus un **adapter LoRA pe un model BERT**, antrenat cu ES. Vineri prezentăm experimentul cu MLP, iar LoRA pe BERT îl punem la „ce urmează”. Detalii, definiții și întrebări pentru Sergiu: [docs/ETAPA2_LORA_BERT.md](docs/ETAPA2_LORA_BERT.md). **Citiți-l toți înainte de vineri.**

---

## Cine ce face (atribuire random)

| Rol | Persoană | Fișierul cu sarcina |
|---|---|---|
| A – date, EDA, articole, grafice, raport, slide-uri | **Bogdan** | [docs/TASK_Bogdan.md](docs/TASK_Bogdan.md) |
| B – ES de la zero și random search | **Cristiana** | [docs/TASK_Cristiana.md](docs/TASK_Cristiana.md) |
| C – rețeaua, features, Adam, CMA-ES | **Marius** | [docs/TASK_Marius.md](docs/TASK_Marius.md) |

Lista de articole: [docs/articole.md](docs/articole.md). Cum lucrăm în git: [docs/GIT.md](docs/GIT.md).

---

## Instalare (o singură dată, fiecare la el)

Trebuie Python 3.10 sau mai nou.

```powershell
git clone https://github.com/bristiana/es-finetuning.git
cd es-finetuning
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Toate comenzile se rulează **din folderul principal al repo-ului**, cu `python -m ...`, de exemplu `python -m src.methods.es --test-patrat`.

---

## Structura

```
es-finetuning/
├── README.md                ← ești aici
├── requirements.txt
├── docs/
│   ├── TASK_Bogdan.md       ← sarcina lui Bogdan
│   ├── TASK_Cristiana.md    ← sarcina Cristianei
│   ├── TASK_Marius.md       ← sarcina lui Marius
│   ├── articole.md          ← cele 5+ articole
│   ├── ETAPA2_LORA_BERT.md  ← propunerea lui Sergiu: LoRA pe BERT
│   └── GIT.md               ← branch-uri și unirea de seară
├── src/
│   ├── common/              ← COMUN, deja scris, citiți-l toți
│   │   ├── data.py          ← încărcarea datelor (MNIST, Fashion, features, toy)
│   │   ├── linear.py        ← ultimul strat ca vector theta, accuracy, cross_entropy
│   │   └── results.py       ← salvarea rezultatelor în results/<metoda>.json
│   ├── eda/eda.py                   ← Bogdan
│   ├── plots/make_plots.py          ← Bogdan
│   ├── methods/es.py                ← Cristiana
│   ├── methods/random_search.py     ← Cristiana
│   ├── pretrain/train_mlp.py        ← Marius
│   ├── pretrain/extract_features.py ← Marius
│   ├── methods/adam_finetune.py     ← Marius
│   └── methods/cma_finetune.py      ← Marius
├── models/      ← mlp_mnist.pt (mic, ~400 KB, SE PUNE în git)
├── data/        ← NU se pune în git; fiecare o generează local
├── results/     ← <metoda>.json (mici, se pun în git)
├── figures/     ← grafice pentru slide-uri și raport
└── report/      ← link Overleaf și structura raportului
```

Fiecare are **fișierele lui**, deci la unire nu apar conflicte.

---

## Contractul echipei (NU se schimbă fără să anunțați pe grup)

Acesta e lucrul care vă permite să lucrați separat toată ziua:

1. **Ultimul strat = vectorul `theta`** de lungime `d*k + k` (vezi `src/common/linear.py`). Pe datele reale `d = 128` și `k = 10`, deci 1.290 de parametri.
2. **Toate metodele pornesc din același punct:** `init_theta(d, k, seed=0)`.
3. **Datele de fine-tuning vin din `load_finetune_data(sursa)`:**
   - `sursa="toy"`: setul înlocuitor (sklearn digits, 64 de features), pe care lucrați **ziua**;
   - `sursa="features"`: features reale de 128 din Fashion-MNIST, folosite **seara**.
   Formatul e identic, deci codul nu se schimbă, doar parametrul `--sursa`.
4. **Fitness-ul metodelor evolutive:** `-cross_entropy(theta, X_batch, y_batch)`, pe un batch de 1.000.
5. **O evaluare** = o rulare a loss-ului pe un batch. Pentru Adam, un pas = o evaluare.
6. **Rezultatele** se salvează cu `save_results(...)` în `results/<metoda>.json`. Graficele le citesc automat de acolo.

---

## Seara: rularea completă (în ordine)

```powershell
python -m src.pretrain.train_mlp              # Marius (sau folosiți models/mlp_mnist.pt din git)
python -m src.pretrain.extract_features       # TOȚI, după ce iau modelul din git
python -m src.methods.adam_finetune --sursa features
python -m src.methods.cma_finetune  --sursa features
python -m src.methods.es            --sursa features
python -m src.methods.random_search --sursa features
python -m src.eda.eda
python -m src.plots.make_plots
```

---

## Ce trebuie pentru mid-term (cerințele profesorilor)
- minim 5 articole despre temă și ce s-a mai făcut până acum
- datele: sursă, validitate, la ce au mai fost folosite, plus EDA
- minim 4 modele de comparat
- minim 2 metode de evaluare și comparare
- raport scris, cod care rulează, date, rezultate
- raportul preliminar trimis prin formularul: https://forms.gle/RDScb7Ja9EBKvMW98

**Reguli:** raportul nu se scrie cu LLM-uri. Codul pe care nu-l puteți explica e considerat plagiat, iar întrebările se pun **individual**, deci fiecare trebuie să înțeleagă tot repo-ul, nu doar partea lui.
