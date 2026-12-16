# Sarcina Cristianei – ES de la zero și random search (rol B)

**Branch:** `cristiana` · **Fișierele tale:** `src/methods/es.py`, `src/methods/random_search.py`

Tu scrii **inima proiectului**: algoritmul de Strategii Evolutive, implementat de mână în numpy, fără bibliotecă. Asta e partea „implement from scratch” din cerința temei.

**Nu depinzi de nimeni în timpul zilei.** Lucrezi pe setul înlocuitor (`--sursa toy`), iar seara schimbi doar parametrul în `--sursa features`.

---

## Înainte să începi (20 de minute)
1. Citește `src/common/linear.py` și `src/common/data.py`. Trebuie să înțelegi ce e `theta` și ce face `cross_entropy`.
2. Citește secțiunile 1–2 din **Salimans et al. 2017** (arXiv 1703.03864). Uită-te la **Algoritmul 1**: e exact ce implementezi.

## Ideea ES, pe scurt
Vrei să găsești `theta` care **maximizează** `fitness(theta)`, fără să calculezi derivate.
1. Generezi `N` direcții aleatoare `eps_1 … eps_N` (zgomot gaussian).
2. Încerci `theta + sigma * eps_i` și măsori `f_i = fitness(...)` pentru fiecare.
3. Direcțiile care au dat `f_i` mare „trag” de `theta` spre ele, iar cele cu `f_i` mic îl împing în sens opus:
   `g = (1 / (N * sigma)) * Σ f_i * eps_i`
4. `theta ← theta + lr * g`, apoi repeți.

`g` e o **estimare a gradientului** făcută doar din încercări. De aceea ES nu are nevoie de backprop.

**Parametrii pe care trebuie să-i știi explica vineri:**
- `sigma`: cât de departe „cauți” în jurul lui theta. Prea mic înseamnă că nu simți diferențe, prea mare înseamnă că sari peste minim.
- `populatie` (N): câte încercări faci la fiecare pas. Mai multe dau o estimare mai bună, dar și un cost mai mare.
- `lr`: cât de mare e pasul.
- **Normalizarea fitness-ului** (scazi media, împarți la deviația standard): face ES-ul stabil, indiferent cât de mari sunt valorile loss-ului.

---

## Pașii zilei

### 1. `es_step` + testul pe pătrat (dimineața)
- Completează `es_step` în `es.py` după TODO-uri.
- Completează `test_patrat`: pornești de la un `x` aleator, fitness-ul e `-sum(x**2)`, apelezi `es_step` de ~300 de ori și afișezi norma lui `x`.
- Rulează:
  ```powershell
  python -m src.methods.es --test-patrat
  ```
- **Merge dacă** norma scade spre 0. Dacă nu scade, verifică semnul (trebuie `+ lr * g`) și normalizarea.

### 2. ES pe setul mic (pe la prânz)
```powershell
python -m src.methods.es --sursa toy
```
- Acuratețea pe test ar trebui să crească de la ~10% (la întâmplare) spre 80–90%.
- Se creează `results/es.json`.

### 3. Experimente cu parametrii (după-amiaza)
Rulează de câteva ori și notează într-un tabel mic ce iese:

| sigma | populatie | lr | acc finală | observații |
|---|---|---|---|---|
| 0.05 | 50 | 0.05 | ? | |
| 0.01 | 50 | 0.05 | ? | |
| 0.1 | 50 | 0.05 | ? | |
| 0.05 | 20 | 0.05 | ? | |
| 0.05 | 100 | 0.05 | ? | |

Tabelul ăsta intră în raport și pe un slide („cum am ales parametrii”).

### 4. Random search (~30 de minute)
- Completează `random_search.py` după TODO-uri (hill climbing: încerci o variație și o păstrezi doar dacă e mai bună).
- Rulează:
  ```powershell
  python -m src.methods.random_search --sursa toy
  ```
- Trebuie să iasă **mai slab** decât ES. Dacă iese mai bun, ceva nu e în regulă la ES.

### 5. Text pentru raport (seara, înainte de unire)
Scrie, **cu cuvintele tale**, un paragraf despre metoda ES, unul despre random search și problemele întâlnite (parametrii, timpul). Îi dai textul lui Bogdan sau îl pui direct în Overleaf.

### 6. Seara, după ce Marius a pus modelul în `main`
```powershell
git checkout main
git pull
python -m src.pretrain.extract_features
python -m src.methods.es --sursa features
python -m src.methods.random_search --sursa features
```
Pe features reale ES va fi mai lent (1.290 de parametri în loc de 650). Dacă durează prea mult, scade `--iteratii`.

---

## Ce livrezi seara
- [ ] `es.py` și `random_search.py` funcționale
- [ ] `results/es.json` și `results/random_search.json` (pe `features`)
- [ ] tabelul cu parametrii
- [ ] paragrafele pentru raport

## Ce trebuie să știi să răspunzi vineri
- De ce ES nu are nevoie de gradient? Ce estimează, de fapt, `g`?
- Ce se întâmplă dacă sigma e prea mic sau prea mare?
- De ce folosești `-cross_entropy` ca fitness, și nu acuratețea?
- De ce e ES mai scump decât Adam? (Câte evaluări face la fiecare pas?)
- Prin ce diferă ES-ul tău de CMA-ES-ul lui Marius?
- **Etapa 2 (LoRA pe BERT, propusă de Sergiu):** de ce merge ES pe parametrii LoRA, dar greu pe tot BERT-ul? Câți parametri ar avea de optimizat? (vezi [ETAPA2_LORA_BERT.md](ETAPA2_LORA_BERT.md))
