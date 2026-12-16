# Sarcina lui Marius – rețeaua, features, Adam, CMA-ES (rol C)

**Branch:** `marius` · **Fișierele tale:** `src/pretrain/train_mlp.py`, `src/pretrain/extract_features.py`, `src/methods/adam_finetune.py`, `src/methods/cma_finetune.py`

Tu faci **rețeaua pre-antrenată**, din care ies datele pentru fine-tuning, și două dintre cele 4 metode: **reperul cu backprop (Adam)** și **CMA-ES**.

**Nu depinzi de nimeni în timpul zilei.** Ceilalți au nevoie de modelul tău abia seara.

---

## Înainte să începi (20 de minute)
1. Citește `src/common/linear.py`, `src/common/data.py` și `src/common/results.py`.
2. Pentru CMA-ES: introducerea din **Hansen 2016** (arXiv 1604.00772) și README-ul bibliotecii `cma` (exemplul cu `ask`/`tell`).

## Ce e fiecare lucru
- **Pre-antrenare:** rețeaua învață cifre (MNIST). Primul strat (784 → 128) învață niște „trăsături” generale ale imaginilor.
- **Features:** pentru fiecare imagine din Fashion-MNIST, rulezi doar primul strat și obții 128 de numere. Primul strat rămâne **înghețat**.
- **Fine-tuning al ultimului strat:** antrenezi doar stratul 128 → 10 pe haine, pornind de la acele features. Toate cele 4 metode fac exact asta, de aceea comparația e corectă.
- **CMA-ES:** ca ES-ul Cristianei, dar învață și **forma zgomotului** (o matrice de covarianță), deci caută mai inteligent. Biblioteca `cma` e scrisă chiar de Hansen.

---

## Pașii zilei

### 1. Pre-antrenarea (dimineața)
- Completează bucla de antrenare din `train_mlp.py` după TODO.
- Rulează:
  ```powershell
  python -m src.pretrain.train_mlp
  ```
  Prima rulare descarcă MNIST (~50 MB) în `data/raw/`.
- **Ținta:** ~97–98% pe MNIST test, în câteva minute pe CPU.
- Se creează `models/mlp_mnist.pt`. **Fă commit și push cu el**, pentru că ceilalți au nevoie de el seara.

### 2. Extragerea features (dimineața)
- Completează `extract_features.py`.
- Rulează:
  ```powershell
  python -m src.pretrain.extract_features
  ```
- Verifică forma: `X_train` trebuie să fie `(60000, 128)`, iar `X_test` `(10000, 128)`.

### 3. Adam (pe la prânz)
- Completează `adam_finetune.py`.
- Testează întâi pe setul mic, apoi pe datele reale:
  ```powershell
  python -m src.methods.adam_finetune --sursa toy
  python -m src.methods.adam_finetune --sursa features
  ```
- **Notează** acuratețea pe Fashion-MNIST. E **reperul**, ținta pe care încearcă s-o atingă celelalte metode.
- **Întrebare utilă pentru raport:** ce acuratețe ai obține dacă ai antrena toată rețeaua direct pe Fashion-MNIST? (opțional)

### 4. CMA-ES (după-amiaza)
- Completează `cma_finetune.py` (bucla `ask`/`tell`).
- Rulează:
  ```powershell
  python -m src.methods.cma_finetune --sursa toy
  python -m src.methods.cma_finetune --sursa features
  ```
- Pe 1.290 de parametri CMA-ES complet poate fi lent. Dacă e prea lent, rulează cu `--diagonal` și notează asta în raport, cu explicația de ce.

### 5. Text pentru raport (seara)
Scrie, cu cuvintele tale:
- un paragraf despre rețea și pre-antrenare (arhitectură, acuratețea pe MNIST);
- un paragraf despre Adam ca reper;
- un paragraf despre CMA-ES.

### 6. Seara
Faci **primul** merge în `main` (vezi `docs/GIT.md`), ca ceilalți să aibă modelul. Apoi îți urci `results/adam.json` și `results/cma_es.json`.

---

## Ce livrezi seara
- [ ] `models/mlp_mnist.pt` în git
- [ ] scripturile de features, Adam și CMA-ES funcționale
- [ ] `results/adam.json`, `results/cma_es.json` (pe `features`)
- [ ] acuratețea pe MNIST și paragrafele pentru raport

## Ce trebuie să știi să răspunzi vineri
- De ce ajustăm doar ultimul strat, nu toată rețeaua?
- Ce e un feature aici? De ce MNIST → Fashion-MNIST e „transfer”?
- Ce face Adam diferit față de gradient descent simplu?
- Ce învață CMA-ES în plus față de ES simplu? De ce e mai lent la mulți parametri?
- E corect să numărăm un pas Adam ca „o evaluare”? (Hint: un pas include și backward.)
- **Etapa 2 (LoRA pe BERT, propusă de Sergiu):** ce face LoRA (`W + B·A`, rang mic) și de ce e asemănător cu ce facem acum (corp înghețat, antrenăm doar puțini parametri)? Tu vei face partea cu `peft` și `get_theta` / `set_theta` (vezi [ETAPA2_LORA_BERT.md](ETAPA2_LORA_BERT.md)).
