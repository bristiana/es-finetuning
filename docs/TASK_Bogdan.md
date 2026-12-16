# Sarcina lui Bogdan – date, EDA, articole, grafice, raport și slide-uri (rol A)

**Branch:** `bogdan` · **Fișierele tale:** `src/eda/eda.py`, `src/plots/make_plots.py`, `docs/articole.md` (notițe), raportul din Overleaf, slide-urile

Tu faci tot ce **explică și arată** proiectul: datele, articolele, graficele, raportul și prezentarea. Seara strângi rezultatele celorlalți.

**Nu depinzi de nimeni în timpul zilei.** Graficele le testezi pe rezultate inventate (`results/fake/`).

---

## Înainte să începi (15 minute)
1. Citește `README.md` în întregime și `src/common/results.py`.
2. Deschide template-ul de raport: https://www.overleaf.com/read/dfsmrfysqdgb#de94a7 → „Copy project”. Pune linkul proiectului tău în `report/README.md` și invită-i pe Cristiana și pe Marius.

---

## Pașii zilei

### 1. EDA (dimineața)
- Completează funcțiile din `src/eda/eda.py` după TODO-uri.
- Rulează:
  ```powershell
  python -m src.eda.eda
  ```
  Prima rulare descarcă MNIST și Fashion-MNIST în `data/raw/`.
- Trebuie să iasă în `figures/eda/`:
  - distribuția claselor (MNIST și Fashion);
  - grila cu exemple din fiecare clasă;
  - imaginile medii pe clasă;
  - `rezumat.md` cu statistici.
- **Opțional:** un PCA 2D colorat pe clase. Arată frumos pe slide și se vede ce clase se suprapun (de exemplu Shirt și T-shirt).

### 2. Articolele (pe la prânz)
- Lista e în [articole.md](articole.md). Pentru fiecare articol citește rezumatul, introducerea, figurile și concluzia.
- Scrie sub fiecare, **cu cuvintele tale**, 3 rânduri: ce problemă rezolvă, ce metodă folosește și ce legătură are cu proiectul nostru.
- Notează și partea de „arheologie”: ES a fost inventat de Rechenberg și Schwefel în anii '60–'70, în Germania.

### 3. Datele, pentru raport
Pentru fiecare set de date scrie:
- **sursa:** cine l-a făcut și când (MNIST: LeCun et al. 1998, din datele NIST; Fashion-MNIST: Zalando, 2017);
- **dimensiunea:** câte imagini de train și de test, câte clase, ce rezoluție;
- **metodologia de colectare:** MNIST provine din cifre scrise de angajați ai Biroului de Recensământ din SUA și de elevi; Fashion-MNIST e făcut din poze de produse de pe site-ul Zalando;
- **validitatea și utilizarea:** de ce sunt seturi standard și la ce au mai fost folosite;
- de ce am ales **MNIST → Fashion-MNIST** (același format, dar sarcină diferită: transfer).

### 4. Graficele (după-amiaza)
- Generează rezultate false și testează graficele pe ele:
  ```powershell
  python -m src.common.results
  python -m src.plots.make_plots --fake
  ```
- Completează în `make_plots.py` graficul cu acuratețea în funcție de evaluări și tabelul de rezultate.
- **Gândește-te:** axa X logaritmică arată mai bine? Adam face câteva mii de evaluări, ES zeci de mii.

### 5. Raportul și slide-urile (după-amiaza și seara)
În Overleaf scrii secțiunile tale: **Introducere, Articole (related work), Date și EDA**. Lași locuri pentru metode și rezultate, pe care le completezi cu textele de la Cristiana și Marius.

**Slide-uri (8–10):**
1. Titlu și echipă
2. Întrebarea și ideea ES (o figură simplă)
3. Articole și istorie (Rechenberg → OpenAI-ES → fine-tuning LLM)
4. Datele: MNIST și Fashion-MNIST
5. EDA (grilă, distribuții, imagini medii)
6. Setup-ul: pre-antrenare → corp înghețat → ultimul strat, 4 metode
7. Evaluarea: acuratețe și cost
8. **Rezultate:** graficul și tabelul (completate seara)
9. Probleme și plan până la final: **etapa 2, adapter LoRA pe BERT antrenat cu ES** (propunerea lui Sergiu). Pune tabelul cu numărul de parametri din [ETAPA2_LORA_BERT.md](ETAPA2_LORA_BERT.md) și întrebările pentru Sergiu.
10. Întrebări

### 6. Seara
```powershell
git checkout main
git pull
python -m src.plots.make_plots
```
- Pune graficul și tabelul **reale** în slide-uri și în raport.
- Exportă raportul ca PDF din Overleaf și **trimite formularul**: https://forms.gle/RDScb7Ja9EBKvMW98

---

## Ce livrezi seara
- [ ] figurile EDA și `rezumat.md`
- [ ] notițele la articole
- [ ] `make_plots.py` funcțional, plus graficul și tabelul reale
- [ ] raportul PDF, formularul trimis
- [ ] slide-urile

## Ce trebuie să știi să răspunzi vineri
- Câte exemple au seturile de date și cum sunt distribuite clasele?
- Cine a colectat MNIST și cum?
- Ce spune graficul principal? Care metodă e cea mai bună la acuratețe și care la cost?
- Ce a adus nou articolul din temă (2509.24372) față de Salimans 2017?
- Cum funcționează ES? Trebuie să știi și partea Cristianei, nu doar pe a ta.
- **Etapa 2:** ce sunt BERT, un adapter și LoRA, și ce întrebări îi punem lui Sergiu (vezi [ETAPA2_LORA_BERT.md](ETAPA2_LORA_BERT.md)).
