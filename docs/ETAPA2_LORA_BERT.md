# Etapa 2 (după mid-term): adapter LoRA pe BERT, antrenat cu ES

**De unde vine:** răspunsul lui Sergiu la mailul nostru (16 dec.):
> „as fi curios de un strat de tip Adapter antrenat cu LORA pentru un model BERT care sa faca ceva, dar daca vi se pare complicat, putem vb la prezentare”

**Ce facem cu propunerea:**
- **Pentru mid-term (vineri) nu schimbăm nimic.** Prezentăm experimentul cu MLP: MNIST → Fashion-MNIST, cu cele 4 metode.
- Pe slide-ul cu planul („ce urmează”) prezentăm **LoRA pe BERT ca etapa 2** și îi punem lui Sergiu întrebările de la final.

Codul de acum nu se aruncă. ES-ul Cristianei lucrează pe un vector `theta`, iar parametrii LoRA sunt tot un vector. Se schimbă doar funcția de fitness.

---

## Definiții (trebuie să le știți toți vineri)

- **BERT:** un model de limbaj de tip Transformer (Devlin et al., 2018). Primește o propoziție și produce câte un vector pentru fiecare cuvânt. Peste el pui un strat mic de clasificare și obții, de exemplu, un detector de sentiment (pozitiv sau negativ).
- **Fine-tuning complet:** antrenezi toți parametrii lui BERT (~110 milioane la BERT-base). E scump.
- **PEFT (parameter-efficient fine-tuning):** înghețai modelul mare și antrenezi doar câțiva parametri în plus.
- **Adapter (Houlsby et al., 2019):** un strat mic adăugat în fiecare bloc al modelului. Doar el se antrenează.
- **LoRA (Hu et al., 2021):** pentru o matrice înghețată `W` (de exemplu query sau value din atenție) adaugi o corecție `B·A`, unde `A` și `B` sunt matrice „subțiri” de rang mic `r` (de exemplu r = 4). Modelul folosește `W + B·A`. Antrenezi doar `A` și `B`.
  - De ce contează pentru noi: în loc de milioane de parametri, rămân câteva mii, iar **ES merge bine exact când sunt puțini parametri**.

## Câți parametri ar avea ES de optimizat

LoRA cu rang `r = 4` pe matricele query și value, în fiecare strat:

| Model | Straturi | Dimensiune | Parametri LoRA | Potrivit pentru ES? |
|---|---|---|---|---|
| `prajjwal1/bert-tiny` | 2 | 128 | ~4.100 (+258 la clasificator) | **da**, cam de 3 ori cât avem acum |
| BERT-base (de ex. `dumitrescustefan/bert-base-romanian-cased-v1` pentru română) | 12 | 768 | ~147.000 | greu pentru ES simplu; CMA-ES complet nu merge |

**Propunerea noastră:** pornim cu **bert-tiny**, iar dacă merge, încercăm un BERT mai mare.

## Ce ar „face” modelul (de discutat cu Sergiu)
O sarcină de clasificare simplă, de exemplu **sentiment**:
- în engleză: SST-2 (din GLUE);
- în română: un set de sentiment de pe HuggingFace sau un task din benchmark-ul LiRo (https://lirobenchmark.github.io/), care apare și în lista de proiecte.

## Experimentul din etapa 2
Același model, același LoRA, același punct de pornire, antrenat în 3 feluri:
1. **Adam (backprop)**, ca reper;
2. **ES-ul nostru** (același `es_step`, cu fitness = −loss pe un batch de propoziții);
3. **random search** sau **CMA-ES diagonal** (sep-CMA), pentru că CMA-ES complet nu merge pe mulți parametri.

Evaluăm la fel ca acum: acuratețe (sau F1) pe test și cost (număr de evaluări și timp).

## Cine ce face în etapa 2 (păstrăm rolurile)
- **Marius:** încarcă BERT cu biblioteca `peft` (LoRA), face funcțiile `get_theta()` / `set_theta(theta)` care transformă parametrii LoRA în vector și înapoi, plus reperul cu Adam.
- **Cristiana:** leagă ES-ul de `set_theta` și de loss-ul pe batch, apoi experimentează cu sigma și populația.
- **Bogdan:** alege setul de date împreună cu Sergiu, face EDA pe text (lungimea propozițiilor, distribuția claselor), citește articolele despre LoRA și adaptere și se ocupă de raport.

Biblioteci în plus pentru etapa 2: `transformers`, `peft`, `datasets`. Nu le instalați încă.

## Articole în plus pentru etapa 2
- Devlin et al., 2018, *BERT* – arXiv 1810.04805
- Houlsby et al., 2019, *Parameter-Efficient Transfer Learning for NLP* (adaptere) – arXiv 1902.00751
- Hu et al., 2021, *LoRA: Low-Rank Adaptation of Large Language Models* – arXiv 2106.09685
- Malladi et al., 2023 (MeZO), deja în listă: face fine-tuning fără backprop tot pe modele de limbaj

## Întrebări pentru Sergiu, vineri
1. E ok să pornim cu bert-tiny, sau vrea direct un BERT mai mare sau unul pentru română?
2. Ce sarcină să „facă” modelul? Are o preferință (română, LiRo)?
3. Prin „Adapter antrenat cu LoRA” se înțelege LoRA pe query/value, sau un adapter clasic (Houlsby) plus LoRA?
4. Păstrăm și experimentul cu MLP în raportul final, ca experiment de „încălzire”?
