# Articole

**Unde le găsiți:** arxiv.org (gratuit, căutați numărul), Google Scholar (scholar.google.com, link-ul [PDF] din dreapta) și bibliografia articolului din temă.

Nu trebuie citite complet: rezumatul, introducerea, figurile și concluzia ajung pentru mid-term.

Verificați pe arxiv titlul exact al fiecărui articol înainte să-l scrieți în bibliografie.

## Lista

1. OpenAI, 2017, *Evolution strategies as a scalable alternative to reinforcement learning* (blog, https://openai.com/index/evolution-strategies/): varianta simplă a lui Salimans 2017; arată diferența dintre RL și ES.
2. Lilian Weng, 2019, *Evolution Strategies* (blog, https://lilianweng.github.io/posts/2019-09-05-evolution-strategies/): explică ES simplu, CMA-ES și NES, adică metodele pe care le comparăm.
3. Salimans et al., 2017, *Evolution Strategies as a Scalable Alternative to Reinforcement Learning* (arXiv 1703.03864): algoritmul ES din `es.py` (Algoritmul 1).
4. **Articolul din temă**: Qiu et al., 2025, *Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning* (arXiv 2509.24372): ES face fine-tuning pe LLM-uri mari și bate RL-ul.
5. Wierstra et al., 2014, *Natural Evolution Strategies* (JMLR vol. 15): teoria, de ce ES estimează gradientul.
6. Hansen, 2016, *The CMA Evolution Strategy: A Tutorial* (arXiv 1604.00772): CMA-ES din `cma_finetune.py`.
7. Malladi et al., 2023, *Fine-Tuning Language Models with Just Forward Passes* (MeZO) (arXiv 2305.17333): fine-tuning de LLM fără backprop, cu altă metodă.
8. Beyer și Schwefel, 2002, *Evolution strategies: A comprehensive introduction* (Natural Computing): istoria ES, partea de „arheologie”.
9. Such et al., 2017, *Deep Neuroevolution* (arXiv 1712.06567): algoritmi genetici pe rețele neuronale, contrastul cu ES.
10. LeCun et al., 1998, *Gradient-Based Learning Applied to Document Recognition*: articolul cu MNIST.
11. Xiao et al., 2017, *Fashion-MNIST* (arXiv 1708.07747): articolul cu Fashion-MNIST.

**Etapa 2 (LoRA pe BERT):**

12. Devlin et al., 2018, *BERT* (arXiv 1810.04805): modelul de limbaj pe care punem LoRA.
13. Houlsby et al., 2019, *Parameter-Efficient Transfer Learning for NLP* (arXiv 1902.00751): adapterele.
14. Hu et al., 2021, *LoRA: Low-Rank Adaptation of Large Language Models* (arXiv 2106.09685): LoRA. Pentru vineri ajung rezumatul și figura 1.

## Notițe (completați cu cuvintele voastre)

### 1. OpenAI, 2017, *Evolution Strategies as a Scalable Alternative to Reinforcement Learning* (blog)
Link: https://openai.com/index/evolution-strategies/

Blog post al OpenAI despre articolul lui Salimans et al. (2017). L-am citit ca să înțeleg ideea de bază înainte de articol.
- Problema: în RL rețeaua învață prin backpropagation la fiecare pas, adică trebuie calculat gradientul pentru fiecare parametru și ținut în memorie tot ce a făcut rețeaua. Pe mai multe mașini trebuie trimis tot gradientul între ele, deci e greu de paralelizat.
- Metoda: ES nu face backprop. Încearcă multe variante ale parametrilor cu puțin zgomot și se uită doar la scorul final al fiecăreia, ca să vadă pe baza mediei in ce directie sa schibe parmetrii. Variantele se pot rula separat, pe foarte multe procesoare , așa că termină considerabil mai repede decât RL.
- Legătura cu noi: e exact comparația din proiect. Adam e varianta cu backprop: calculează gradientul exact. ES e varianta fără backprop: estimează direcția doar din scorurile copiilor. Noi ne uităm la două lucruri: dacă ES ajunge la aceeași acuratețe ca Adam și de câte evaluări are nevoie ca să ajungă acolo.

### 2. Salimans et al., 2017, *Evolution Strategies as a Scalable Alternative to Reinforcement Learning*
Link: https://arxiv.org/abs/1703.03864
- Problema: RL are nevoie de gradient și se paralelizează greu. Autorii vor să arate că ES poate fi o alternativă reală la RL pe rețele mari, nu doar o curiozitate, și că scalează bine pe multe procesoare.
- Metoda: propune ES legat mult de paralelizare. Fiecare worker are seed-ul lui, își face singur zgomotul și trimite celorlalți doar scorul (un număr), nu milioane de parametri. Cu seed-urile și scorurile fiecarui worke la fiecare pas, fiecare worker isi poate calcula singur noul theta. Folosesc și trucuri ca fitness shaping , ca un copil cu scor extrem să nu distura media 
- Legătura cu noi: algoritmul din `es.py` e Algoritmul 1 de aici: copii cu zgomot , scorul fiecăruia, gradientul estimat g și pasul theta + lr · g. Diferențele față de ei: noi rulăm pe un singur calculator, fără workeri, deci partea de paralelizare nu o testăm, iar scorurile le normalizăm cu medie și deviație standard, nu cu clasament. Scorul unui copil la noi e minus loss-ul  pe un batch de 1.000 de imagini, nu recompensa unui robot.

### 3. Qiu et al., 2025, *Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning*
Link: https://arxiv.org/abs/2509.24372
- Problema: LLM-urile se fac fine-tuning de obicei cu RL in principiul alforitmii , care cere backprop și multă memorie și dă rezultate diferite de la o rulare la alta. Se credea că ES nu merge pe miliarde de parametri.
- Metoda: ia ES-ul lui Salimans și îl aplică pe toți parametrii modelului, fără LoRA. Arată că merge pe modele de la 0.5B la 8B parametri, cu doar 30 de copii pe pas, și iese mai bine și mai stabil decât RL.
- Legătura cu noi: facem aceeași idee la scară mică. Ei fac fine-tuning la un LLM pre-antrenat pe un task nou; noi luăm o rețea pre-antrenată pe MNIST și facem fine-tuning doar la ultimul strat pe Fashion-MNIST care are 1290 parmetrii d, pe imagini în loc de text. Normalizăm scorurile la fel ca ei (medie și deviație standard). Pe lângă Adam și ES comparăm și CMA-ES și random search, ca să vedem dacă ES e chiar mai bun decât o căutare la întâmplare.

### 4. Malladi et al., 2023, *Fine-Tuning Language Models with Just Forward Passes*
Link: https://arxiv.org/abs/2305.17333
- Problema: backprop pe LLM-uri cu un număr mare de parametri cere multă memorie, așa că vrem să facem fine-tuning fără să păstrăm în memorie tot ce cere backprop.
- Metoda: MeZO încearcă la fiecare pas o direcție la întâmplare și învață ceva din rezultat: vede în ce sens scade loss-ul și face un pas mic într-acolo. Putem spune că e un ES în care fiecare pas are un singur copil. Zgomotul nu e ținut în memorie, e refăcut din seed.
- Legătura cu noi: MeZO e o versiune mai simplă a algoritmului nostru: același ES, fără backprop, dar cu un singur copil pe pas. Diferența e câți copii are un pas. ES-ul nostru face n evaluări pe pas și ia o medie a n direcții, pe când MeZO face doar 2 evaluări pe pas, dar face mult mai mulți pași. Pentru că noi măsurăm costul în număr de evaluări, MeZO ar putea fi comparat direct cu metodele noastre. Qiu e între cele două: folosește același truc cu seed-ul ca MeZO, dar cu 30 de copii pe pas, și ajută să aducem ES la LLM-uri.
### 5. Wierstra et al., 2014, *Natural Evolution Strategies*
Link: https://jmlr.org/papers/v15/wierstra14a.html
- Problema: vrem să găsim parametrii cu scorul cel mai mare, dar nu putem calcula gradientul scorului. Putem doar să încercăm parametri și să vedem ce scor iese. ES-ul clasic doar păstrează copiii cei mai buni, fără să calculeze o direcție.
- Metoda: NES nu caută un singur punct, ci mută un nor de copii în jurul unui centru. Optimizează scorul mediu al norului, iar gradientul acestui scor mediu se poate calcula doar din scorurile copiilor și din zgomotul lor: fiecare copil votează pentru direcția lui, cântărit cu scorul lui. E la fel ca gradient descent, pas cu pas, doar că panta nu e calculată cu derivate, ci aflată comparând scorurile copiilor din jurul centrului. Partea „natural” face ca pașii să fie pe măsura norului, iar NES poate învăța și cât de lat e norul. Tot de aici vine fitness shaping, folosit apoi de Salimans.
- Legătura cu noi: NES e baza algoritmului nostru. ES-ul nostru e un NES simplificat, ca la Salimans: norul are lățime fixă și mutăm doar centrul. De aceea putem spune că g e un gradient estimat: e gradientul scorului mediu al norului, aflat fără backprop.
