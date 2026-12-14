# Cum lucrăm în git

Fiecare lucrează **pe branch-ul lui**. Seara facem merge în `main`.

| Persoană | Branch |
|---|---|
| Bogdan | `bogdan` |
| Cristiana | `cristiana` |
| Marius | `marius` |

## Dimineața (o singură dată)
```powershell
git checkout main
git pull
git checkout -b <numele-tau>     # ex: git checkout -b marius
```

## În timpul zilei (de câte ori vrei)
```powershell
git add .
git commit -m "ce am făcut, pe scurt"
git push -u origin <numele-tau>
```
Faceți commit des, ca să nu pierdeți nimic.

## Seara: unirea, în ordinea asta
Ordinea contează, pentru că ceilalți au nevoie de modelul lui Marius.

1. **Marius** face merge primul (modelul și scripturile de features):
   ```powershell
   git checkout main
   git pull
   git merge marius
   git push
   ```
2. **Cristiana** și apoi **Bogdan**, la fel:
   ```powershell
   git checkout main
   git pull
   git merge <numele-tau>
   git push
   ```
3. Apoi **toți**:
   ```powershell
   git checkout main
   git pull
   python -m src.pretrain.extract_features
   ```
   și rulați fiecare metoda lui cu `--sursa features` (vezi README).
4. Fișierele `results/*.json` le urcă fiecare în `main`. Bogdan rulează graficele la final.

## Dacă apare un conflict
Nu ar trebui să apară, pentru că fiecare are fișierele lui. Dacă modificați totuși ceva în `src/common/`, **anunțați pe grup înainte**: e codul tuturor.

## Ce NU se pune în git
- `data/`: fiecare o generează local (e în `.gitignore`);
- `.venv/`.

`models/mlp_mnist.pt` **se pune** în git: e mic și ne asigură că toți avem aceeași rețea.
