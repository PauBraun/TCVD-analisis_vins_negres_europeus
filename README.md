# Pràctica 2 — Tipologia i cicle de vida de les dades

## Anàlisi del preu dels vins negres europeus (dataset Vivino)

**Autor:** Pau Braun Arañó
**Assignatura:** M2.951 — Tipologia i cicle de vida de les dades
**Programa:** Màster Universitari en Ciència de Dades — UOC
**Curs:** 2025/2026 (semestre primavera)
**Data de lliurament:** 28 de maig de 2026

---

## Descripció

Continuació de la Pràctica 1 (web scraping a Vivino.com). En aquesta segona pràctica es realitza la **integració/selecció, neteja, anàlisi i visualització** del dataset per respondre a:

> *"Quins factors determinen el preu d'un vi negre europeu i és possible predir-lo?"*

S'apliquen tres models supervisats (Regressió Lineal, Random Forest i XGBoost), un model no supervisat (K-Means) i tres contrastos d'hipòtesi.

## Estructura del repositori

```
practica2/
├── data/
│   ├── vivino_wines_raw.csv      # Dataset original (Pràctica 1)
│   └── vivino_wines_clean.csv    # Dataset netejat
├── src/
│   ├── config.py                 # Configuració global
│   ├── data_loader.py            # Càrrega + subselecció (apartats 1-2)
│   ├── data_cleaning.py          # Neteja completa (apartat 3)
│   ├── data_analysis.py          # 3 models, VIF, residuals, hipòtesi (apartat 4)
│   ├── visualization.py          # 16 figures (apartat 5)
│   └── main.py                   # Pipeline complet
├── results/
│   ├── analysis_report.txt       # Informe textual amb tots els resultats
│   └── figures/                  # 16 figures PNG
├── memoria/
│   └── memoria_practica2.pdf     # Memòria PDF lliurada
├── docs/
│   └── video_script.md           # Guió del vídeo
├── README.md
├── requirements.txt
└── .gitignore
```

## Instal·lació i execució

```bash
# Crear entorn virtual (recomanat)
python -m venv venv
source venv/bin/activate  # Linux/macOS
pip install -r requirements.txt

# Executar el pipeline complet
cd src/
python main.py
```

Aquesta única instrucció executa:
1. Càrrega del CSV cru i selecció de columnes
2. Subselecció de regions amb ≥20 vins (criteri de representativitat)
3. Imputació de valors mancants (KNN, mediana per país, "Unknown")
4. Conversió de tipus, gestió d'outliers, creació de variables derivades
5. Entrenament de 3 models supervisats amb validació creuada
6. Anàlisi interpretativa (VIF, residuals, coeficients, errors per quartil)
7. K-Means amb selecció de k òptim
8. 3 contrastos d'hipòtesi amb verificació de supòsits
9. Generació de 16 figures
10. Desat del dataset netejat i de l'informe d'anàlisi

## Resultats principals

- **Dataset final post-subselecció:** 2.945 vins de 54 regions representatives.
- **Millor model (XGBoost):** R²_CV = 0,383, MAE = 7,10€.
- **Variables més predictives:** valoració mitjana, popularitat, país, anyada, graduació.
- **K-Means:** k = 2 (premium 41€ vs assequible 26€).
- **Tests d'hipòtesi:** tots tres rebutgen H₀ (diferència entre països, correlació preu-valoració, vins populars més barats).

## Reproductibilitat

Llavor fixada (`RANDOM_STATE = 42` a `config.py`) a tots els components estocàstics: train/test split, Random Forest, XGBoost, K-Means, mostreig de silueta. Garanteix resultats reproductibles.

## Llicència

Codi sota llicència MIT. Les dades han estat obtingudes amb finalitat acadèmica (vegeu memòria de la PR1 per a detalls legals/ètics).

## Vídeo

L'enllaç al vídeo explicatiu (≤10 min) es troba a l'apartat 8 de la memòria PDF.
