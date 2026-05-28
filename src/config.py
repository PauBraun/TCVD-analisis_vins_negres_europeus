"""
config.py
=========
Configuració global del projecte: rutes, constants i paràmetres.

Autor: Pau Braun Arañó
Pràctica 2 - Tipologia i cicle de vida de les dades (M2.951)
Màster en Ciència de Dades - UOC
"""

from pathlib import Path

# Rutes principals del projecte
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Fitxers d'entrada i sortida
RAW_DATASET = DATA_DIR / "vivino_wines_raw.csv"
CLEAN_DATASET = DATA_DIR / "vivino_wines_clean.csv"
ANALYSIS_REPORT = RESULTS_DIR / "analysis_report.txt"

# Paràmetres de neteja
ALCOHOL_MIN_REASONABLE = 8.0
ALCOHOL_MAX_REASONABLE = 17.0
VINTAGE_MIN_REASONABLE = 1990
PRICE_MIN_REASONABLE = 3.0
RANDOM_STATE = 42

# Variable objectiu
TARGET_VARIABLE = "price_eur"

# Variables predictives candidates
NUMERIC_FEATURES = ["vintage", "average_rating", "num_ratings", "alcohol_content"]
CATEGORICAL_FEATURES = ["country", "wine_style"]

# Paràmetres de visualització
FIGURE_DPI = 110
FIGURE_FORMAT = "png"
