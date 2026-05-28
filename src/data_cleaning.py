"""
data_cleaning.py
================
Pipeline complet de neteja de dades. Cobreix l'apartat 3 de l'enunciat.

Estratègies aplicades:
- Mancants: KNN (k=5) per alcohol; mediana per país per vintage;
  eliminació per a price_eur (variable objectiu); "Unknown" per a categòriques.
- Tipus: conversió a int / category segons correspongui.
- Outliers: eliminació de vintages anteriors a 1990; winsorització
  de l'alcohol al rang [8, 17]; preservació d'outliers en preu i
  num_ratings (informatius).
- Derivades: wine_age, log_num_ratings, log_price.

Autor: Pau Braun Arañó
"""

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from config import (
    ALCOHOL_MIN_REASONABLE, ALCOHOL_MAX_REASONABLE,
    VINTAGE_MIN_REASONABLE,
)


def detect_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Retorna un DataFrame amb el resum de valors mancants per columna."""
    return pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().sum() / len(df) * 100).round(2),
    }).sort_values("missing_count", ascending=False)


def impute_alcohol_knn(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Imputa la graduació alcohòlica amb KNN (k=5, ponderat per distància)."""
    cols_for_knn = ["alcohol_content", "vintage", "average_rating", "num_ratings"]
    df_knn = df[cols_for_knn].copy()

    imputer = KNNImputer(n_neighbors=k, weights="distance")
    imputed = imputer.fit_transform(df_knn)

    df.loc[:, "alcohol_content"] = imputed[:, 0]
    return df


def impute_vintage_median(df: pd.DataFrame) -> pd.DataFrame:
    """Imputa l'anyada amb la mediana per país."""
    df["vintage"] = df.groupby("country", observed=True)["vintage"].transform(
        lambda x: x.fillna(x.median())
    )
    return df


def drop_price_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina files amb price_eur mancant (variable objectiu)."""
    before = len(df)
    df = df.dropna(subset=["price_eur"]).reset_index(drop=True)
    print(f"[NETEJA] Eliminades {before - len(df)} files sense price_eur")
    return df


def fill_unknown_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Substitueix mancants en categòriques de text per 'Unknown'."""
    for col in ["grape_variety", "food_pairing"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")
    return df


def convert_types(df: pd.DataFrame) -> pd.DataFrame:
    """Conversió de tipus de dades a la forma més adequada."""
    df["vintage"] = df["vintage"].astype(int)
    df["num_ratings"] = df["num_ratings"].astype(int)
    for col in ["country", "region", "wine_style"]:
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df


def filter_vintage(df: pd.DataFrame, year_min: int = VINTAGE_MIN_REASONABLE) -> pd.DataFrame:
    """Elimina vins amb anyades anteriors al llindar (poc representatius)."""
    before = len(df)
    df = df[df["vintage"] >= year_min].reset_index(drop=True)
    print(f"[NETEJA] Eliminats {before - len(df)} vins amb vintage<{year_min}")
    return df


def winsorize_alcohol(df: pd.DataFrame,
                     lo: float = ALCOHOL_MIN_REASONABLE,
                     hi: float = ALCOHOL_MAX_REASONABLE) -> pd.DataFrame:
    """Winsoritza la graduació alcohòlica al rang [lo, hi]."""
    df["alcohol_content"] = df["alcohol_content"].clip(lower=lo, upper=hi)
    return df


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina duplicats per (wine_name, winery, vintage)."""
    before = len(df)
    df = df.drop_duplicates(subset=["wine_name", "winery", "vintage"]).reset_index(drop=True)
    print(f"[NETEJA] Eliminats {before - len(df)} duplicats")
    return df


def strip_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Normalitza strings (treu espais sobrants)."""
    for col in df.select_dtypes(include=["object", "category"]).columns:
        df[col] = df[col].astype(str).str.strip()
    return df


def add_derived_variables(df: pd.DataFrame, current_year: int = 2026) -> pd.DataFrame:
    """Crea variables derivades: wine_age, log_num_ratings, log_price."""
    df["wine_age"] = current_year - df["vintage"]
    df["log_num_ratings"] = np.log1p(df["num_ratings"])
    df["log_price"] = np.log(df["price_eur"])
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Pipeline complet de neteja. Encadena totes les funcions."""
    print("\n" + "=" * 60)
    print("APARTAT 3 — PIPELINE DE NETEJA")
    print("=" * 60)
    print("\n--- Mancants inicials ---")
    print(detect_missing_values(df))

    df = strip_strings(df)
    df = impute_alcohol_knn(df, k=5)
    df = impute_vintage_median(df)
    df = drop_price_missing(df)
    df = fill_unknown_categoricals(df)
    df = convert_types(df)
    df = filter_vintage(df)
    df = winsorize_alcohol(df)
    df = drop_duplicates(df)
    df = add_derived_variables(df)

    print("\n--- Mancants finals ---")
    print(detect_missing_values(df))
    print(f"\n[NETEJA] Dataset final: {df.shape}")
    return df
