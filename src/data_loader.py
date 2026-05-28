"""
data_loader.py
==============
Càrrega, descripció i subselecció justificada del dataset.
Cobreix els apartats 1 i 2 de l'enunciat.

Autor: Pau Braun Arañó
"""

import pandas as pd
from pathlib import Path
from config import RAW_DATASET


def load_raw_dataset(path: Path = RAW_DATASET) -> pd.DataFrame:
    """Carrega el dataset cru obtingut a la Pràctica 1."""
    df = pd.read_csv(path)
    print(f"[INFO] Dataset carregat des de {path.name}")
    print(f"[INFO] Dimensions: {df.shape[0]} files x {df.shape[1]} columnes")
    return df


def basic_summary(df: pd.DataFrame) -> None:
    """Imprimeix un resum visual ràpid del dataset."""
    print("\n" + "=" * 60)
    print("RESUM DEL DATASET")
    print("=" * 60)
    print(f"\nDimensions: {df.shape}")
    print(f"\nTipus de dades:\n{df.dtypes}")
    print(f"\nValors mancants per columna:\n{df.isna().sum()}")
    print("=" * 60 + "\n")


def select_relevant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Selecciona les columnes rellevants per a l'anàlisi.

    Elimina:
    - wine_url: identificador web sense valor predictiu
    - scrape_date: constant pràcticament a totes les files
    - wine_id: identificador únic, no predictiu
    - wine_type: constant ("Red wine"), no aporta variància
    """
    columns_to_drop = ["wine_url", "scrape_date", "wine_id", "wine_type"]
    columns_present = [c for c in columns_to_drop if c in df.columns]
    df_selected = df.drop(columns=columns_present).copy()

    print(f"[INFO] Columnes eliminades (no rellevants): {columns_present}")
    print(f"[INFO] Columnes restants: {list(df_selected.columns)}")
    return df_selected


def filter_underrepresented_regions(df: pd.DataFrame, min_count: int = 20) -> pd.DataFrame:
    """
    Subselecciona el dataset per garantir representativitat estadística.

    Elimina vins de regions amb menys de `min_count` observacions, ja que
    aquestes regions no permeten inferir patrons regionals fiables.

    Justificació:
    - Amb ~482 regions i distribució molt asimètrica, les regions petites
      introdueixen soroll i sobreajust per la codificació OneHot.
    - El llindar de 20 garanteix potència estadística mínima per a anàlisis
      estratificats per regió.
    """
    region_counts = df["region"].value_counts()
    valid_regions = region_counts[region_counts >= min_count].index
    n_regions_total = len(region_counts)
    n_regions_kept = len(valid_regions)
    n_before = len(df)

    df_filtered = df[df["region"].isin(valid_regions)].reset_index(drop=True)
    n_after = len(df_filtered)

    print(f"[INFO] Subselecció per regió: llindar mínim de {min_count} vins")
    print(f"[INFO]   Regions totals: {n_regions_total} → mantingudes: {n_regions_kept}")
    print(f"[INFO]   Vins: {n_before} → {n_after} ({n_after/n_before*100:.1f}% conservats)")
    return df_filtered


if __name__ == "__main__":
    df = load_raw_dataset()
    basic_summary(df)
    df = select_relevant_columns(df)
    df = filter_underrepresented_regions(df)
