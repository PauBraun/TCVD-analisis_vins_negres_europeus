"""
main.py
=======
Pipeline complet executable. Cobreix tots els apartats de l'enunciat.

Autor: Pau Braun Arañó
"""

from datetime import datetime
from config import RAW_DATASET, CLEAN_DATASET, ANALYSIS_REPORT, RESULTS_DIR
from data_loader import (
    load_raw_dataset, select_relevant_columns,
    filter_underrepresented_regions, basic_summary,
)
from data_cleaning import clean_dataset, detect_missing_values
from data_analysis import (
    train_supervised_models, analyze_linear_model, error_analysis,
    unsupervised_analysis, hypothesis_testing,
)
from visualization import generate_all_figures


def save_clean_dataset(df) -> None:
    """Desa el dataset netejat en CSV."""
    df.to_csv(CLEAN_DATASET, index=False)
    print(f"[OUTPUT] Dataset netejat desat a {CLEAN_DATASET}")


def save_analysis_report(sup, lr, err, unsup, hyp) -> None:
    """Desa un informe textual amb tots els resultats numèrics."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(ANALYSIS_REPORT, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("INFORME D'ANÀLISI - PRÀCTICA 2\n")
        f.write(f"Generat: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 70 + "\n\n")

        # Models supervisats
        f.write("MODELS SUPERVISATS\n")
        f.write("-" * 70 + "\n")
        for key in ["lr", "rf", "xgb"]:
            res = sup["results"][key]
            f.write(f"\n{res['name']}:\n")
            for k, v in res["metrics"].items():
                f.write(f"  {k}: {v:.4f}\n")

        # Importància RF
        f.write("\nIMPORTÀNCIA DE VARIABLES — RANDOM FOREST (Top 15)\n")
        f.write("-" * 70 + "\n")
        f.write(sup["rf_importances"].head(15).to_string(index=False) + "\n")

        # Importància XGBoost
        f.write("\nIMPORTÀNCIA DE VARIABLES — XGBOOST (Top 15)\n")
        f.write("-" * 70 + "\n")
        f.write(sup["xgb_importances"].head(15).to_string(index=False) + "\n")

        # Anàlisi model lineal
        f.write("\n\nANÀLISI INTERPRETATIVA DEL MODEL LINEAL\n")
        f.write("-" * 70 + "\n")
        f.write(f"Intercept: {lr['intercept']:.4f}\n\n")
        f.write("Top 10 coeficients:\n")
        f.write(lr["coefficients"].head(10).to_string(index=False) + "\n\n")
        f.write("VIF:\n")
        f.write(lr["vif"].to_string(index=False) + "\n\n")
        f.write("Estadístics dels residuals:\n")
        for k, v in lr["residual_stats"].items():
            f.write(f"  {k}: {v:.4f}\n")

        # Anàlisi d'errors
        f.write("\n\nANÀLISI D'ERRORS (XGBoost)\n")
        f.write("-" * 70 + "\n")
        f.write(err["error_by_quartile"].to_string() + "\n")

        # K-Means
        f.write("\n\nMODEL NO SUPERVISAT — K-MEANS\n")
        f.write("-" * 70 + "\n")
        f.write(f"Millor k: {unsup['best_k']}\n\nCoeficients de silueta:\n")
        for k, v in unsup["silhouettes"].items():
            f.write(f"  k={k}: {v:.4f}\n")
        f.write("\nPerfil dels clústers:\n")
        f.write(unsup["cluster_profile"].to_string() + "\n")
        f.write("\nMida dels clústers:\n")
        f.write(unsup["cluster_sizes"].to_string() + "\n")

        # Hipòtesi
        f.write("\n\nCONTRAST D'HIPÒTESI\n")
        f.write("-" * 70 + "\n")
        for tname, tres in hyp.items():
            f.write(f"\n{tname}:\n")
            for k, v in tres.items():
                if isinstance(v, dict):
                    f.write(f"  {k}: {v}\n")
                elif isinstance(v, float):
                    f.write(f"  {k}: {v:.4e}\n")
                else:
                    f.write(f"  {k}: {v}\n")

    print(f"[OUTPUT] Informe desat a {ANALYSIS_REPORT}")


def main():
    print("\n" + "#" * 70)
    print("# PIPELINE PRÀCTICA 2 — Pau Braun Arañó")
    print("#" * 70)

    df_raw = load_raw_dataset(RAW_DATASET)
    basic_summary(df_raw)
    df_selected = select_relevant_columns(df_raw)
    df_selected = filter_underrepresented_regions(df_selected, min_count=20)

    print("\n--- Detecció inicial de mancants ---")
    print(detect_missing_values(df_selected))
    df_clean = clean_dataset(df_selected)
    save_clean_dataset(df_clean)

    sup_results = train_supervised_models(df_clean)
    lr_analysis = analyze_linear_model(sup_results, df_clean)
    err_analysis = error_analysis(sup_results)
    unsup_results = unsupervised_analysis(df_clean)
    hyp_results = hypothesis_testing(df_clean)

    generate_all_figures(df_raw, df_clean, sup_results, lr_analysis,
                         unsup_results, err_analysis)
    save_analysis_report(sup_results, lr_analysis, err_analysis,
                         unsup_results, hyp_results)

    print("\n" + "#" * 70)
    print("# PIPELINE COMPLETAT AMB ÈXIT")
    print("#" * 70 + "\n")


if __name__ == "__main__":
    main()
