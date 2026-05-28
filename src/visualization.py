"""
visualization.py
================
Generació de figures per a la memòria. Aplica un estil consistent
i exporta tot a results/figures/ en PNG.

Autor: Pau Braun Arañó
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm, probplot
from config import FIGURES_DIR, FIGURE_DPI

# Configuració global d'estil
plt.rcParams.update({
    "figure.dpi": FIGURE_DPI,
    "savefig.dpi": FIGURE_DPI,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
})
sns.set_palette("husl")


def _save(fig, name):
    """Desa la figura a results/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[FIG] Desada: {path.name}")


# ---------------------------------------------------------------------------
# FIGURES BÀSIQUES (apartat 3)
# ---------------------------------------------------------------------------

def plot_missing_before_after(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> None:
    """Mancants per columna abans i després de la neteja."""
    miss_before = df_raw.isna().sum()
    miss_before = miss_before[miss_before > 0].sort_values(ascending=True)
    miss_after = df_clean.isna().sum().reindex(miss_before.index).fillna(0)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(miss_before))
    width = 0.4
    ax.barh(x - width/2, miss_before.values, width, label="Abans",
            color="#E07B7B", edgecolor="black")
    ax.barh(x + width/2, miss_after.values, width, label="Després",
            color="#7BC97B", edgecolor="black")
    ax.set_yticks(x)
    ax.set_yticklabels(miss_before.index)
    ax.set_xlabel("Nombre de valors mancants")
    ax.set_title("Valors mancants per columna abans i després de la neteja")
    ax.legend()
    for i, v in enumerate(miss_before.values):
        ax.text(v + max(miss_before.values) * 0.01, i - width/2, str(int(v)),
                va="center", fontsize=9)
    _save(fig, "05_missing_before_after")


def plot_distributions(df: pd.DataFrame) -> None:
    """Histograms de les variables numèriques principals."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    plots = [
        ("price_eur", "Preu (€)", "#C8102E", False),
        ("average_rating", "Valoració mitjana", "#0055A4", False),
        ("alcohol_content", "Graduació (%)", "#009246", False),
        ("vintage", "Anyada", "#8B4513", False),
        ("num_ratings", "Nombre de valoracions", "#6F2DA8", True),
        ("wine_age", "Edat del vi (anys)", "#FF8C00", False),
    ]
    for ax, (col, label, color, logy) in zip(axes.flat, plots):
        ax.hist(df[col], bins=40, color=color, edgecolor="white", alpha=0.85)
        ax.set_xlabel(label)
        ax.set_ylabel("Freqüència")
        if logy:
            ax.set_yscale("log")
        ax.set_title(label)
    fig.suptitle("Distribucions de les variables numèriques (post-neteja)",
                 fontsize=13, fontweight="bold", y=1.00)
    plt.tight_layout()
    _save(fig, "01_distributions")


def plot_correlation_matrix(df: pd.DataFrame) -> None:
    """Matriu de correlació Spearman amb anotacions i màscara triangular."""
    cols = ["price_eur", "log_price", "average_rating", "num_ratings",
            "log_num_ratings", "alcohol_content", "vintage", "wine_age"]
    cols_present = [c for c in cols if c in df.columns]
    corr = df[cols_present].corr(method="spearman")

    fig, ax = plt.subplots(figsize=(8, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8, "label": "ρ Spearman"},
                mask=mask, ax=ax, annot_kws={"fontsize": 9})
    ax.set_title("Matriu de correlació de Spearman")
    plt.tight_layout()
    _save(fig, "03_correlation_matrix")


# ---------------------------------------------------------------------------
# FIGURES NOVES D'EDA RICA (apartats 3 i 5)
# ---------------------------------------------------------------------------

def plot_boxplots_by_country(df: pd.DataFrame) -> None:
    """Boxplots de les variables clau per país (visió comparativa)."""
    palette = {"Spain": "#C8102E", "France": "#0055A4", "Italy": "#009246"}
    order = ["Spain", "France", "Italy"]
    vars_to_plot = [
        ("price_eur", "Preu (€)"),
        ("average_rating", "Valoració mitjana"),
        ("alcohol_content", "Graduació (%)"),
        ("wine_age", "Edat (anys)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5))
    for ax, (col, label) in zip(axes, vars_to_plot):
        sns.boxplot(data=df, x="country", y=col, ax=ax, order=order,
                    hue="country", palette=palette, legend=False,
                    showfliers=False, width=0.6)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle("Distribució de variables clau per país d'origen",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(fig, "12_boxplots_by_country")


def plot_top_regions(df: pd.DataFrame, top_n: int = 15) -> None:
    """Top regions per preu mitjà, amb nombre de vins."""
    region_stats = df.groupby("region", observed=True).agg(
        preu_mitja=("price_eur", "mean"),
        n=("price_eur", "count"),
    ).sort_values("preu_mitja", ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(region_stats)))
    bars = ax.barh(range(len(region_stats)), region_stats["preu_mitja"],
                   color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(range(len(region_stats)))
    ax.set_yticklabels(region_stats.index, fontsize=9)
    ax.set_xlabel("Preu mitjà (€)")
    ax.set_title(f"Top {top_n} regions per preu mitjà")

    # Anotar el nombre de vins
    for i, (bar, n_vins) in enumerate(zip(bars, region_stats["n"])):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f"n={n_vins}", va="center", fontsize=8, color="#444")
    plt.tight_layout()
    _save(fig, "13_top_regions")


def plot_country_distribution(df: pd.DataFrame) -> None:
    """Doble panel: nombre de vins per país i preu mitjà per país."""
    palette = {"Spain": "#C8102E", "France": "#0055A4", "Italy": "#009246"}
    order = ["Spain", "France", "Italy"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Panel esquerra: nombre de vins
    counts = df["country"].value_counts().reindex(order)
    ax = axes[0]
    bars = ax.bar(counts.index, counts.values,
                  color=[palette[c] for c in counts.index],
                  edgecolor="black", linewidth=0.6)
    for bar, v in zip(bars, counts.values):
        pct = v / counts.sum() * 100
        ax.text(bar.get_x() + bar.get_width()/2, v + 15,
                f"{v}\n({pct:.1f}%)", ha="center", fontweight="bold", fontsize=10)
    ax.set_title("Nombre de vins per país")
    ax.set_ylabel("Nombre de vins")
    ax.set_ylim(0, counts.max() * 1.15)

    # Panel dret: preu mitjà per país amb IC95
    means = df.groupby("country", observed=True)["price_eur"].agg(
        ["mean", "std", "count"]).reindex(order)
    means["se"] = means["std"] / np.sqrt(means["count"])
    means["ci95"] = 1.96 * means["se"]
    ax = axes[1]
    bars = ax.bar(means.index, means["mean"], yerr=means["ci95"],
                  capsize=10, color=[palette[c] for c in means.index],
                  edgecolor="black", linewidth=0.6)
    for bar, m in zip(bars, means["mean"]):
        ax.text(bar.get_x() + bar.get_width()/2, m + 1.5,
                f"{m:.1f}€", ha="center", fontweight="bold", fontsize=10)
    ax.set_title("Preu mitjà per país (IC 95%)")
    ax.set_ylabel("Preu mitjà (€)")
    ax.set_ylim(0, means["mean"].max() * 1.25)
    plt.tight_layout()
    _save(fig, "02_country_distribution")


def plot_price_vs_rating(df: pd.DataFrame) -> None:
    """Scatter price vs rating amb regressió per país."""
    palette = {"Spain": "#C8102E", "France": "#0055A4", "Italy": "#009246"}
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.regplot(data=df[df["country"] == "Spain"], x="average_rating", y="price_eur",
                ax=ax, scatter_kws={"alpha": 0.3, "s": 15, "color": palette["Spain"]},
                line_kws={"color": palette["Spain"], "lw": 2}, ci=None, label="Espanya")
    sns.regplot(data=df[df["country"] == "France"], x="average_rating", y="price_eur",
                ax=ax, scatter_kws={"alpha": 0.3, "s": 15, "color": palette["France"]},
                line_kws={"color": palette["France"], "lw": 2}, ci=None, label="França")
    sns.regplot(data=df[df["country"] == "Italy"], x="average_rating", y="price_eur",
                ax=ax, scatter_kws={"alpha": 0.3, "s": 15, "color": palette["Italy"]},
                line_kws={"color": palette["Italy"], "lw": 2}, ci=None, label="Itàlia")
    ax.set_xlabel("Valoració mitjana (Vivino)")
    ax.set_ylabel("Preu (€)")
    ax.set_title("Relació entre valoració i preu, per país")
    ax.legend()
    ax.set_ylim(0, df["price_eur"].quantile(0.99))
    plt.tight_layout()
    _save(fig, "04_price_vs_rating")


# ---------------------------------------------------------------------------
# FIGURES DEL MODEL SUPERVISAT (apartat 4.1)
# ---------------------------------------------------------------------------

def plot_predictions_vs_real(sup: dict) -> None:
    """Prediccions vs valors reals dels 3 models en un sol panell."""
    y_test = sup["y_test"]
    models = ["lr", "rf", "xgb"]
    names = ["Regressió Lineal", "Random Forest", "XGBoost"]
    colors = ["#1f77b4", "#2ca02c", "#d62728"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    max_v = max(y_test.max(), max(sup["results"][m]["y_pred"].max() for m in models))

    for ax, m, name, color in zip(axes, models, names, colors):
        y_pred = sup["results"][m]["y_pred"]
        r2 = sup["results"][m]["metrics"]["R2"]
        mae = sup["results"][m]["metrics"]["MAE"]
        ax.scatter(y_test, y_pred, alpha=0.35, s=14, color=color, edgecolor="none")
        ax.plot([0, max_v], [0, max_v], "k--", lw=1.5, alpha=0.6)
        ax.set_xlabel("Preu real (€)")
        ax.set_ylabel("Preu predit (€)")
        ax.set_title(f"{name}\nR²={r2:.3f}, MAE={mae:.2f}€")
        ax.set_xlim(0, max_v)
        ax.set_ylim(0, max_v)

    fig.suptitle("Prediccions vs valors reals dels tres models supervisats",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(fig, "06_predictions_vs_real")


def plot_cv_comparison(sup: dict) -> None:
    """Boxplot dels R² de validació creuada per als 3 models."""
    cv = sup["cv_folds"]
    fig, ax = plt.subplots(figsize=(8, 5))
    data = [cv["Regressió Lineal"], cv["Random Forest"], cv["XGBoost"]]
    labels = ["Regressió\nLineal", "Random\nForest", "XGBoost"]
    colors = ["#1f77b4", "#2ca02c", "#d62728"]

    bp = ax.boxplot(data, labels=labels, patch_artist=True, widths=0.5,
                    medianprops={"color": "black", "lw": 2})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)

    # Anotar mitjana
    for i, d in enumerate(data, 1):
        ax.scatter(i, np.mean(d), s=80, color="white", edgecolor="black",
                   zorder=5, marker="D")
        ax.text(i, np.mean(d) + 0.02, f"μ={np.mean(d):.3f}",
                ha="center", fontsize=9, fontweight="bold")

    ax.set_ylabel("R² (validació creuada de 5 plecs)")
    ax.set_title("Robustesa dels models: distribució de R² als 5 plecs")
    ax.axhline(0, color="gray", linestyle=":", alpha=0.5)
    plt.tight_layout()
    _save(fig, "14_cv_comparison")


def plot_feature_importance(sup: dict, top_n: int = 12) -> None:
    """Importància de variables: comparativa RF vs XGBoost."""
    rf_imp = sup["rf_importances"].head(top_n).iloc[::-1]
    xgb_imp = sup["xgb_importances"].head(top_n).iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, imp, title, color in zip(
        axes, [rf_imp, xgb_imp],
        ["Random Forest", "XGBoost"], ["#2ca02c", "#d62728"]
    ):
        ax.barh(range(len(imp)), imp["importance"], color=color,
                alpha=0.8, edgecolor="black", linewidth=0.5)
        ax.set_yticks(range(len(imp)))
        ax.set_yticklabels(imp["feature"], fontsize=9)
        ax.set_xlabel("Importància")
        ax.set_title(f"Top {top_n} variables — {title}")
    fig.suptitle("Comparativa d'importància de variables entre models",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(fig, "07_feature_importance")


def plot_linear_coefficients(lr_analysis: dict, top_n: int = 12) -> None:
    """Coeficients del model lineal amb colors positiu/negatiu."""
    coefs = lr_analysis["coefficients"].head(top_n).iloc[::-1]
    colors = ["#d62728" if c < 0 else "#2ca02c" for c in coefs["coefficient"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(coefs)), coefs["coefficient"], color=colors,
            alpha=0.8, edgecolor="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(range(len(coefs)))
    ax.set_yticklabels(coefs["feature"], fontsize=9)
    ax.set_xlabel("Coeficient (impacte sobre el preu, €)")
    ax.set_title(f"Top {top_n} coeficients del model lineal\n(verd: empeny el preu amunt | vermell: l'empeny avall)")
    for i, c in enumerate(coefs["coefficient"]):
        ax.text(c + (0.2 if c > 0 else -0.2), i,
                f"{c:+.2f}", va="center",
                ha="left" if c > 0 else "right", fontsize=8)
    plt.tight_layout()
    _save(fig, "15_linear_coefficients")


def plot_residuals(residuals: np.ndarray, y_pred: np.ndarray) -> None:
    """Diagnòstic dels residuals del model lineal."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].scatter(y_pred, residuals, alpha=0.4, s=15, color="#8B4513")
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1.5)
    axes[0].set_xlabel("Preu predit (€)")
    axes[0].set_ylabel("Residual (€)")
    axes[0].set_title("Residuals vs prediccions")

    axes[1].hist(residuals, bins=40, color="#8B4513", edgecolor="white", density=True)
    x = np.linspace(residuals.min(), residuals.max(), 100)
    axes[1].plot(x, norm.pdf(x, residuals.mean(), residuals.std()),
                 "r-", linewidth=2, label="Normal teòrica")
    axes[1].set_xlabel("Residual (€)")
    axes[1].set_ylabel("Densitat")
    axes[1].set_title("Distribució dels residuals")
    axes[1].legend()

    probplot(residuals, dist="norm", plot=axes[2])
    axes[2].set_title("Q-Q plot dels residuals")
    axes[2].get_lines()[0].set_markerfacecolor("#8B4513")
    axes[2].get_lines()[0].set_markeredgecolor("#8B4513")
    axes[2].get_lines()[0].set_markersize(4)
    axes[2].get_lines()[1].set_color("red")
    axes[2].get_lines()[1].set_linewidth(2)

    fig.suptitle("Diagnòstic dels residuals — Regressió Lineal",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(fig, "11_residuals_diagnostic")


def plot_error_by_quartile(err: dict) -> None:
    """Error absolut per quartil de preu real (anàlisi d'errors del XGBoost)."""
    eq = err["error_by_quartile"].reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # Panel esquerra: MAE absolut per quartil
    ax = axes[0]
    colors_q = ["#7BC97B", "#A8D8A8", "#FFD580", "#E07B7B"]
    bars = ax.bar(range(len(eq)), eq["MAE"], color=colors_q,
                  edgecolor="black", linewidth=0.6)
    ax.set_xticks(range(len(eq)))
    ax.set_xticklabels(eq["quartile"], rotation=0)
    ax.set_ylabel("MAE (€)")
    ax.set_title("Error absolut per quartil de preu real")
    for bar, v, n in zip(bars, eq["MAE"], eq["n"]):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.15,
                f"{v:.2f}€\nn={n}", ha="center", fontsize=9, fontweight="bold")

    # Panel dret: error relatiu (MAPE)
    ax = axes[1]
    bars = ax.bar(range(len(eq)), eq["MAPE_pct"], color=colors_q,
                  edgecolor="black", linewidth=0.6)
    ax.set_xticks(range(len(eq)))
    ax.set_xticklabels(eq["quartile"], rotation=0)
    ax.set_ylabel("MAPE (%)")
    ax.set_title("Error relatiu (MAPE) per quartil de preu real")
    for bar, v in zip(bars, eq["MAPE_pct"]):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.5,
                f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    fig.suptitle("Anàlisi d'errors del XGBoost: distribució per rang de preu",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(fig, "16_error_by_quartile")


# ---------------------------------------------------------------------------
# FIGURES NO SUPERVISAT (apartat 4.1)
# ---------------------------------------------------------------------------

def plot_silhouette_scores(unsup: dict) -> None:
    """Coeficient de silueta vs k."""
    sil = unsup["silhouettes"]
    ks = list(sil.keys())
    sils = list(sil.values())
    best_k = unsup["best_k"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(ks, sils, color="#6F2DA8", alpha=0.7,
                  edgecolor="black", linewidth=0.5)
    bars[ks.index(best_k)].set_color("#2ca02c")
    ax.set_xlabel("Nombre de clústers (k)")
    ax.set_ylabel("Coeficient de silueta")
    ax.set_title("Selecció del nombre òptim de clústers (K-Means)")
    for k, s in zip(ks, sils):
        ax.text(k, s + 0.003, f"{s:.3f}", ha="center", fontsize=9,
                fontweight="bold" if k == best_k else "normal")
    ax.text(best_k, max(sils) * 1.08, "← Òptim",
            ha="center", color="#2ca02c", fontweight="bold")
    plt.tight_layout()
    _save(fig, "08_silhouette_scores")


def plot_clusters(df: pd.DataFrame, unsup: dict) -> None:
    """Projecció dels clústers en l'espai (valoració, preu)."""
    labels = unsup["cluster_labels"]
    n_clusters = unsup["best_k"]
    palette = sns.color_palette("husl", n_clusters)

    fig, ax = plt.subplots(figsize=(9, 6))
    for i in range(n_clusters):
        mask = labels == i
        size = mask.sum()
        ax.scatter(df.loc[mask, "average_rating"], df.loc[mask, "price_eur"],
                  alpha=0.5, s=18, color=palette[i],
                  label=f"Clúster {i} (n={size})", edgecolor="none")
    ax.set_xlabel("Valoració mitjana")
    ax.set_ylabel("Preu (€)")
    ax.set_title("Clústers identificats per K-Means")
    ax.legend(loc="upper left")
    ax.set_ylim(0, df["price_eur"].quantile(0.99))
    plt.tight_layout()
    _save(fig, "09_clusters")


# ---------------------------------------------------------------------------
# FIGURES TESTS D'HIPÒTESI (apartat 4.2)
# ---------------------------------------------------------------------------

def plot_hypothesis_test_country(df: pd.DataFrame) -> None:
    """Test 1: distribució de preus per país (violin + bar amb IC)."""
    palette = {"Spain": "#C8102E", "France": "#0055A4", "Italy": "#009246"}
    order = ["Spain", "France", "Italy"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    # Violin plot
    sns.violinplot(data=df, x="country", y="price_eur", ax=axes[0],
                   order=order, hue="country", legend=False,
                   palette=palette, inner="quartile")
    axes[0].set_title("Distribució de preus per país (violin plot)")
    axes[0].set_ylabel("Preu (€)")
    axes[0].set_xlabel("País")
    axes[0].set_ylim(0, df["price_eur"].quantile(0.99))

    # Mitjana + IC95
    means = df.groupby("country", observed=True)["price_eur"].agg(
        ["mean", "std", "count"]).reindex(order)
    means["se"] = means["std"] / np.sqrt(means["count"])
    means["ci95"] = 1.96 * means["se"]
    countries = means.index.astype(str).tolist()
    axes[1].bar(countries, means["mean"], yerr=means["ci95"],
                capsize=8, color=[palette[c] for c in countries],
                edgecolor="black")
    axes[1].set_title("Preu mitjà per país (amb IC 95%)")
    axes[1].set_ylabel("Preu mitjà (€)")
    axes[1].set_xlabel("País")
    for i, (m, c) in enumerate(zip(means["mean"], means["count"])):
        axes[1].text(i, m + 1, f"{m:.1f}€\nn={c}", ha="center", fontweight="bold")

    fig.suptitle("Test 1 (Kruskal-Wallis): diferència de preu entre països",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(fig, "10_hypothesis_country")


# ---------------------------------------------------------------------------
# ORQUESTRADOR
# ---------------------------------------------------------------------------

def generate_all_figures(df_raw, df_clean, sup, lr_analysis, unsup, err) -> None:
    """Genera totes les figures en un sol cop."""
    print("\n" + "=" * 60)
    print("APARTAT 5 — GENERACIÓ DE VISUALITZACIONS")
    print("=" * 60)

    # Bàsiques i EDA
    plot_missing_before_after(df_raw, df_clean)
    plot_distributions(df_clean)
    plot_correlation_matrix(df_clean)
    plot_country_distribution(df_clean)
    plot_price_vs_rating(df_clean)
    plot_boxplots_by_country(df_clean)
    plot_top_regions(df_clean)

    # Models supervisats
    plot_predictions_vs_real(sup)
    plot_cv_comparison(sup)
    plot_feature_importance(sup)
    plot_linear_coefficients(lr_analysis)
    plot_residuals(lr_analysis["residuals"], sup["results"]["lr"]["y_pred"])
    plot_error_by_quartile(err)

    # No supervisat
    plot_silhouette_scores(unsup)
    plot_clusters(df_clean, unsup)

    # Tests d'hipòtesi
    plot_hypothesis_test_country(df_clean)

    print(f"\n[FIG] Totes les figures desades a {FIGURES_DIR}")
