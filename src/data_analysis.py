"""
data_analysis.py
================
Anàlisi de les dades: tres models supervisats (LR, RF, XGBoost),
clustering no supervisat (K-Means), VIF, residuals,
anàlisi d'errors i contrastos d'hipòtesi.
Cobreix l'apartat 4 complet de l'enunciat.

Autor: Pau Braun Arañó
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
import xgboost as xgb
from config import RANDOM_STATE, NUMERIC_FEATURES, CATEGORICAL_FEATURES


# =============================================================================
# APARTAT 4.1 — MODELS SUPERVISATS
# =============================================================================

def build_preprocessor() -> ColumnTransformer:
    """Pipeline de preprocessament: estandarditza num. i codifica cat."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         CATEGORICAL_FEATURES),
    ])


def train_supervised_models(df: pd.DataFrame) -> dict:
    """
    Entrena tres models supervisats per predir el preu:
    1. Regressió Lineal (model base interpretable)
    2. Random Forest (no-lineal, capta interaccions)
    3. XGBoost / Gradient Boosting (estat de l'art en taula)

    Compara amb MAE, RMSE, R² i validació creuada de 5 plecs.
    """
    print("\n" + "=" * 60)
    print("APARTAT 4.1 — MODELS SUPERVISATS (3 models)")
    print("=" * 60)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].copy()
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype(str)
    y = df["price_eur"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor()
    models_config = [
        ("lr", "Regressió Lineal", LinearRegression()),
        ("rf", "Random Forest", RandomForestRegressor(
            n_estimators=200, max_depth=15,
            random_state=RANDOM_STATE, n_jobs=-1
        )),
        ("xgb", "XGBoost", xgb.XGBRegressor(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, n_jobs=-1, verbosity=0
        )),
    ]

    results = {}
    cv_folds_per_model = {}

    for key, name, model in models_config:
        pipeline = Pipeline([("preprocessor", preprocessor), ("regressor", model)])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        metrics = {
            "MAE": mean_absolute_error(y_test, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
            "R2": r2_score(y_test, y_pred),
        }
        cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="r2", n_jobs=-1)
        metrics["R2_CV_mean"] = cv_scores.mean()
        metrics["R2_CV_std"] = cv_scores.std()
        cv_folds_per_model[name] = cv_scores

        print(f"\n--- {name} ---")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

        results[key] = {
            "name": name,
            "metrics": metrics,
            "y_pred": y_pred,
            "pipeline": pipeline,
        }

    # Importància del Random Forest
    rf_pipeline = results["rf"]["pipeline"]
    feature_names = (NUMERIC_FEATURES +
                     list(rf_pipeline.named_steps["preprocessor"]
                          .named_transformers_["cat"]
                          .get_feature_names_out(CATEGORICAL_FEATURES)))
    rf_importances = pd.DataFrame({
        "feature": feature_names,
        "importance": rf_pipeline.named_steps["regressor"].feature_importances_,
    }).sort_values("importance", ascending=False)

    # Importància del XGBoost (per comparació)
    xgb_pipeline = results["xgb"]["pipeline"]
    xgb_importances = pd.DataFrame({
        "feature": feature_names,
        "importance": xgb_pipeline.named_steps["regressor"].feature_importances_,
    }).sort_values("importance", ascending=False)

    print("\n--- Top 10 variables més importants (Random Forest) ---")
    print(rf_importances.head(10).to_string(index=False))

    return {
        "results": results,
        "y_test": y_test,
        "rf_importances": rf_importances,
        "xgb_importances": xgb_importances,
        "cv_folds": cv_folds_per_model,
        "feature_names": feature_names,
    }


def analyze_linear_model(sup_results: dict, df: pd.DataFrame) -> dict:
    """
    Anàlisi estadístic del model lineal:
    - Coeficients estandarditzats
    - VIF per detectar multicolinealitat
    - Estadístics i normalitat dels residuals
    """
    print("\n" + "=" * 60)
    print("APARTAT 4.1 — ANÀLISI INTERPRETATIVA DEL MODEL LINEAL")
    print("=" * 60)

    lr_pipeline = sup_results["results"]["lr"]["pipeline"]
    preprocessor = lr_pipeline.named_steps["preprocessor"]
    regressor = lr_pipeline.named_steps["regressor"]

    cat_names = list(preprocessor.named_transformers_["cat"]
                     .get_feature_names_out(CATEGORICAL_FEATURES))
    feature_names = NUMERIC_FEATURES + cat_names

    coefs = pd.DataFrame({
        "feature": feature_names,
        "coefficient": regressor.coef_,
    })
    coefs["abs_coef"] = coefs["coefficient"].abs()
    coefs = coefs.sort_values("abs_coef", ascending=False).drop(columns="abs_coef")
    print(f"\nIntercept: {regressor.intercept_:.4f}")
    print("\n--- Top 10 coeficients per magnitud ---")
    print(coefs.head(10).to_string(index=False))

    # VIF
    X_num = df[NUMERIC_FEATURES].copy()
    X_num_scaled = (X_num - X_num.mean()) / X_num.std()
    vif_data = pd.DataFrame({
        "variable": NUMERIC_FEATURES,
        "VIF": [variance_inflation_factor(X_num_scaled.values, i)
                for i in range(X_num_scaled.shape[1])],
    })
    print("\n--- VIF (multicolinealitat) ---")
    print(vif_data.to_string(index=False))

    # Residuals
    y_test = sup_results["y_test"].values
    y_pred = sup_results["results"]["lr"]["y_pred"]
    residuals = y_test - y_pred

    res_stat, res_p = stats.normaltest(residuals)
    print(f"\n--- Residuals ---")
    print(f"  Mitjana: {residuals.mean():.4f}")
    print(f"  Desv. estàndard: {residuals.std():.4f}")
    print(f"  Skewness: {stats.skew(residuals):.4f}")
    print(f"  Kurtosis: {stats.kurtosis(residuals):.4f}")
    print(f"  D'Agostino p={res_p:.4e} -> {'Normal' if res_p > 0.05 else 'NO normal'}")

    return {
        "coefficients": coefs,
        "intercept": float(regressor.intercept_),
        "vif": vif_data,
        "residuals": residuals,
        "residual_stats": {
            "mean": float(residuals.mean()),
            "std": float(residuals.std()),
            "skew": float(stats.skew(residuals)),
            "kurtosis": float(stats.kurtosis(residuals)),
            "normality_p": float(res_p),
        },
    }


def error_analysis(sup_results: dict) -> dict:
    """
    Anàlisi detallada dels errors del millor model (XGBoost).
    Examina l'error absolut per rang de preu i per país.
    """
    print("\n" + "=" * 60)
    print("APARTAT 4.1 — ANÀLISI D'ERRORS (XGBoost)")
    print("=" * 60)

    y_test = sup_results["y_test"].values
    y_pred = sup_results["results"]["xgb"]["y_pred"]
    abs_errors = np.abs(y_test - y_pred)

    # Errors per quartil de preu real
    quartiles = pd.qcut(y_test, q=4,
                        labels=["Q1 (baix)", "Q2", "Q3", "Q4 (alt)"])
    error_by_quartile = pd.DataFrame({
        "quartile": quartiles,
        "abs_error": abs_errors,
        "y_real": y_test,
    }).groupby("quartile", observed=True).agg(
        MAE=("abs_error", "mean"),
        median_AE=("abs_error", "median"),
        n=("abs_error", "count"),
        preu_mitja=("y_real", "mean"),
    ).round(2)
    error_by_quartile["MAPE_pct"] = (error_by_quartile["MAE"] / error_by_quartile["preu_mitja"] * 100).round(1)

    print("\n--- Error per quartil de preu real ---")
    print(error_by_quartile)

    return {
        "abs_errors": abs_errors,
        "error_by_quartile": error_by_quartile,
    }


# =============================================================================
# APARTAT 4.1 (continuació) — MODEL NO SUPERVISAT
# =============================================================================

def unsupervised_analysis(df: pd.DataFrame) -> dict:
    """K-Means clustering amb selecció de k òptim via silueta."""
    print("\n" + "=" * 60)
    print("APARTAT 4.1 — MODEL NO SUPERVISAT (K-Means)")
    print("=" * 60)

    cluster_features = ["price_eur", "average_rating", "num_ratings",
                        "alcohol_content", "wine_age"]
    X = df[cluster_features].copy()
    X["num_ratings"] = np.log1p(X["num_ratings"])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    silhouettes = {}
    inertias = {}
    for k in range(2, 8):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels, sample_size=1500,
                              random_state=RANDOM_STATE)
        silhouettes[k] = sil
        inertias[k] = km.inertia_
        print(f"  k={k}: silueta={sil:.4f}, inèrcia={km.inertia_:.1f}")

    best_k = max(silhouettes, key=silhouettes.get)
    print(f"\n[K-MEANS] Millor k segons silueta: {best_k}")

    final_km = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    cluster_labels = final_km.fit_predict(X_scaled)

    df_clusters = df[cluster_features].copy()
    df_clusters["cluster"] = cluster_labels
    cluster_profile = df_clusters.groupby("cluster").mean().round(2)
    cluster_sizes = pd.Series(cluster_labels).value_counts().sort_index()

    print("\n--- Perfil dels clústers ---")
    print(cluster_profile)
    print("\n--- Mida dels clústers ---")
    print(cluster_sizes)

    return {
        "best_k": best_k,
        "silhouettes": silhouettes,
        "inertias": inertias,
        "cluster_labels": cluster_labels,
        "cluster_profile": cluster_profile,
        "cluster_sizes": cluster_sizes,
    }


# =============================================================================
# APARTAT 4.2 — CONTRAST D'HIPÒTESI
# =============================================================================

def hypothesis_testing(df: pd.DataFrame) -> dict:
    """Tres contrastos d'hipòtesi amb verificació prèvia de supòsits."""
    print("\n" + "=" * 60)
    print("APARTAT 4.2 — CONTRAST D'HIPÒTESI")
    print("=" * 60)

    results = {}

    # Test 1: Preu entre països
    print("\n--- Test 1: Preu mitjà entre països ---")
    spain = df[df["country"] == "Spain"]["price_eur"].values
    france = df[df["country"] == "France"]["price_eur"].values
    italy = df[df["country"] == "Italy"]["price_eur"].values
    print(f"  Mostres: ES={len(spain)}, FR={len(france)}, IT={len(italy)}")

    n_es = stats.normaltest(spain)
    n_fr = stats.normaltest(france)
    n_it = stats.normaltest(italy)
    levene = stats.levene(spain, france, italy)
    print(f"  Normalitat ES p={n_es.pvalue:.2e}, FR p={n_fr.pvalue:.2e}, IT p={n_it.pvalue:.2e}")
    print(f"  Levene p={levene.pvalue:.2e}")

    # Supòsits no compleixen → Kruskal-Wallis
    kw = stats.kruskal(spain, france, italy)
    print(f"  Kruskal-Wallis: H={kw.statistic:.4f}, p={kw.pvalue:.4e}")
    results["test1"] = {
        "type": "Kruskal-Wallis",
        "stat": kw.statistic, "pvalue": kw.pvalue,
        "reject_h0": kw.pvalue < 0.05,
        "means": {
            "Spain": float(spain.mean()),
            "France": float(france.mean()),
            "Italy": float(italy.mean()),
        },
    }

    # Test 2: Correlació preu-valoració
    print("\n--- Test 2: Correlació preu-valoració ---")
    pearson = stats.pearsonr(df["price_eur"], df["average_rating"])
    spearman = stats.spearmanr(df["price_eur"], df["average_rating"])
    print(f"  Pearson r={pearson.statistic:.4f}, p={pearson.pvalue:.4e}")
    print(f"  Spearman ρ={spearman.statistic:.4f}, p={spearman.pvalue:.4e}")
    results["test2"] = {
        "pearson_r": pearson.statistic, "pearson_p": pearson.pvalue,
        "spearman_r": spearman.statistic, "spearman_p": spearman.pvalue,
        "reject_h0": pearson.pvalue < 0.05,
    }

    # Test 3: Populars vs menys populars
    print("\n--- Test 3: Vins populars vs menys populars ---")
    median_ratings = df["num_ratings"].median()
    popular = df[df["num_ratings"] > median_ratings]["price_eur"].values
    less_popular = df[df["num_ratings"] <= median_ratings]["price_eur"].values
    print(f"  Mediana num_ratings: {median_ratings:.0f}")
    u = stats.mannwhitneyu(popular, less_popular, alternative="two-sided")
    print(f"  Mann-Whitney: U={u.statistic:.0f}, p={u.pvalue:.4e}")
    print(f"  Mediana populars: {np.median(popular):.2f}€")
    print(f"  Mediana menys populars: {np.median(less_popular):.2f}€")
    results["test3"] = {
        "type": "Mann-Whitney U",
        "stat": u.statistic, "pvalue": u.pvalue,
        "reject_h0": u.pvalue < 0.05,
        "median_popular": float(np.median(popular)),
        "median_less_popular": float(np.median(less_popular)),
    }

    return results
