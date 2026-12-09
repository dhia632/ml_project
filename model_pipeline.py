"""Fonctions modulaires du pipeline ML : prédiction de l'âge avec LightGBM."""

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split

# Colonnes catégorielles (déjà encodées en nombres dans le CSV)
CATEGORICAL_COLUMNS = [
    "workclass",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]

# Hyperparamètres retenus par validation croisée dans le notebook
BEST_PARAMS = {"num_leaves": 31, "min_child_samples": 20, "colsample_bytree": 0.6}


def _make_model(**best_params):
    """Crée un LGBMRegressor avec les hyperparamètres fixes du projet."""
    return lgb.LGBMRegressor(
        n_estimators=700,
        learning_rate=0.03,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=5,
        cat_smooth=20,
        random_state=42,
        verbose=-1,
        **best_params,
    )


def prepare_data(path="adult_prepared.csv"):
    """Charge le CSV, sépare X / y puis train / test (80 % / 20 %).

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    data = pd.read_csv(path)
    X = data.drop(columns=["age"])  # toutes les colonnes sauf l'âge
    y = data["age"]  # la cible à prédire
    return train_test_split(X, y, test_size=0.2, random_state=42)


def tune_hyperparameters(X_train, y_train):
    """Cherche les meilleurs hyperparamètres par validation croisée (train seul).

    Attention : étape lente (environ 1 à 2 minutes).

    Returns:
        dict: num_leaves, min_child_samples, colsample_bytree.
    """
    best = None
    for nl in [7, 15, 31]:
        for mcs in [20, 50, 100]:
            for cs in [0.6, 0.8]:
                params = dict(num_leaves=nl, min_child_samples=mcs, colsample_bytree=cs)
                pred_cv = cross_val_predict(
                    _make_model(**params),
                    X_train,
                    y_train,
                    cv=KFold(4, shuffle=True, random_state=1),
                    params={"categorical_feature": CATEGORICAL_COLUMNS},
                )
                score = r2_score(y_train, pred_cv)
                if best is None or score > best[0]:
                    best = (score, params)
    print(f"Meilleur R2 en validation croisée : {best[0]:.4f} {best[1]}")
    return best[1]


def train_model(X_train, y_train, params=None):
    """Entraîne un LightGBM et retourne le modèle.

    Args:
        X_train, y_train: données d'entraînement.
        params (dict): hyperparamètres (BEST_PARAMS par défaut).
    """
    model = _make_model(**(params or BEST_PARAMS))
    model.fit(X_train, y_train, categorical_feature=CATEGORICAL_COLUMNS)
    return model


def evaluate_model(model, X_test, y_test):
    """Évalue le modèle sur le jeu de test.

    Returns:
        dict: MAE, RMSE, R2, précision à ±5 ans et à ±10 ans (en %).
    """
    pred = model.predict(X_test)
    erreur = np.abs(y_test - pred)
    metrics = {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "R2": r2_score(y_test, pred),
        "precision_5ans": (erreur <= 5).mean() * 100,
        "precision_10ans": (erreur <= 10).mean() * 100,
    }
    for nom, valeur in metrics.items():
        print(f"{nom} : {valeur:.3f}")
    return metrics


def save_model(model, path="model.joblib"):
    """Sauvegarde le modèle entraîné sur le disque avec joblib."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans {path}")


def load_model(path="model.joblib"):
    """Charge un modèle sauvegardé depuis le disque."""
    return joblib.load(path)
