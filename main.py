import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def run_prepare():
    """Étape : préparation des données. Retourne X_train, X_test, y_train, y_test."""
    X_train, X_test, y_train, y_test = prepare_data()
    print(f"Données prêtes : train {X_train.shape} | test {X_test.shape}")
    return X_train, X_test, y_train, y_test


def run_train(X_train, y_train):
    """Étape : entraînement du modèle. Retourne le modèle."""
    return train_model(X_train, y_train)


def run_save(model):
    """Étape : sauvegarde du modèle sur disque."""
    save_model(model)


def run_load():
    """Étape : chargement du modèle depuis le disque."""
    return load_model()


def run_evaluate(model, X_test, y_test):
    """Étape : évaluation du modèle. Retourne les métriques."""
    return evaluate_model(model, X_test, y_test)


def main():
    """Exécute une étape choisie via --step."""
    parser = argparse.ArgumentParser(description="Pipeline ML : prédiction de l'âge")
    parser.add_argument(
        "--step",
        choices=["prepare", "train", "evaluate", "all"],
        required=True,
        help="Étape à exécuter",
    )
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = run_prepare()

    if args.step == "train":
        run_save(run_train(X_train, y_train))
    elif args.step == "evaluate":
        run_evaluate(run_load(), X_test, y_test)
    elif args.step == "all":
        model = run_train(X_train, y_train)
        run_save(model)
        run_evaluate(model, X_test, y_test)


if __name__ == "__main__":
    main()
