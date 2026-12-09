"""Pipeline Prefect : orchestration des étapes du projet ML."""

import argparse
import os
import subprocess
import sys

from prefect import flow, task

import main

# Adresse du dépôt Git distant (à renseigner, ou via la variable REPO_URL)
REPO_URL = os.environ.get("REPO_URL", "")
REPO_DIR = "project_repo"

# On ne vérifie que nos fichiers (sinon venv/ serait scanné : très lent)
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]

TEST_FILE = "test_model.py"
TEST_CODE = '''"""Exemple de tests unitaires du pipeline ML."""

from model_pipeline import load_model, prepare_data, save_model, train_model


def test_prepare_data_shapes():
    """Le split doit être 80/20, sans la colonne age."""
    X_train, X_test, y_train, y_test = prepare_data()
    assert "age" not in X_train.columns
    assert len(X_train) == len(y_train)
    assert abs(len(X_test) / (len(X_train) + len(X_test)) - 0.2) < 0.01


def test_train_predict_save_load(tmp_path):
    """Un modèle entraîné prédit des âges plausibles et survit à save/load."""
    X_train, X_test, y_train, _ = prepare_data()
    model = train_model(X_train.head(1000), y_train.head(1000))
    path = tmp_path / "model.joblib"
    save_model(model, path)
    pred = load_model(path).predict(X_test.head(5))
    assert len(pred) == 5
    assert all(10 < p < 100 for p in pred)
'''


def _run(cmd, check=True):
    """Exécute une commande shell et retourne son code de sortie."""
    print("$", " ".join(cmd))
    return subprocess.run(cmd, check=check).returncode


# ---------------- TASKS : récupération du projet + environnement ------------
@task(name="fetch-project")
def fetch_project():
    """Récupère le projet depuis le dépôt Git distant (clone, puis pull)."""
    if not REPO_URL:
        print("REPO_URL non renseignée : récupération du projet ignorée.")
        return
    if os.path.isdir(os.path.join(REPO_DIR, ".git")):
        _run(["git", "-C", REPO_DIR, "pull"])
    else:
        _run(["git", "clone", REPO_URL, REPO_DIR])


@task(name="install-dependencies")
def install_dependencies():
    """1) Installe les dépendances listées dans requirements.txt."""
    _run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


# ---------------- TASKS : suivi du code (étape 4) ---------------------------
@task(name="format-code")
def format_code():
    """Formate le code avec black."""
    _run([sys.executable, "-m", "black", *FILES])


@task(name="code-quality")
def check_quality():
    """Analyse la qualité du code avec flake8 (affiche les avertissements)."""
    _run(
        [sys.executable, "-m", "flake8", "--max-line-length", "88", *FILES],
        check=False,
    )


@task(name="code-security")
def check_security():
    """Analyse la sécurité du code avec bandit (sévérité moyenne et plus)."""
    _run([sys.executable, "-m", "bandit", "-q", "-ll", *FILES], check=False)


@task(name="unit-tests")
def run_unit_tests():
    """Crée un exemple de test unitaire (s'il n'existe pas) puis l'exécute."""
    if not os.path.exists(TEST_FILE):
        with open(TEST_FILE, "w", encoding="utf-8") as f:
            f.write(TEST_CODE)
        print(f"{TEST_FILE} créé.")
    _run([sys.executable, "-m", "pytest", "-q", TEST_FILE])


# ---------------- TASKS : data / modèle (appellent main.py) -----------------
@task(name="prepare-data")
def prepare_data_task():
    """2) Préparation des données."""
    return main.run_prepare()


@task(name="train-model")
def train_model_task(X_train, y_train):
    """3) Entraînement du modèle."""
    return main.run_train(X_train, y_train)


@task(name="save-model")
def save_model_task(model):
    """4) Sauvegarde du modèle."""
    main.run_save(model)


@task(name="load-model")
def load_model_task():
    """5) Chargement du modèle."""
    return main.run_load()


@task(name="evaluate-model")
def evaluate_model_task(model, X_test, y_test):
    """6) Évaluation du modèle."""
    return main.run_evaluate(model, X_test, y_test)


# ----------------------------- FLOWS ----------------------------------------
@flow(name="install")
def install_flow():
    """Flow : installation des dépendances."""
    install_dependencies()


@flow(name="code")
def code_flow():
    """Flow : formatage, qualité, sécurité et tests unitaires."""
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train")
def train_flow():
    """Flow : préparation des données et entraînement du modèle."""
    X_train, X_test, y_train, y_test = prepare_data_task()
    train_model_task(X_train, y_train)


@flow(name="evaluate")
def evaluate_flow():
    """Flow : chargement du modèle et évaluation."""
    model = load_model_task()
    X_train, X_test, y_train, y_test = prepare_data_task()
    evaluate_model_task(model, X_test, y_test)


@flow(name="all")
def all_flow():
    """Flow complet : projet, code, puis étapes 2-3-4 et 6."""
    fetch_project()
    code_flow()
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, X_test, y_test)


FLOWS = {
    "install": install_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,  # nom utilisé dans le sujet de l'atelier
    "evaluate": evaluate_flow,
    "all": all_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
