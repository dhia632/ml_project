"""Exemple de tests unitaires du pipeline ML."""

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
