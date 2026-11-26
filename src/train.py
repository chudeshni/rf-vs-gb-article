"""Обучение моделей с замером времени."""

import time
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


def get_models(random_state: int = 42):
    """Возвращает словарь {имя: модель}."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=random_state, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, random_state=random_state
        ),
    }


def train_models(X_train, y_train, random_state: int = 42):
    """
    Обучает модели, замеряет время fit.
    Возвращает: dict {имя: {"model": model, "fit_time_sec": float}}
    """
    trained = {}
    for name, model in get_models(random_state).items():
        print(f"Обучение: {name}...")
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - start
        trained[name] = {"model": model, "fit_time_sec": round(fit_time, 4)}
        print(f"  готово за {fit_time:.4f} сек")
    return trained