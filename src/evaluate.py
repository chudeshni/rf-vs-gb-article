"""Расчёт метрик и сохранение таблицы результатов."""

import os
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def evaluate_models(trained: dict, X_test, y_test) -> pd.DataFrame:
    """Считает accuracy, f1, roc_auc для каждой модели."""
    rows = {}
    for name, info in trained.items():
        model = info["model"]
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        rows[name] = {
            "fit_time_sec": info["fit_time_sec"],
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "f1": round(f1_score(y_test, y_pred), 4),
            "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        }

    df = pd.DataFrame(rows).T
    print("\n=== Результаты ===")
    print(df)

    os.makedirs("results/tables", exist_ok=True)
    out_path = "results/tables/results.csv"
    df.to_csv(out_path)
    print(f"\nТаблица сохранена: {out_path}")
    return df