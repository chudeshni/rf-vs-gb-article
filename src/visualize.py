"""Построение графиков для статьи."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


FIG_DIR = "results/figures"


def _ensure_dir():
    os.makedirs(FIG_DIR, exist_ok=True)


def plot_metrics(df_results: pd.DataFrame):
    """Столбчатая диаграмма accuracy / f1 / roc_auc."""
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(8, 5))
    df_results[["accuracy", "f1", "roc_auc"]].plot(kind="bar", ax=ax)
    ax.set_title("Сравнение Random Forest и Gradient Boosting")
    ax.set_ylabel("Значение метрики")
    ax.set_ylim(0.5, 1.0)
    ax.legend(loc="lower right")
    plt.xticks(rotation=0)
    plt.tight_layout()
    path = f"{FIG_DIR}/metrics_comparison.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Сохранено: {path}")


def plot_fit_time(df_results: pd.DataFrame):
    """Время обучения."""
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(6, 4))
    df_results["fit_time_sec"].plot(
        kind="bar", color=["#4C72B0", "#DD8452"], ax=ax
    )
    ax.set_title("Время обучения (секунды)")
    ax.set_ylabel("Секунды")
    plt.xticks(rotation=0)
    plt.tight_layout()
    path = f"{FIG_DIR}/fit_time.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Сохранено: {path}")


def plot_feature_importance(trained: dict, feature_names):
    """Сравнение feature_importances_ у RF и GB."""
    _ensure_dir()
    rf = trained["Random Forest"]["model"]
    gb = trained["Gradient Boosting"]["model"]

    fi = pd.DataFrame({
        "feature": feature_names,
        "rf_importance": rf.feature_importances_,
        "gb_importance": gb.feature_importances_,
    }).sort_values("rf_importance", ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(fi))
    ax.barh(y_pos - 0.2, fi["rf_importance"], 0.4, label="Random Forest")
    ax.barh(y_pos + 0.2, fi["gb_importance"], 0.4, label="Gradient Boosting")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(fi["feature"])
    ax.invert_yaxis()
    ax.set_xlabel("Важность признака")
    ax.set_title("Топ-10 признаков: RF vs GB")
    ax.legend()
    plt.tight_layout()
    path = f"{FIG_DIR}/feature_importance.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Сохранено: {path}")