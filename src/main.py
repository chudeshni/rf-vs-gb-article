"""Точка входа: загрузка -> обучение -> оценка -> графики."""

from data_loader import load_data
from train import train_models
from evaluate import evaluate_models
from visualize import plot_metrics, plot_fit_time, plot_feature_importance


def main():
    # 1. Данные
    X_train, X_test, y_train, y_test = load_data()

    # 2. Обучение
    trained = train_models(X_train, y_train)

    # 3. Метрики
    df_results = evaluate_models(trained, X_test, y_test)

    # 4. Графики
    plot_metrics(df_results)
    plot_fit_time(df_results)
    plot_feature_importance(trained, X_train.columns)


if __name__ == "__main__":
    main()