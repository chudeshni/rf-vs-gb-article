"""Загрузка и подготовка данных Heart Disease."""

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


def load_data(test_size: float = 0.2, random_state: int = 42):
    """
    Загружает датасет Heart Disease, приводит target к int,
    делит на train/test со стратификацией.

    Возвращает: X_train, X_test, y_train, y_test
    """
    print("Загрузка датасета Heart Disease...")
    data = fetch_openml(
        name="heart-disease",
        version=1,
        as_frame=True,
        target_column="target",
    )
    X = data.data
    y = data.target.astype(int)

    print(f"Размер данных: {X.shape}")
    print(f"Распределение классов:\n{y.value_counts()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test
