# Сравнение Random Forest и Gradient Boosting

Экспериментальное сравнение двух ансамблевых алгоритмов машинного обучения
в задаче бинарной классификации на табличных данных (датасет Heart Disease).

## Результаты

| Модель | Время обучения (с) | Accuracy | F1 | ROC-AUC |
|---|---|---|---|---|
| Random Forest | 0.1833 | 0.8361 | 0.8649 | 0.9161 |
| Gradient Boosting | 0.0972 | 0.8197 | 0.8451 | 0.8788 |

## Структура

- `src/` — исходный код (загрузка данных, обучение, метрики, графики)
- `results/` — таблица с метриками и графики
- `article/` — текст статьи

## Запуск

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
python src/main.py