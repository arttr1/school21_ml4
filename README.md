# Supervised Learning. Classification

## Датасет

https://www.kaggle.com/competitions/DontGetKicked/data

## Задания

1. Скачать данные с соревнования DontGetKicked.
2. Разделить данные на train/validation/test, используя поле PurchDate. Тест должен быть позже валидации, а валидация позже train (train.PurchDate < valid.PurchDate < test.PurchDate). Использовать первую 1/3 дат для train, последнюю 1/3 для test, среднюю 1/3 для валидации.
3. Использовать LabelEncoder или OneHotEncoder для предобработки категориальных переменных. Не допускать data leakage (fit на train, apply на val и test). Рассмотреть альтернативные подходы для новых категорий в val/test.
4. Обучить LogisticRegression, GaussianNB, KNN из sklearn на train и проверить качество на validation. Целевая переменная IsBadBuy бинарная. Нормализовать данные перед обучением. Получить хотя бы 0.15 Gini score (лучший из трех).
5. Реализовать расчет Gini score через 2*ROC AUC - 1. Проверить, что результат примерно равен abs(2*sklearn.metrics.roc_auc_score - 1).
6. Реализовать собственные версии LogisticRegression, KNN и NaiveBayes. Для LogisticRegression вычислить градиент loss и использовать стохастический градиентный спуск. Воспроизвести результаты из шага 4.
7. Создать нелинейные признаки (отношения, groupby признаки). Добавить в pipeline и повторить шаг 4. Увеличился ли Gini score?
8. Определить лучшие признаки по коэффициентам логистической модели. Устранить бесполезные признаки вручную и через L1 регуляризацию. Какой подход лучше по Gini?
9. Выбрать лучшую модель (алгоритм + набор признаков) и настроить гиперпараметры для увеличения Gini на validation.
10. Проверить Gini на всех трех датасетах (train, valid, test). Есть ли падение качества на test? Есть ли переобучение?
11. Реализовать метрики Recall, Precision, F1 score и AUC PR. Сравнить алгоритмы на test по AUC PR.
12. Какую метрику для бинарных предсказаний лучше использовать для задачи определения " lemon" автомобилей?

## Что было сделано

### src/ml4_lib.py

**Метрики:**
- `precision`, `recall`, `f1_score` — стандартные метрики классификации
- `roc_auc` — площадь под ROC-кривой
- `pr_auc` — площадь под PR-кривой
- `gini` — 2 * roc_auc - 1

**Функции:**
- `data_train_test_split` — разбиение данных по дате на train/val/test

**Классы (совместимы с sklearn):**
- `KNN` — k ближайших соседей с методами fit, predict, predict_proba
- `LogReg` — логистическая регрессия с SGD, поддержкой ridge/lasso/elastic регуляризации
- `GausianNB` — гауссовский наивный Байес
- `FeatureEngineer` — генерация новых признаков (разности цен, отношения, groupby признаки)

### src/ml4.ipynb

- Загрузка и анализ данных (72,983 строки, 34 колонки)
- Разбиение данных по дате покупки (train ~33%, val ~33%, test ~33%)
- Preprocessing pipeline с ColumnTransformer:
  - Категориальные признаки: OrdinalEncoder с handle_unknown='use_encoded_value'
  - Числовые признаки: StandardScaler
- Обучение и сравнение моделей sklearn: LogisticRegression, GaussianNB, KNeighborsClassifier
- Обучение собственных моделей (KNN, LogReg, GausianNB)
- Feature engineering: создание новых признаков (разницы цен, отношения, groupby средние)
- Настройка гиперпараметров и оценка финального качества
