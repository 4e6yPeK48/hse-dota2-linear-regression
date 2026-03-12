# Dota 2 Match Outcome Prediction (HSE ML-1, 2026)

Проект для предсказания победы Radiant в матчах Dota 2 на основе табличных признаков и расширенной генерации фичей (история героев, драфт-взаимодействия, контекст по MMR и т.д.).

## Соревнование

Kaggle competition:  
https://www.kaggle.com/competitions/dota-2-hse-ml-1-course-competition-2026/overview

Датасеты (`matches_df_train.csv`, `matches_df_test.csv`, `player_df.csv`, `Constants.Heroes.csv`, а также дополнительные `dota_adv.csv`, `game_chat.csv`) находятся там же — во вкладке **Data** соревнования.

## Что есть в проекте

- единый пайплайн обучения и инференса (`main.py`)
- валидация по времени (`src/validation.py`)
- генерация признаков (`src/features.py`, `src/features_v2.py`)
- продвинутые энкодеры:
  - `PlayerHistoryEncoder` (`src/player_history.py`)
  - `DraftRelationEncoder` (`src/draft_relations.py`)
  - `HeroContextEncoder` (`src/hero_context.py`)
- модели: CuML Logistic Regression, XGBoost, LightGBM (`src/models.py`)
- Optuna-тюнинг (`src/tune_optuna.py`)
- сохранение артефактов и реестр запусков в SQLite (`src/artifacts.py`, `src/registry.py`)

## Быстрый старт

Если данные уже лежат в корне проекта:

```powershell
python main.py train --model-name xgb --feature-profile xgb
```

Показать последние запуски:

```powershell
python main.py show-runs --limit 10
```

Сравнить модели на CV:

```powershell
python main.py benchmark --model-name logreg --benchmark-model-name xgb
```

## Артефакты

После обучения в `artifacts/<run_id>/` сохраняются:

- `config.json`
- `metrics.json`
- `feature_names.json`
- `model.pkl`
- `oof.parquet`
- `test_pred.parquet`
- `submission.csv`

## Структура данных (локально)

Ожидаемые файлы в `data_dir` (по умолчанию `.`):

- `matches_df_train.csv`
- `matches_df_test.csv`
- `player_df.csv`
- `Constants.Heroes.csv`
- `dota_adv.csv` (доп. признаки advantage)
- `game_chat.csv` (для текстовой части ноутбуков)