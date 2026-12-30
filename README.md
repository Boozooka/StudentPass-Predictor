# StudentPass Predictor — Lab 18 Final Project

Интеллектуальная система прогнозирования академической успеваемости студентов.
Бинарная классификация: `pass = 1`, если `G3 >= 10`, иначе `0`.

## Данные
UCI Student Performance (`student-mat.csv`, Cortez & Silva, 2008), лицензия CC BY 4.0.
395 объектов, 32 признака (15 числовых + 17 категориальных).

## Структура
- `data/student-mat.csv` — исходные данные
- `src/train_and_save.py` — полный пайплайн (EDA → split → модели → эксперименты → финальная оценка → ошибки → SHAP → интерфейс → тесты → сохранение)
- `src/predict_cli.py` — CLI-предсказание на сохранённой модели
- `models/studentpass_model.joblib` — артефакт (создаётся при запуске)
- `reports/figures/` — графики
- `notebooks/` — при необходимости оформить как ноутбук по секциям `# %%`

## Запуск
```bash
pip install -r requirements.txt
python src/train_and_save.py