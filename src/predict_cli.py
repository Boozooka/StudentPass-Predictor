"""
CLI-предсказание на сохранённой модели.
Запуск:
    python src/predict_cli.py
"""
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

MODEL_PATH = Path("models/studentpass_model.joblib")
DATA_PATH = Path("../data/student-mat.csv")


def load_defaults():
    df = pd.read_csv(DATA_PATH, sep=";")
    for c in ["G1", "G2", "G3"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    X = df.drop(columns=["G3"])
    defaults = {}
    for c in X.columns:
        if X[c].dtype.kind in "if":
            defaults[c] = float(X[c].median())
        else:
            defaults[c] = X[c].mode()[0]
    return X.columns.tolist(), defaults


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Модель не найдена: {MODEL_PATH}. Сначала запустите train_and_save.py"
        )

    model = joblib.load(MODEL_PATH)
    columns, defaults = load_defaults()

    print("=== StudentPass Predictor (CLI) ===")
    print("Введите значения ключевых признаков (Enter — по умолчанию).")
    keys = ["age", "studytime", "failures", "absences", "G1", "G2", "goout", "Medu",
            "sex", "school"]

    row = defaults.copy()
    for k in keys:
        prompt = f"{k} (по умолчанию {row[k]}): "
        val = input(prompt).strip()
        if val == "":
            continue
        try:
            if k in ("sex", "school"):
                row[k] = val
            else:
                row[k] = float(val)
        except ValueError:
            print(f"  Некорректное значение '{val}' — используем по умолчанию")

    df_row = pd.DataFrame([row])[columns]

    try:
        proba = model.predict_proba(df_row)[0, 1]
        pred = int(model.predict(df_row)[0])
        print(f"\nКласс: {'Сдал' if pred == 1 else 'Не сдал'} (pass={pred})")
        print(f"Вероятность сдачи: {proba:.3f}")
    except Exception as e:
        print(f"Ошибка предсказания: {e}")


if __name__ == "__main__":
    main()