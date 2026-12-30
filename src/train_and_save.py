"""
StudentPass Predictor — Lab 18 Final Project
============================================================
Полный пайплайн: EDA → split 60/20/20 → пайплайн → baseline + модели →
три контролируемых эксперимента → однократная финальная оценка на тесте →
анализ ошибок → объяснимость → интерактивный интерфейс → 10 тестов →
сохранение/загрузка → исследование смещения → порог по стоимости.

Запуск: python src/train_and_save.py
Для ipywidgets: запускать в Jupyter/Colab.
"""

# %% 0. Окружение и seed
import sys
import platform
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay, roc_curve
)
from sklearn.base import clone
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())
import sklearn
print("sklearn:", sklearn.__version__)

Path("reports/figures").mkdir(parents=True, exist_ok=True)
Path("models").mkdir(parents=True, exist_ok=True)


# %% 1. Загрузка данных и EDA
DATA_PATH = Path("../data/student-mat.csv")
df = pd.read_csv(DATA_PATH, sep=";")

# G1/G2/G3 читаются как object из-за кавычек — приводим к числу
for col in ["G1", "G2", "G3"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

TARGET = "pass"
df[TARGET] = (df["G3"] >= 10).astype(int)

print(f"\nФорма: {df.shape}")
print(f"Пропуски: {df.isna().sum().sum()}")
print(f"Дубликаты: {df.duplicated().sum()}")
print("Баланс классов (pass):")
print(df[TARGET].value_counts(normalize=True).round(3).to_dict())

# --- График 1: баланс классов
fig, ax = plt.subplots(figsize=(5, 4))
df[TARGET].value_counts().plot(kind="bar", color=["#5cb85c", "#d9534f"], ax=ax)
ax.set_xticklabels(["Сдал (1)", "Не сдал (0)"], rotation=0)
ax.set_title("Баланс классов")
ax.set_ylabel("Число студентов")
plt.tight_layout()
plt.savefig("reports/figures/eda_balance.png", dpi=120)
plt.show()

# --- График 2: распределение G3 с порогом
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(df["G3"], bins=21, color="steelblue", edgecolor="black")
ax.axvline(10, color="red", linestyle="--", label="Порог 10")
ax.set_title("Распределение итоговой оценки G3")
ax.set_xlabel("G3"); ax.set_ylabel("Частота")
ax.legend()
plt.tight_layout()
plt.savefig("reports/figures/eda_g3_dist.png", dpi=120)
plt.show()

# --- График 3: корреляции числовых признаков с G3
num_for_corr = [c for c in df.select_dtypes(include="number").columns
                if c not in [TARGET]]
corr_target = df[num_for_corr].corrwith(df["G3"]).sort_values()

fig, ax = plt.subplots(figsize=(8, 6))
corr_target.plot(kind="barh", color="darkorange", ax=ax)
ax.set_title("Корреляция числовых признаков с G3 (Pearson)")
ax.set_xlabel("r"); ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("reports/figures/eda_corr_g3.png", dpi=120)
plt.show()

# --- График 4: boxplot absences и failures по классам
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.boxplot(x=TARGET, y="absences", data=df, ax=axes[0])
axes[0].set_title("Пропуски по классам")
sns.boxplot(x=TARGET, y="failures", data=df, ax=axes[1])
axes[1].set_title("Прошлые провалы по классам")
plt.tight_layout()
plt.savefig("reports/figures/eda_boxplots.png", dpi=120)
plt.show()


# %% 2. Разбиение 60/20/20 со стратификацией
X = df.drop(columns=["G3", TARGET])
y = df[TARGET]

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED
)

print(f"\ntrain/val/test: {len(X_train)}/{len(X_val)}/{len(X_test)}")
print(f"Доли классов: "
      f"train={y_train.mean():.3f}, val={y_val.mean():.3f}, test={y_test.mean():.3f}")

assert not X_train.index.intersection(X_val.index).size
assert not X_train.index.intersection(X_test.index).size
assert not X_val.index.intersection(X_test.index).size
print("Пересечений индексов нет — ок")


# %% 3. Типы признаков и пайплайн
numeric_cols = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "Dalc", "Walc", "health",
    "absences", "G1", "G2",
]
categorical_cols = [
    "school", "sex", "address", "famsize", "Pstatus",
    "Mjob", "Fjob", "reason", "guardian",
    "schoolsup", "famsup", "paid", "activities", "nursery",
    "higher", "internet", "romantic",
]

# Убедимся, что колонки совпадают с X
assert set(numeric_cols + categorical_cols) == set(X.columns), \
    "Списки колонок не совпадают с X.columns"


def make_preprocessor(num_cols=None, cat_cols=None):
    num_cols = num_cols or numeric_cols
    cat_cols = cat_cols or categorical_cols
    return ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols),
    ])


def make_model(model_type, num_cols=None, cat_cols=None, **params):
    prep = make_preprocessor(num_cols, cat_cols)
    if model_type == "dummy":
        clf = DummyClassifier(strategy="most_frequent")
    elif model_type == "logreg":
        clf = LogisticRegression(max_iter=2000, random_state=SEED, **params)
    elif model_type == "rf":
        clf = RandomForestClassifier(random_state=SEED, n_jobs=-1, **params)
    elif model_type == "gb":
        clf = GradientBoostingClassifier(random_state=SEED, **params)
    else:
        raise ValueError(model_type)
    return Pipeline([("preprocessor", prep), ("model", clf)])


# %% 4. Baseline и кандидаты: сравнение на валидации
candidates = {
    "Dummy (most_frequent)": make_model("dummy"),
    "LogReg (baseline)": make_model("logreg"),
    "RandomForest": make_model("rf", n_estimators=200),
    "GradientBoosting": make_model(
        "gb", n_estimators=200, max_depth=3, learning_rate=0.1
    ),
}

val_rows = []
for name, model in candidates.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else None

    row = {
        "Model": name,
        "F1": f1_score(y_val, y_pred, zero_division=0),
        "Precision": precision_score(y_val, y_pred, zero_division=0),
        "Recall": recall_score(y_val, y_pred, zero_division=0),
    }
    if y_prob is not None:
        row["ROC-AUC"] = roc_auc_score(y_val, y_prob)
        row["PR-AUC"] = average_precision_score(y_val, y_prob)
    val_rows.append(row)

val_df = pd.DataFrame(val_rows).sort_values("F1", ascending=False)
print("\n=== Сравнение моделей на валидации ===")
print(val_df.round(3).to_string(index=False))


# %% 5. Три контролируемых эксперимента
# H1: max_depth RandomForest
print("\n=== H1: max_depth RandomForest ===")
h1_rows = []
for depth in [3, 6, 10, None]:
    m = make_model("rf", n_estimators=200, max_depth=depth)
    m.fit(X_train, y_train)
    p = m.predict(X_val)
    h1_rows.append({
        "max_depth": str(depth),
        "F1_val": f1_score(y_val, p, zero_division=0),
    })
print(pd.DataFrame(h1_rows).round(3).to_string(index=False))

# H2: n_estimators RandomForest
print("\n=== H2: n_estimators RandomForest ===")
h2_rows = []
for n in [100, 200, 300]:
    m = make_model("rf", n_estimators=n)
    m.fit(X_train, y_train)
    p = m.predict(X_val)
    h2_rows.append({
        "n_estimators": n,
        "F1_val": f1_score(y_val, p, zero_division=0),
    })
print(pd.DataFrame(h2_rows).round(3).to_string(index=False))

# H3: с G1,G2 vs без G1,G2 (используем RF как базовую модель)
print("\n=== H3: с G1,G2 vs без G1,G2 ===")
numeric_no_g = [c for c in numeric_cols if c not in ["G1", "G2"]]
h3_rows = []
for label, num_cols in [("with_G1_G2", numeric_cols), ("without_G1_G2", numeric_no_g)]:
    m = make_model("rf", num_cols=num_cols, n_estimators=200)
    m.fit(X_train, y_train)
    p = m.predict(X_val)
    h3_rows.append({
        "features": label,
        "F1_val": f1_score(y_val, p, zero_division=0),
    })
print(pd.DataFrame(h3_rows).round(3).to_string(index=False))


# %% 6. Выбор лучшей модели на валидации и однократная финальная оценка
best_name = val_df.iloc[0]["Model"]
print(f"\nЛучшая модель на валидации: {best_name}")

final_model = clone(candidates[best_name]).fit(X_dev, y_dev)

# ОДНОКРАТНАЯ оценка на тесте
test_pred = final_model.predict(X_test)
test_prob = final_model.predict_proba(X_test)[:, 1] if hasattr(final_model, "predict_proba") else None

print("\n=== Финальная оценка на тесте ===")
print(classification_report(y_test, test_pred, zero_division=0))

if test_prob is not None:
    print(f"ROC-AUC: {roc_auc_score(y_test, test_prob):.4f}")
    print(f"PR-AUC : {average_precision_score(y_test, test_prob):.4f}")

cm = confusion_matrix(y_test, test_pred)
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(cm, display_labels=["Не сдал", "Сдал"]).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Confusion Matrix — {best_name}")
plt.tight_layout()
plt.savefig("reports/figures/final_confusion.png", dpi=120)
plt.show()


# %% 7. Анализ ошибок: 5+ сложных случаев
err_mask = y_test.to_numpy() != test_pred
errors = X_test.loc[err_mask].copy()
errors["true"] = y_test.loc[errors.index].values
errors["pred"] = test_pred[err_mask]

print(f"\nВсего ошибок на тесте: {err_mask.sum()} из {len(y_test)}")
print("FP (сказали сдал — реально не сдал):", ((errors['true']==0)&(errors['pred']==1)).sum())
print("FN (сказали не сдал — реально сдал):", ((errors['true']==1)&(errors['pred']==0)).sum())

# Покажем первые 5 ошибок с ключевыми признаками
key_cols = ["age", "studytime", "failures", "absences", "G1", "G2"]
print("\nПервые 5 ошибочных случаев:")
for i, (idx, row) in enumerate(errors.head(5).iterrows(), 1):
    print(f"\nСлучай {i} (индекс {idx}):")
    print(f"  Предсказано: {int(row['pred'])}, Ожидалось: {int(row['true'])}")
    print("  Признаки:", {c: row[c] for c in key_cols})


# %% 8. Объяснимость: permutation importance (на val) + SHAP
interpret_model = clone(candidates[best_name]).fit(X_train, y_train)

print("\n=== Permutation importance (валидация) ===")
perm = permutation_importance(
    interpret_model, X_val, y_val,
    n_repeats=5, random_state=SEED, scoring="f1"
)
imp_s = pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False)
print(imp_s.head(10).round(4).to_frame("mean_drop_F1"))

fig, ax = plt.subplots(figsize=(8, 5))
imp_s.head(10).sort_values().plot(kind="barh", ax=ax, color="steelblue")
ax.set_title("Permutation importance (валидация)")
plt.tight_layout()
plt.savefig("reports/figures/perm_importance.png", dpi=120)
plt.show()

# SHAP (если установлен и модель — дерево)
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP не установлен — пропускаем SHAP-анализ")

if SHAP_AVAILABLE:
    prep = final_model.named_steps["preprocessor"]
    clf = final_model.named_steps["model"]

    if hasattr(clf, "estimators_"):
        X_test_transformed = prep.transform(X_test)
        feature_names_t = prep.get_feature_names_out()
        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_test_transformed)

        # --- SHAP values для класса 1 ---
        if isinstance(shap_vals, list):
            sv1 = shap_vals[1]
        elif np.ndim(shap_vals) == 3:
            sv1 = shap_vals[:, :, 1]
        else:
            sv1 = shap_vals

        # --- expected_value: скаляр для класса 1 ---
        # В SHAP 0.20+ expected_value — np.ndarray, а не list
        ev = explainer.expected_value
        ev_arr = np.atleast_1d(np.asarray(ev, dtype=float))
        expected_scalar = float(ev_arr[1]) if ev_arr.shape[0] > 1 else float(ev_arr[0])

        # --- summary plot (не меняется, работал) ---
        fig = plt.figure()
        shap.summary_plot(sv1, X_test_transformed,
                          feature_names=feature_names_t, show=False)
        plt.title("SHAP summary (test)")
        plt.tight_layout()
        plt.savefig("reports/figures/shap_summary.png", dpi=120)
        plt.show()

        # --- force plot для первого объекта: пробуем новый API, затем fallback ---
        force_ok = False
        try:
            # SHAP 0.20+
            shap.plots.force(
                expected_scalar,
                sv1[0],
                features=X_test_transformed[0],
                feature_names=feature_names_t,
                matplotlib=True,
                show=False
            )
            force_ok = True
        except Exception as e_new:
            print(f"shap.plots.force не сработал: {e_new}")

        if not force_ok:
            try:
                # Старый API (до 0.20)
                shap.force_plot(
                    expected_scalar,
                    sv1[0],
                    X_test_transformed[0],
                    feature_names=feature_names_t,
                    matplotlib=True,
                    show=False
                )
                force_ok = True
            except Exception as e_old:
                print(f"shap.force_plot тоже не сработал: {e_old}")

        if force_ok:
            plt.tight_layout()
            plt.savefig("reports/figures/shap_force_first.png", dpi=120)
            plt.show()
    else:
        print("SHAP TreeExplainer не применим к этой модели")


# %% 9. Интерактивный интерфейс (ipywidgets)
# В PyCharm/скрипте — не отобразится, но код не упадёт.
def build_interface():
    try:
        import ipywidgets as widgets
        from IPython.display import display, clear_output
    except ImportError:
        print("ipywidgets не установлен — интерфейс недоступен в этом окружении")
        return

    numeric_ui = ["age", "studytime", "failures", "absences", "G1", "G2", "goout", "Medu"]
    categorical_ui = ["sex", "school"]

    inputs = {}
    for col in numeric_ui:
        inputs[col] = widgets.FloatText(
            value=float(X_train[col].median()),
            description=col + ":",
            style={"description_width": "150px"},
        )
    for col in categorical_ui:
        opts = sorted(X_train[col].dropna().unique().tolist())
        inputs[col] = widgets.Dropdown(
            options=opts, value=opts[0],
            description=col + ":",
            style={"description_width": "150px"},
        )

    btn = widgets.Button(description="Предсказать", button_style="success")
    reset = widgets.Button(description="Сбросить", button_style="info")
    out = widgets.Output()

    def build_row():
        row = {}
        for col in numeric_ui:
            row[col] = float(inputs[col].value)
        for col in categorical_ui:
            row[col] = inputs[col].value
        for col in X.columns:
            if col not in row:
                if X_train[col].dtype.kind in "if":
                    row[col] = float(X_train[col].median())
                else:
                    row[col] = X_train[col].mode()[0]
        return pd.DataFrame([row])[X.columns]

    def on_predict(_):
        with out:
            clear_output(wait=True)
            try:
                df_row = build_row()
                proba = final_model.predict_proba(df_row)[0, 1]
                pred = int(final_model.predict(df_row)[0])
                label = "Сдал" if pred == 1 else "Не сдал"
                print(f"Класс: {label} (pass={pred})")
                print(f"Вероятность сдачи: {proba:.3f}")

                # Топ-факторов: наиболее отличающиеся от среднего значения
                row_s = df_row.iloc[0]
                mean_s = X_train.mean(numeric_only=True)
                diffs = (row_s[mean_s.index] - mean_s).abs().sort_values(ascending=False)
                print("\nНаиболее отличающиеся от среднего признаки:")
                for col, _ in diffs.head(3).items():
                    print(f"  {col}: {row_s[col]:.2f} (среднее {mean_s[col]:.2f})")

                # SHAP для одного объекта (если доступен)
                if SHAP_AVAILABLE and hasattr(final_model.named_steps["model"], "estimators_"):
                    prep = final_model.named_steps["preprocessor"]
                    clf = final_model.named_steps["model"]
                    x_t = prep.transform(df_row)
                    explainer = shap.TreeExplainer(clf)
                    sv = explainer.shap_values(x_t)
                    sv = sv[1][0] if isinstance(sv, list) else sv[0]
                    fnames = prep.get_feature_names_out()
                    top = np.argsort(np.abs(sv))[::-1][:3]
                    print("\nSHAP-топ-3 признака:")
                    for i in top:
                        print(f"  {fnames[i]}: {sv[i]:+.3f}")
            except Exception as e:
                print(f"Ошибка ввода: {e}")

    def on_reset(_):
        for col in numeric_ui:
            inputs[col].value = float(X_train[col].median())
        for col in categorical_ui:
            inputs[col].value = inputs[col].options[0]

    btn.on_click(on_predict)
    reset.on_click(on_reset)
    display(widgets.VBox(list(inputs.values()) + [btn, reset, out]))

build_interface()


# %% 10. Проверка устойчивости: 10 сценариев
def base_row():
    row = {}
    for c in X.columns:
        if c in categorical_cols:
            row[c] = X_train[c].mode()[0]
        else:
            row[c] = float(X_train[c].median())
    return row

mean_row = {c: float(X_train[c].mean()) if c in numeric_cols else X_train[c].mode()[0]
            for c in X.columns}
zero_row = {c: 0.0 if c in numeric_cols else X_train[c].mode()[0] for c in X.columns}
max_row = {c: float(X_train[c].max()) if c in numeric_cols else X_train[c].mode()[0]
           for c in X.columns}
min_row = {c: float(X_train[c].min()) if c in numeric_cols else X_train[c].mode()[0]
           for c in X.columns}

scenarios = [
    ("обычный", "медианы", base_row()),
    ("обычный", "средние", mean_row),
    ("обычный", "нули (числовые)", zero_row),
    ("обычный", "максимумы", max_row),
    ("обычный", "минимумы", min_row),
    ("сложный", "экстремальные x2", {**base_row(),
                                   **{c: float(X_train[c].max()) * 2 for c in numeric_cols}}),
    ("сложный", "одно значение 1e6",
     {**base_row(), numeric_cols[0]: 1e6}),
    ("сложный", "NaN в одном признаке",
     {**base_row(), numeric_cols[0]: np.nan}),
    ("некорректный", "нечисловые значения", {**base_row(), numeric_cols[0]: "abc"}),
    ("некорректный", "отрицательные значения", {**base_row(),
                                             **{c: -1e9 for c in numeric_cols}}),
]

print("\n=== Проверка устойчивости: 10 сценариев ===")
test_rows = []
for kind, desc, row in scenarios:
    try:
        df_row = pd.DataFrame([row])[X.columns]
        pred = int(final_model.predict(df_row)[0])
        status = "OK"
        test_rows.append({"тип": kind, "описание": desc,
                          "результат": pred, "статус": status})
    except Exception as e:
        status = "обработана" if kind == "некорректный" else "FAIL"
        test_rows.append({"тип": kind, "описание": desc,
                          "результат": f"error: {type(e).__name__}",
                          "статус": status})

print(pd.DataFrame(test_rows).to_string(index=False))


# %% 11. Сохранение и загрузка
MODEL_PATH = "models/studentpass_model.joblib"
joblib.dump(final_model, MODEL_PATH)
restored = joblib.load(MODEL_PATH)

sample = X_test.head(5)
same = np.array_equal(restored.predict(sample), final_model.predict(sample))
print(f"\nМодель сохранена в {MODEL_PATH}")
print("Загрузка идентична:", same)
assert same, "Загруженная модель даёт другие предсказания!"


# %% 12. Самостоятельное исследование: смещение по подгруппам
print("\n=== Исследование: смещение по подгруппам ===")
sub_df = X_test.copy()
sub_df["true"] = y_test.values
sub_df["pred"] = test_pred

for col in ["sex", "school"]:
    print(f"\nПодгруппы по {col}:")
    for grp, part in sub_df.groupby(col):
        f1 = f1_score(part["true"], part["pred"], zero_division=0)
        n = len(part)
        print(f"  {col}={grp}: n={n}, F1={f1:.3f}")


# %% 13. Независимая проверка: порог по стоимости на валидации
# Бизнес-стоимость:
# - Пропущенный риск (actual fail, predicted pass) — дорого: 10
# - Ложная тревога (actual pass, predicted fail) — дёшево: 1
# При y=1 (pass): FP (actual 0, predicted 1) = пропущенный риск; FN (actual 1, predicted 0) = ложная тревога
COST_MISSED_RISK = 10  # FP in sklearn
COST_FALSE_ALARM = 1   # FN in sklearn

print("\n=== Подбор порога по бизнес-стоимости (на валидации) ===")
y_val_prob = final_model.predict_proba(X_val)[:, 1]
best_t, best_cost = 0.5, float("inf")

for t in np.arange(0.05, 0.95, 0.05):
    pred = (y_val_prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()
    c = fp * COST_MISSED_RISK + fn * COST_FALSE_ALARM
    if c < best_cost:
        best_cost, best_t = c, t

print(f"Лучший порог на val: {best_t:.2f} (стоимость={best_cost})")

# Однократная проверка на тесте
test_pred_cost = (test_prob >= best_t).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, test_pred_cost).ravel()
test_cost = fp * COST_MISSED_RISK + fn * COST_FALSE_ALARM
print(f"Стоимость на тесте (порог {best_t:.2f}): {test_cost}")
print(f"F1 на тесте (порог {best_t:.2f}): {f1_score(y_test, test_pred_cost):.4f}")

# %% 14. Недостающие графики для отчёта
import numpy as np
import matplotlib.pyplot as plt
import joblib

final_model = joblib.load("models/studentpass_model.joblib")

# 1) Кривая «порог -> бизнес-стоимость» на тесте и валидации
COST_FP = 10   # пропущенный риск (сказали сдал, реально не сдал)
COST_FN = 1    # ложная тревога (сказали не сдал, реально сдал)

y_val_prob = final_model.predict_proba(X_val)[:, 1]
y_test_prob = final_model.predict_proba(X_test)[:, 1]

thresholds = np.arange(0.05, 0.96, 0.05)
cost_val, cost_test = [], []
for t in thresholds:
    pred_val = (y_val_prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, pred_val).ravel()
    cost_val.append(fp * COST_FP + fn * COST_FN)

    pred_test = (y_test_prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred_test).ravel()
    cost_test.append(fp * COST_FP + fn * COST_FN)

plt.figure(figsize=(8, 5))
plt.plot(thresholds, cost_val, marker="o", label="Валидация")
plt.plot(thresholds, cost_test, marker="s", label="Тест")
plt.axvline(0.5, color="k", linestyle="--", label="Порог 0.5")
plt.xlabel("Порог вероятности")
plt.ylabel("Бизнес-стоимость")
plt.title("Зависимость бизнес-стоимости от порога")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("reports/figures/threshold_cost_curve.png", dpi=120)
plt.show()

# 2) Второй SHAP force plot (для второго объекта теста)
import shap
prep = final_model.named_steps["preprocessor"]
clf = final_model.named_steps["model"]
X_test_transformed = prep.transform(X_test)
feature_names_t = prep.get_feature_names_out()

explainer = shap.TreeExplainer(clf)
shap_vals = explainer.shap_values(X_test_transformed)
sv1 = shap_vals[1] if isinstance(shap_vals, list) else shap_vals

ev = explainer.expected_value
ev_arr = np.atleast_1d(np.asarray(ev, dtype=float))
expected_scalar = float(ev_arr[1]) if ev_arr.shape[0] > 1 else float(ev_arr[0])

fig = plt.figure()
shap.plots.force(
    expected_scalar, sv1[1],
    features=X_test_transformed[1],
    feature_names=feature_names_t,
    matplotlib=True, show=False
)
plt.tight_layout()
plt.savefig("reports/figures/shap_force_second.png", dpi=120)
plt.show()

print("\n=== Готово ===")