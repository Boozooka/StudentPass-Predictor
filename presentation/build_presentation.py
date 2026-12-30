"""
Сборка презентации StudentPass Predictor (ЛР18, итоговый проект).
Требуется: python-pptx, Pillow, matplotlib.
Запуск из корня проекта: python presentation/build_presentation.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# === Design tokens ===
NAVY = RGBColor(0x1A, 0x2E, 0x4A)
GRAY = RGBColor(0x4A, 0x4A, 0x4A)
LIGHT_GRAY = RGBColor(0xF2, 0xF2, 0xF2)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
RED = RGBColor(0xC6, 0x28, 0x28)
ORANGE = RGBColor(0xEF, 0x6C, 0x00)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT = "Arial"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
FIG = Path("reports/figures")


def set_font(run, size=20, bold=False, color=GRAY, italic=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color


def add_accent_line(slide, top=1.28, left=0.7, width=1.2, color=GREEN):
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(left), Inches(top), Inches(width), Inches(0.06),
    )
    line.fill.solid()
    line.fill.fore_color.rgb = color
    line.line.fill.background()


def add_title(slide, text):
    box = slide.shapes.add_textbox(Inches(0.7), Inches(0.35), Inches(11.93), Inches(0.9))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    set_font(run, size=32, bold=True, color=NAVY)
    add_accent_line(slide)


def add_slide_number(slide, n, total):
    box = slide.shapes.add_textbox(Inches(12.2), Inches(7.05), Inches(1.0), Inches(0.3))
    tf = box.text_frame
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    run = p.add_run()
    run.text = f"{n}/{total}"
    set_font(run, size=12, color=GRAY)


def add_bullets(slide, bullets, top=1.55, left=0.7, width=11.93, height=5.1,
                font_size=22, color=GRAY):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for item in bullets:
        if isinstance(item, tuple):
            level, text = item
        else:
            level, text = 0, item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = level
        run = p.add_run()
        run.text = ("• " if level == 0 else "– ") + text
        set_font(run, size=font_size - level * 2, color=color)
        p.space_after = Pt(10)
    return box


def add_image_fit(slide, img_path, left, top, max_w, max_h,
                  caption=None, caption_size=16):
    img_path = Path(img_path)
    if not img_path.exists():
        box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(max_w), Inches(max_h))
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = f"[НЕТ ФАЙЛА]\n{img_path}\nВставьте изображение вручную"
        set_font(run, size=18, color=RED, italic=True)
        return None
    with Image.open(img_path) as im:
        w, h = im.size
    ratio = w / h
    if w / max_w > h / max_h:
        final_w = max_w
        final_h = max_w / ratio
    else:
        final_h = max_h
        final_w = max_h * ratio
    pic_left = left + (max_w - final_w) / 2
    pic_top = top + (max_h - final_h) / 2
    slide.shapes.add_picture(
        str(img_path), Inches(pic_left), Inches(pic_top),
        Inches(final_w), Inches(final_h),
    )
    if caption:
        cap_top = top + final_h + 0.08
        cap = slide.shapes.add_textbox(
            Inches(left), Inches(cap_top), Inches(max_w), Inches(0.4),
        )
        tf = cap.text_frame
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = caption
        set_font(run, size=caption_size, color=GRAY, italic=True)
    return (final_w, final_h)


def add_table(slide, data, left, top, width, height, col_widths=None,
              font_size=18, header_bg=NAVY, header_fg=WHITE):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    table = shape.table
    if col_widths:
        total = sum(col_widths)
        for i, w in enumerate(col_widths):
            table.columns[i].width = Inches(width * w / total)
    for r, row in enumerate(data):
        for c, val in enumerate(row):
            cell = table.cell(r, c)
            cell.text = ""
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            run = p.add_run()
            run.text = str(val)
            if r == 0:
                set_font(run, size=font_size, bold=True, color=header_fg)
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_bg
            else:
                set_font(run, size=font_size, color=GRAY)
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE if r % 2 == 1 else LIGHT_GRAY
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
    return table


def make_classification_report_image():
    """Генерирует чистую картинку classification report (PNG)."""
    data = [
        ["Класс", "Precision", "Recall", "F1", "Support"],
        ["0 «не сдал»", "0.750", "0.923", "0.828", "26"],
        ["1 «сдал»", "0.957", "0.849", "0.900", "53"],
        ["macro avg", "0.854", "0.886", "0.864", "79"],
        ["weighted avg", "0.889", "0.873", "0.876", "79"],
    ]
    fig, ax = plt.subplots(figsize=(9, 3.0), dpi=200)
    ax.axis("off")
    table = ax.table(
        cellText=data, loc="center", cellLoc="center",
        colWidths=[0.24, 0.19, 0.19, 0.19, 0.19],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(14)
    table.scale(1, 1.9)
    for j in range(5):
        c = table[(0, j)]
        c.set_facecolor("#1A2E4A")
        c.set_text_props(color="white", fontweight="bold")
    for i in range(1, 5):
        for j in range(5):
            c = table[(i, j)]
            c.set_facecolor("#F2F2F2" if i % 2 == 1 else "#FFFFFF")
            c.set_text_props(color="#4A4A4A")
    plt.tight_layout()
    out = FIG / "classification_report.png"
    plt.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def build():
    FIG.mkdir(parents=True, exist_ok=True)
    make_classification_report_image()

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]
    total = 14

    prs.core_properties.title = "StudentPass Predictor — презентация"
    prs.core_properties.author = "Чепиго Михаил Евгеньевич"

    # ---------- 1. Title ----------
    slide = prs.slides.add_slide(blank)
    b = slide.shapes.add_textbox(Inches(0.8), Inches(1.4), Inches(11.7), Inches(1.2))
    p = b.text_frame.paragraphs[0]
    r = p.add_run(); r.text = "StudentPass Predictor"
    set_font(r, size=48, bold=True, color=NAVY)

    b2 = slide.shapes.add_textbox(Inches(0.8), Inches(2.7), Inches(11.7), Inches(0.9))
    p2 = b2.text_frame.paragraphs[0]
    r2 = p2.add_run()
    r2.text = "Прогнозирование риска несдачи итогового экзамена студентом"
    set_font(r2, size=24, color=GRAY)

    add_accent_line(slide, top=3.75, left=0.8, width=1.6)

    b3 = slide.shapes.add_textbox(Inches(0.8), Inches(4.1), Inches(11.7), Inches(2.5))
    tf3 = b3.text_frame
    tf3.word_wrap = True
    details = [
        ("Чепиго Михаил Евгеньевич · группа 16-502", 22, True, NAVY),
        ("КФУ · Институт ИИРСИ", 20, False, GRAY),
        ("Дисциплина «Введение в разработку интеллектуальных систем»", 20, False, GRAY),
        ("Руководитель: Седых В.В.", 20, False, GRAY),
        ("Казань, 2025", 20, False, GRAY),
    ]
    for i, (text, size, bold, color) in enumerate(details):
        p = tf3.paragraphs[0] if i == 0 else tf3.add_paragraph()
        r = p.add_run(); r.text = text
        set_font(r, size=size, bold=bold, color=color)
        p.space_after = Pt(6)

    slide.notes_slide.notes_text_frame.text = (
        "Добрый день. Тема проекта — StudentPass Predictor: система прогнозирования "
        "риска несдачи итогового экзамена студентом."
    )

    # ---------- 2. Problem and user ----------
    slide = prs.slides.add_slide(blank)
    add_title(slide, "32.9% студентов не сдают экзамен — модель находит их до экзамена")
    bullets = [
        "Проблема: позднее выявление группы риска → упущены консультации, растут отчисления",
        "Пользователь: преподаватель, тьютор, сотрудник учебного отдела",
        "Актуальность: по данным OECD (2023) 15–20% студентов не завершают программу в срок",
        "В датасете UCI Student Performance: 32.9% студентов не сдали итоговый экзамен (G3 < 10)",
        "Вход: 32 признака студента → Выход: класс, вероятность сдачи, топ-3 фактора",
    ]
    add_bullets(slide, bullets, font_size=22)
    slide.notes_slide.notes_text_frame.text = (
        "Проблема — позднее выявление риска. По OECD 15–20% не завершают программу в срок; "
        "в нашем датасете 32.9% не сдали экзамен."
    )
    add_slide_number(slide, 2, total)

    # ---------- 3. Goal and metrics ----------
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Цель — воспроизводимая система с F1 ≥ 0.85 и объяснением решений")
    bullets = [
        "Цель: разработать систему прогноза сдачи экзамена (G3 ≥ 10) с интерактивным интерфейсом и объяснимостью",
        "Метрики успеха:",
        (1, "F1 на тесте ≥ 0.85"),
        (1, "PR-AUC ≥ 0.90"),
        (1, "ROC-AUC ≥ 0.90"),
        (1, "100% корректно обработанных некорректных вводов"),
        "Методология: train / val / test = 60 / 20 / 20 со стратификацией; тест — только для финальной оценки",
    ]
    add_bullets(slide, bullets, font_size=22)
    slide.notes_slide.notes_text_frame.text = (
        "Цель — воспроизводимая система с интерфейсом и объяснимостью. Метрики успеха: "
        "F1 ≥ 0.85, PR-AUC ≥ 0.90, ROC-AUC ≥ 0.90, 100% корректных обработок ввода."
    )
    add_slide_number(slide, 3, total)

    # ---------- 4. Data ----------
    slide = prs.slides.add_slide(blank)
    add_title(slide, "UCI: 395 студентов, дисбаланс 67.1 / 32.9 — нужны F1 и PR-AUC")
    bullets = [
        "Источник: UCI, Cortez & Silva (2008), лицензия CC BY 4.0",
        "395 × 32 признака (15 числовых + 17 категориальных); без пропусков и дубликатов",
        "Целевая: pass = (G3 ≥ 10), баланс 67.1% / 32.9%",
    ]
    add_bullets(slide, bullets, top=1.5, height=2.4, font_size=20)
    add_image_fit(
        slide, FIG / "eda_balance.png",
        left=3.5, top=3.9, max_w=6.3, max_h=3.3,
        caption="Рис. 1 — Баланс классов pass",
    )
    slide.notes_slide.notes_text_frame.text = (
        "Источник — UCI Student Performance, 395 студентов, 32 признака. "
        "Дисбаланс 67.1% / 32.9%, поэтому accuracy неинформативна."
    )
    add_slide_number(slide, 4, total)

    # ---------- 5. Preprocessing ----------
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Пайплайн без утечек: 60/20/20, всё обучение внутри Pipeline")
    bullets = [
        "Разбиение: train / val / test = 237 / 79 / 79, стратификация, SEED=42, проверки непересечения индексов",
        "ColumnTransformer:",
        (1, "числовые: медианная импутация → StandardScaler"),
        (1, "категориальные: модовая импутация → OneHotEncoder(handle_unknown='ignore')"),
        "Всё внутри Pipeline → fit только на train, тест используется один раз",
        "Подводный камень: G1/G2 — «почти утечка» (r ≈ 0.8–0.9 с G3)",
    ]
    add_bullets(slide, bullets, font_size=21)
    slide.notes_slide.notes_text_frame.text = (
        "Разбили 60/20/20 со стратификацией. Все обучаемые преобразования — внутри Pipeline "
        "и только на train. G1/G2 — почти утечка; проверяем без них в H3."
    )
    add_slide_number(slide, 5, total)

    # ---------- 6. Models comparison ----------
    slide = prs.slides.add_slide(blank)
    add_title(slide, "RandomForest выигрывает по F1, PR-AUC и стоимости ошибок")
    data = [
        ["Модель", "F1", "PR-AUC", "ROC-AUC", "Стоимость"],
        ["Dummy", "0.803", "0.671", "0.500", "≈ 260"],
        ["LogReg", "0.919", "0.987", "0.973", "≈ 72"],
        ["GradientBoosting", "0.945", "0.986", "0.972", "≈ 51"],
        ["RandomForest", "0.963", "0.993", "0.987", "≈ 31"],
    ]
    add_table(slide, data, left=1.4, top=1.7, width=10.5, height=3.4,
              col_widths=[3.0, 1.4, 1.5, 1.6, 2.2], font_size=18)
    b = slide.shapes.add_textbox(Inches(0.7), Inches(5.4), Inches(11.9), Inches(1.4))
    tf = b.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = ("Выбор: RandomForest — лучший F1 (0.963) и минимальная стоимость (≈ 31) "
              "на валидации. Стоимость = 10·FP + 1·FN; FP — пропущенный риск, FN — ложная тревога.")
    set_font(r, size=18, color=GRAY)
    slide.notes_slide.notes_text_frame.text = (
        "Сравнивали 4 модели на валидации. RandomForest дал F1 0.963, PR-AUC 0.993, "
        "ROC-AUC 0.987 и стоимость ≈ 31. Baseline Dummy — 0.803 и стоимость ≈ 260."
    )
    add_slide_number(slide, 6, total)

    # ---------- 7. Experiments ----------
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Без G1/G2 F1 падает до 0.786 — прошлые оценки критичны")
    data = [
        ["Гипотеза", "Изменение", "F1 до", "F1 после", "Вывод"],
        ["H1", "max_depth: None → 3", "0.963", "0.938", "Недообучение"],
        ["H2", "n_estimators: 100 → 300", "0.963", "0.972", "В пределах шума"],
        ["H3", "Убрать G1, G2", "0.963", "0.786", "G1/G2 критичны"],
    ]
    add_table(slide, data, left=1.2, top=1.7, width=11.0, height=2.8,
              col_widths=[1.2, 3.2, 1.3, 1.4, 2.8], font_size=18)
    b = slide.shapes.add_textbox(Inches(0.7), Inches(4.9), Inches(11.9), Inches(1.5))
    tf = b.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; r = p.add_run()
    r.text = ("Все эксперименты — только на валидации, меняем один фактор за раз. "
              "Гипотезы сформулированы до запуска; тест не участвует в подборе.")
    set_font(r, size=18, color=GRAY)
    slide.notes_slide.notes_text_frame.text = (
        "Три однофакторных эксперимента на валидации. H1: глубина 3 ухудшает F1 до 0.938. "
        "H2: 100–300 деревьев — шум. H3: без G1/G2 F1 падает до 0.786."
    )
    add_slide_number(slide, 7, total)

    # ---------- 8. Final metrics ----------
    slide = prs.slides.add_slide(blank)
    add_title(slide, "На тесте — macro-F1 0.864 и ROC-AUC 0.936")
    add_image_fit(
        slide, FIG / "classification_report.png",
        left=0.7, top=1.6, max_w=6.2, max_h=3.4,
        caption="Рис. 2 — Classification report (тест, 79 объектов)",
    )
    add_image_fit(
        slide, FIG / "final_confusion.png",
        left=7.1, top=1.6, max_w=5.5, max_h=3.6,
        caption="Рис. 3 — Матрица ошибок (10 ошибок из 79)",
    )
    b = slide.shapes.add_textbox(Inches(0.7), Inches(5.6), Inches(11.9), Inches(1.2))
    tf = b.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; r = p.add_run()
    r.text = ("Accuracy 0.873 · macro-F1 0.864 · weighted-F1 0.876 · ROC-AUC 0.936 · PR-AUC 0.973. "
              "FP = 2 (пропущенный риск), FN = 8 (ложные тревоги). Порог 0.5 выбран априори.")
    set_font(r, size=18, color=GRAY)
    slide.notes_slide.notes_text_frame.text = (
        "На тесте macro-F1 0.864, ROC-AUC 0.936, PR-AUC 0.973. Ошибок 10 из 79: "
        "2 FP — пропущенный риск, 8 FN — ложные тревоги."
    )
    add_slide_number(slide, 8, total)

    # ---------- 9. Interpretation ----------
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Модель опирается на G1/G2; низкие оценки — главный фактор риска")
    add_image_fit(
        slide, FIG / "shap_summary.png",
        left=0.5, top=1.5, max_w=4.3, max_h=5.3,
        caption="Рис. 4 — SHAP summary (тест)",
    )
    add_image_fit(
        slide, FIG / "shap_force_first.png",
        left=5.1, top=1.5, max_w=7.7, max_h=2.2,
        caption="Рис. 5 — SHAP force plot, объект 1",
    )
    b = slide.shapes.add_textbox(Inches(5.1), Inches(4.4), Inches(7.7), Inches(2.4))
    tf = b.text_frame; tf.word_wrap = True
    lines = [
        ("base value 0.67 → f(x) 0.83 («сдал»)", 20, True, NAVY),
        ("Тянут вверх: G1 (0.94), G2 (0.33)", 20, False, GREEN),
        ("Тянут вниз: failures (0.89), guardian_other, Fjob_at_home", 20, False, RED),
        ("Permutation importance: G2 0.1688, G1 0.0379, failures 0.0146", 18, False, GRAY),
        ("SHAP и permutation — корреляция, не причинность", 18, True, ORANGE),
    ]
    for i, (text, size, bold, color) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = text
        set_font(r, size=size, bold=bold, color=color)
        p.space_after = Pt(6)
    slide.notes_slide.notes_text_frame.text = (
        "SHAP summary и force plot. Объект 1: base 0.67 → f(x) 0.83, класс «сдал». "
        "G1 и G2 тянут вверх, failures — вниз. Это корреляция, не причинность."
    )
    add_slide_number(slide, 9, total)

    # ---------- 10. Error analysis ----------
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Ошибки — пограничные G1/G2 (8–9) и неявка на экзамен")
    bullets = [
        "FP = 2 (сказали «сдал», реально «не сдал») — пропущенный риск:",
        (1, "пример: G1=11, G2=8, failures=0, G3=0 (неявка) — модель видит «норму», но итог 0"),
        "FN = 8 (сказали «не сдал», реально «сдал») — ложные тревоги:",
        (1, "G1=8, G2=8 → реально сдал; G1=8, G2=9 → реально сдал; G1=9, G2=9 → реально сдал"),
        "Вывод: модель «осторожная» — чаще относит к «не сдал»; FP опаснее, но их меньше",
        "Для снижения FN — out-of-fold порог; для FP — признаки неявки",
    ]
    add_bullets(slide, bullets, font_size=21)
    slide.notes_slide.notes_text_frame.text = (
        "10 ошибок: 2 FP и 8 FN. FP — пропущенный риск (неявка при приемлемых G1/G2). "
        "FN — пограничные 8–9. Модель осторожная."
    )
    add_slide_number(slide, 10, total)

    # ---------- 11. Demo ----------
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Интерфейс выдаёт класс, вероятность и топ-3 фактора за один клик")
    add_image_fit(
        slide, FIG / "interface_form.png",
        left=0.6, top=1.5, max_w=6.1, max_h=3.7,
        caption="Рис. 6 — Форма ввода",
    )
    add_image_fit(
        slide, FIG / "interface_result.png",
        left=6.8, top=1.5, max_w=6.0, max_h=3.7,
        caption="Рис. 7 — Результат предсказания",
    )
    b = slide.shapes.add_textbox(Inches(0.7), Inches(5.6), Inches(11.9), Inches(1.3))
    tf = b.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; r = p.add_run()
    r.text = ("10 тестовых сценариев: 5 обычных, 3 сложных (экстремальные, 1e6, NaN), "
              "2 некорректных (нечисловые, отрицательные). Все обработаны без падения. "
              "Colab: [вставьте ссылку]")
    set_font(r, size=18, color=GRAY)
    slide.notes_slide.notes_text_frame.text = (
        "Демонстрация интерфейса: форма ввода и результат. 10 сценариев: "
        "5 обычных, 3 сложных, 2 некорректных — все обработаны."
    )
    add_slide_number(slide, 11, total)

    # ---------- 12. Limitations ----------
    slide = prs.slides.add_slide(blank)
    add_title(slide, "G1/G2 — почти утечка; выборка 395 мала; нужен мониторинг дрейфа")
    bullets = [
        "Технические: G1/G2 — почти утечка; выборка 395 (val/test по 79); school=MS n=8",
        "Методологические: порог по стоимости переобучен на val — нужен out-of-fold",
        "Этические: ложные тревоги стигматизируют; ложные пропуски оставляют без поддержки",
        "Юридические: GDPR / право на объяснение; минимизация персональных данных",
        "Дрейф: правила сдачи и распределение меняются — нужен мониторинг и переобучение",
    ]
    add_bullets(slide, bullets, font_size=21)
    slide.notes_slide.notes_text_frame.text = (
        "Ограничения: G1/G2 — почти утечка, малая выборка, порог переобучен на val. "
        "Этика и GDPR. Возможен дрейф — нужен мониторинг."
    )
    add_slide_number(slide, 12, total)

    # ---------- 13. Conclusions ----------
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Система снижает стоимость ошибок с 260 до 28 условных единиц")
    bullets = [
        "Сравнены 4 модели; выбрана RandomForest: F1 0.963 (val), macro-F1 0.864 (test)",
        "3 контролируемых эксперимента: G1/G2 критичны; RF устойчив к глубине",
        "Интерфейс + 10 сценариев + joblib → воспроизводимость (SEED=42)",
        "Бизнес-ценность: стоимость ошибок (10·FP + 1·FN) снижена с ≈260 (Dummy) до ≈31 (RF) — экономия ≈89%",
        "В следующей версии: out-of-fold порог, больше данных по school=MS, калибровка вероятностей",
    ]
    add_bullets(slide, bullets, font_size=21)
    slide.notes_slide.notes_text_frame.text = (
        "Выводы: RandomForest — лучшая модель. Стоимость ошибок снижена с ≈260 до ≈31 — "
        "экономия ≈89%. В следующей версии: out-of-fold порог, больше данных по MS, калибровка."
    )
    add_slide_number(slide, 13, total)

    # ---------- 14. Final ----------
    slide = prs.slides.add_slide(blank)
    add_title(slide, "StudentPass Predictor — готов к использованию")
    b = slide.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(2.4))
    tf = b.text_frame; tf.word_wrap = True
    lines = [
        ("Система прогноза сдачи экзамена с интерфейсом и объяснимостью", 22, True, NAVY),
        ("F1 0.963 (val) · macro-F1 0.864 (test) · ROC-AUC 0.936", 20, False, GRAY),
        ("Стоимость ошибок снижена с ≈260 до ≈31 (≈89%)", 20, False, GREEN),
    ]
    for i, (text, size, bold, color) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = text
        set_font(r, size=size, bold=bold, color=color)
        p.space_after = Pt(8)

    b2 = slide.shapes.add_textbox(Inches(0.8), Inches(4.3), Inches(11.7), Inches(2.0))
    tf2 = b2.text_frame; tf2.word_wrap = True
    contacts = [
        ("Чепиго Михаил Евгеньевич · группа 16-502", 20, True, NAVY),
        ("КФУ · ИИРСИ · дисциплина «Введение в разработку интеллектуальных систем»", 18, False, GRAY),
        ("Руководитель: Седых В.В.", 18, False, GRAY),
        ("GitHub: [ссылка на репозиторий] · Email: karhu00@list.ru", 18, False, GRAY),
    ]
    for i, (text, size, bold, color) in enumerate(contacts):
        p = tf2.paragraphs[0] if i == 0 else tf2.add_paragraph()
        r = p.add_run(); r.text = text
        set_font(r, size=size, bold=bold, color=color)
        p.space_after = Pt(6)

    b3 = slide.shapes.add_textbox(Inches(0.8), Inches(6.4), Inches(11.7), Inches(0.6))
    p3 = b3.text_frame.paragraphs[0]
    r3 = p3.add_run(); r3.text = "Готов ответить на вопросы"
    set_font(r3, size=22, bold=True, color=GREEN)

    slide.notes_slide.notes_text_frame.text = (
        "Итог: система готова, метрики и стоимость ошибок показаны. "
        "Контакты и ссылка на репозиторий. Готов ответить на вопросы."
    )
    add_slide_number(slide, 14, total)

    out = Path("presentation/slides.pptx")
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))
    print(f"Сохранено: {out}")
    print(f"Всего слайдов: {total}")


if __name__ == "__main__":
    build()