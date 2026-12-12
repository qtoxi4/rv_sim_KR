# rv_sim — моделювання випадкових величин із заданим законом розподілу

Курсова робота з дисципліни «Імітаційне моделювання управляючих систем», варіант 3.
Виконав: Жовмір Олександр, група ІС-32.

## Встановлення

```
pip install -r requirements.txt
```

Потрібен Python 3.10+.

## Запуск

```
python -m rv_sim list                                   # перелік законів і методів
python -m rv_sim generate --dist normal_bm -n 10000 --seed 1 --plot fig.png --csv sample.csv
python -m rv_sim generate --dist exponential --base randu
python -m rv_sim all --out results                      # повний прогін: верифікація, таблиці, графіки, ПФЕ 2^3, ANOVA
python -m pytest -q                                     # 30 модульних тестів верифікації
```

Ключі для `generate`: `--dist` (ключ закону з `list`), `-n` (обсяг вибірки), `--seed` (зерно),
`--base park_miller|randu` (базовий генератор), `--csv` (зберегти вибірку), `--plot` (зберегти гістограму).

## Структура

| Файл | Призначення |
|---|---|
| `rv_sim/base_generator.py` | генератор Лемера (Парка–Міллера, RANDU) з блочним «стрибком уперед» |
| `rv_sim/distributions.py` | методи: обернена функція, Бокса–Мюллера, полярний, ЦГТ-12, суперпозиція, Неймана, табличний, добутків, Бернуллі |
| `rv_sim/models.py` | реєстр законів із теоретичними F(x), f(x), M[X], D[X] |
| `rv_sim/stats_tests.py` | оцінки моментів, критерії χ² і Колмогорова |
| `rv_sim/experiment.py` | ПФЕ 2³ (Кохрен, Стьюдент, Фішер) і однофакторний ANOVA |
| `rv_sim/plots.py` | графіки |
| `tests/test_rv_sim.py` | модульні тести |
| `results/` | результати повного прогону (results.json, console.txt, рисунки) |
| `diagrams/` | вихідні тексти схем (Graphviz) для пояснювальної записки |
