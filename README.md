# AI-асистент продуктового аналітика

Прототип асистента, який забирає на себе рутинну частину роботи продуктового аналітика: перший огляд нового датасету, відповіді на типові питання про дані та короткий підсумок метрик для стейкхолдера. Інструмент складається з функцій-помічників у модулі `assistant.py`, а `analyst_assistant.ipynb` показує їхню роботу на реальних даних мобільного застосунку.

Головний принцип – розподіл ролей. Усі числа рахує pandas, а мовна модель Gemini отримує вже пораховані факти й пише лише текст або код. Кожну текстову відповідь моделі перевіряє `verify_numbers`: вона знаходить у тексті всі числа й дати та позначає ті, яких немає у вхідних даних. Так видно галюцинації, якщо модель вигадала цифру.

## Функції

| Функція | Що робить |
|---|---|
| `auto_eda(df)` | Автоматичний EDA. pandas рахує профіль таблиці (типи, пропуски, статистики, топ-значення, розподіл дат за роками), модель пише висновки про якість даних і розподіли. `plot_distributions` будує гістограми. |
| `ask(df, question)` | Питання природною мовою → код pandas → результат. Модель бачить лише схему таблиці й три рядки, код виконується локально на всіх даних і завжди показується разом із результатом. Якщо код падає, модель отримує текст помилки й одну спробу виправити його. |
| `exec_summary(metrics)` | Executive summary. На вхід – уже пораховані метрики та їхні зміни, на вихід – короткий текст для продакта: що сталося, чому це важливо, що робити далі. |
| `verify_numbers(answer, facts)` | Перевірка чисел у відповіді моделі з урахуванням округлення, відсотків, «тис.» і дат. |

Усі запити до моделі використовують JSON mode, тому відповідь розбирається як структура, а не витягується з тексту.

## Технології

Python 3.10+, pandas, NumPy, Matplotlib, Jupyter, Google Gemini API (бібліотека `google-genai`), `python-dotenv`.

## Запуск

1. Встановіть залежності:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Отримайте безплатний ключ Gemini API: відкрийте Google AI Studio, натисніть **Get API key** → **Create API key**. Банківська картка не потрібна.
3. Скопіюйте `.env.example` у `.env` і вставте ключ у `GEMINI_API_KEY`. За замовчуванням використовується `gemini-flash-latest`, тобто остання Flash-модель.
4. Запустіть notebook і виконайте всі комірки (**Kernel → Restart & Run All**):
   ```bash
   jupyter notebook analyst_assistant.ipynb
   ```

### Запуск у Google Colab

1. Відкрийте [Google Colab](https://colab.research.google.com) → **File → Upload notebook** і виберіть `analyst_assistant.ipynb` з репозиторію.
2. Ліворуч відкрийте **Secrets** (значок ключа) → **Add new secret**: назва `GEMINI_API_KEY`, значення – ваш ключ, увімкніть **Notebook access**.
3. Додайте на початок notebook комірку, яка завантажує код і дані репозиторію та передає ключ:
   ```python
   !pip install -q google-genai python-dotenv
   !git clone -q https://github.com/betchreal/mtipa-lab4.git project
   %cd project
   import os
   from google.colab import userdata
   os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
   ```
   Замість клонування можна завантажити архів проєкту через панель **Files** і розпакувати його командою `!unzip -q <назва_архіву>.zip`, після чого перейти в розпаковану папку через `%cd`.
4. Виконайте всі комірки: **Runtime → Run all**.

## Використання

```python
import pandas as pd
from assistant import auto_eda, show_eda, ask, show_answer, exec_summary, show_summary, show_check

users = pd.read_csv("data/users.csv.gz")

facts, report = auto_eda(users, "Користувачі мобільного застосунку")
show_eda(report)
show_check(report, facts)          # чи всі числа з тексту є у профілі

show_answer(ask(users, "Покажи топ-10 країн за виручкою"))

summary = exec_summary({"revenue, $": {"минулий тиждень": 28357.43, "цей тиждень": 27008.75}})
show_summary(summary)
```

Результати роботи на реальних даних (звіт EDA, згенерований код і відповіді, executive summary, крайові випадки та порівняння перших і фінальних версій промптів) збережено у виводах `analyst_assistant.ipynb`.

## Дані

- `data/users.csv.gz` – 202 382 користувачі мобільного застосунку, 12 колонок: дата реєстрації, стать, вік, платформа, країна, група A/B-тесту, кількість і тривалість сесій, кількість платежів і revenue за 05.04–11.05.2024.
- `data/daily_kpi.csv` – щоденні метрики продукту: нові користувачі, DAU, сесії, revenue, платежі, платники, середній чек.

Обидві таблиці зібрано з сирих CSV лабораторної №3 скриптом `prepare_data.py`.

## Структура

```
analyst_assistant.ipynb   демонстрація на реальних даних
assistant.py              функції асистента та промпти
prepare_data.py           підготовка даних із сирих CSV
data/                     дані для демонстрації
requirements.txt          залежності
.env.example              шаблон налаштувань (ключ і модель)
prompts.md                промпти та історія їх ітерацій
```
