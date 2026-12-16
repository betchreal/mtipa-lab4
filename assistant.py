import json
import os
import re
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from IPython.display import Markdown, display

load_dotenv()
MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
_client = None


def _get_client():
    global _client
    if _client is None:
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("Не знайдено GEMINI_API_KEY")
        _client = genai.Client(api_key=key)
    return _client


def call_llm(prompt, system=None, json_mode=True, temperature=0.2, retries=3):
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        response_mime_type="application/json" if json_mode else "text/plain",
    )
    for attempt in range(retries + 1):
        try:
            response = _get_client().models.generate_content(model=MODEL, contents=prompt, config=config)
            text = response.text or ""
            if not json_mode:
                return text
            parsed = json.loads(text)
            if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
                parsed = parsed[0]
            return parsed
        except errors.APIError as error:
            if error.code in (429, 500, 503) and attempt < retries:
                time.sleep(30 * (attempt + 1))
                continue
            raise
        except json.JSONDecodeError:
            if attempt < retries:
                continue
            raise


_NUMBER = re.compile(r"\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)*")
_DATE_DMY = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b")
_DATE_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})")


def _dates(text):
    found = {(int(y), int(m), int(d)) for d, m, y in _DATE_DMY.findall(text)}
    return found | {(int(y), int(m), int(d)) for y, m, d in _DATE_ISO.findall(text)}


def _candidates(token):
    s = token.replace(" ", "").replace("\u00a0", "")
    options = []
    if "," in s and "." in s:
        options.append(s.replace(",", "") if s.rfind(".") > s.rfind(",") else s.replace(".", "").replace(",", "."))
    elif "," in s:
        options += [s.replace(",", "."), s.replace(",", "")]
    elif s.count(".") > 1:
        options += [s.replace(".", "")]
    else:
        options += [s, s.replace(".", "")]
    result = []
    for option in options:
        try:
            decimals = len(option.split(".")[1]) if "." in option else 0
            result.append((float(option), decimals))
        except ValueError:
            pass
    return result


def _fact_numbers(obj, found=None):
    found = set() if found is None else found
    if isinstance(obj, dict):
        for key, value in obj.items():
            _fact_numbers(key, found)
            _fact_numbers(value, found)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _fact_numbers(item, found)
    elif isinstance(obj, (bool, np.bool_)):
        pass
    elif isinstance(obj, (int, float, np.integer, np.floating)):
        if not pd.isna(obj):
            found.add(abs(float(obj)))
    elif isinstance(obj, str):
        for token in _NUMBER.findall(obj):
            found.update(value for value, _ in _candidates(token))
    return found


def _keys(obj):
    if isinstance(obj, dict):
        return [str(k) for k in obj] + [k for v in obj.values() for k in _keys(v)]
    if isinstance(obj, (list, tuple)):
        return [k for v in obj for k in _keys(v)]
    return []


def _texts(obj):
    if isinstance(obj, dict):
        return " ".join(_texts(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return " ".join(_texts(v) for v in obj)
    return str(obj) if obj is not None else ""


def verify_numbers(answer, facts):
    text = _texts(answer)
    known = _fact_numbers(facts)
    known_dates = _dates(_texts(facts) + " " + " ".join(_keys(facts)))
    unverified = []
    for pattern in (_DATE_DMY, _DATE_ISO):
        for match in pattern.finditer(text):
            if not _dates(match.group()) <= known_dates:
                unverified.append(match.group())
        text = pattern.sub(" ", text)
    for match in _NUMBER.finditer(text):
        token = match.group()
        tail = text[match.end():match.end() + 6].lower()
        scales = [1.0]
        if tail.lstrip().startswith("%") or "відсот" in tail:
            scales.append(100.0)
        if re.match(r"\s?(тис|k\b)", tail):
            scales.append(1 / 1000)
        if re.match(r"\s?(млн|m\b)", tail):
            scales.append(1 / 1e6)
        options = _candidates(token)
        if all(value <= 10 and decimals == 0 for value, decimals in options):
            continue
        ok = any(abs(fact * scale - value) <= 0.5 * 10 ** -decimals + 1e-9
                 for value, decimals in options for fact in known for scale in scales)
        if not ok:
            unverified.append(token)
    return unverified


def show_check(answer, facts):
    unverified = verify_numbers(answer, facts)
    if unverified:
        display(Markdown(f"**Перевірка чисел:** не знайдено у вхідних даних: {', '.join(unverified)}"))
    else:
        display(Markdown("**Перевірка чисел:** усі числа у відповіді є у вхідних даних"))
    return unverified


EDA_SYSTEM = """Ти – досвідчений продуктовий аналітик. Отримуєш профіль таблиці, який уже порахував pandas.
Твоє завдання – інтерпретувати його для колеги-аналітика українською мовою.
Правила:
- використовуй лише числа з профілю й не рахуй нових; якщо потрібного числа немає, пиши без нього;
- кожна проблема якості даних має посилатися на конкретну колонку й число з профілю;
- не вигадуй змісту колонок, якого не видно з назв і значень.
Відповідай JSON такої структури:
{"overview": "2–3 речення: що це за дані та загальна якість",
 "quality_issues": [{"column": "...", "issue": "...", "evidence": "число з профілю", "action": "що зробити"}],
 "distributions": [{"column": "...", "insight": "що видно з розподілу"}],
 "next_steps": ["що перевірити далі"]}"""


def _is_identifier(name, series):
    return bool(re.search(r"(^|_)id$", name.lower())) or (pd.api.types.is_integer_dtype(series) and series.is_unique)


def _as_datetime(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    if series.dtype == object or pd.api.types.is_string_dtype(series):
        sample = series.dropna().astype(str).head(200)
        if len(sample) and sample.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.9:
            return pd.to_datetime(series, errors="coerce", format="ISO8601")
    return None


def profile(df):
    report = {"rows": int(len(df)), "columns": int(df.shape[1]), "duplicate_rows": int(df.duplicated().sum()),
              "outlier_rule": "1.5 IQR", "columns_info": []}
    for name in df.columns:
        s = df[name]
        info = {"column": name, "dtype": str(s.dtype), "missing": int(s.isna().sum()),
                "missing_pct": round(float(s.isna().mean()) * 100, 2), "unique": int(s.nunique())}
        dates = _as_datetime(s)
        if _is_identifier(name, s):
            info["role"] = "identifier"
        elif dates is not None:
            info["role"] = "datetime"
            info["min"], info["max"] = str(dates.min()), str(dates.max())
            info["by_year"] = {str(k): int(v) for k, v in dates.dt.year.value_counts().sort_index().items()}
        elif pd.api.types.is_numeric_dtype(s) and s.nunique() > 5:
            q = s.quantile([0, 0.25, 0.5, 0.75, 1.0])
            iqr = q[0.75] - q[0.25]
            outliers = int(((s < q[0.25] - 1.5 * iqr) | (s > q[0.75] + 1.5 * iqr)).sum())
            info.update({"role": "numeric", "min": round(float(q[0]), 2), "q1": round(float(q[0.25]), 2),
                         "median": round(float(q[0.5]), 2), "q3": round(float(q[0.75]), 2),
                         "max": round(float(q[1.0]), 2), "mean": round(float(s.mean()), 2),
                         "zeros_pct": round(float((s == 0).mean()) * 100, 2),
                         "outliers_iqr": outliers, "outliers_pct": round(outliers / len(s) * 100, 2)})
        else:
            counts = s.value_counts(dropna=True)
            info["role"] = "categorical"
            info["top_values"] = {str(k): {"count": int(v), "pct": round(v / len(s) * 100, 2)}
                                  for k, v in counts.head(5).items()}
        report["columns_info"].append(info)
    return report


def plot_distributions(df, columns):
    fig, axes = plt.subplots(1, len(columns), figsize=(4 * len(columns), 3))
    for ax, name in zip(np.atleast_1d(axes), columns):
        ax.hist(df[name].dropna(), bins=40, color="#4E79A7")
        ax.set_yscale("log")
        ax.set_title(name)
    fig.tight_layout()
    plt.show()


def auto_eda(df, dataset_name="dataset", description=""):
    if df is None or df.empty:
        return None, {"overview": "Таблиця порожня – аналізувати нічого. Перевірте шлях до файлу або фільтри.",
                      "quality_issues": [], "distributions": [], "next_steps": []}
    facts = profile(df)
    prompt = (f"Датасет: {dataset_name}\n{description}\n\nПрофіль (JSON, порахований pandas):\n"
              f"{json.dumps(facts, ensure_ascii=False)}")
    return facts, call_llm(prompt, system=EDA_SYSTEM)


def show_eda(report):
    lines = [f"**Огляд.** {report.get('overview', '')}", "", "**Проблеми якості даних**"]
    for item in report.get("quality_issues", []):
        lines.append(f"- `{item.get('column')}`: {item.get('issue')} ({item.get('evidence')}). "
                     f"Що робити: {item.get('action')}")
    lines += ["", "**Розподіли**"]
    lines += [f"- `{item.get('column')}`: {item.get('insight')}" for item in report.get("distributions", [])]
    lines += ["", "**Що перевірити далі**"] + [f"- {step}" for step in report.get("next_steps", [])]
    display(Markdown("\n".join(lines)))


NL2PANDAS_SYSTEM = """Ти пишеш код pandas, який відповідає на питання аналітика про DataFrame `df`.
Правила:
- доступні лише змінні df, pd, np; нічого не імпортуй, не читай і не записуй файли;
- не змінюй df на місці, працюй з копіями чи виразами;
- поклади фінальну відповідь у змінну `result` (DataFrame, Series або число);
- використовуй точні назви колонок і значень зі схеми;
- якщо на питання неможливо відповісти за цими колонками, поверни "code": null і поясни чому.
Відповідай JSON: {"code": "код pandas або null", "explanation": "1–2 речення українською: що робить код або чому відповіді немає"}"""

_FORBIDDEN = ("import ", "open(", "exec(", "eval(", "__", "os.", "sys.", "subprocess", "to_csv", "to_excel",
              "read_", "to_pickle", "globals(", "locals(")


def schema(df, examples=3):
    columns = []
    for name in df.columns:
        s = df[name]
        item = {"column": name, "dtype": str(s.dtype), "missing": int(s.isna().sum())}
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            item["examples"] = [str(v) for v in s.dropna().value_counts().head(6).index]
        elif pd.api.types.is_numeric_dtype(s):
            item["min"], item["max"] = float(s.min()), float(s.max())
        columns.append(item)
    sample = json.loads(df.head(examples).to_json(orient="records", force_ascii=False, date_format="iso"))
    return {"rows": int(len(df)), "columns": columns, "sample_rows": sample}


def _clean_code(code):
    if not code or str(code).strip().lower() in ("null", "none"):
        return None
    code = re.sub(r"^```(?:python)?\s*|\s*```$", "", str(code).strip())
    return code.strip() or None


def _run(code, df):
    if any(token in code for token in _FORBIDDEN):
        raise ValueError("код містить заборонену операцію")
    namespace = {"df": df.copy(), "pd": pd, "np": np}
    exec(code, namespace)
    if "result" not in namespace:
        raise ValueError("код не створив змінну result")
    return namespace["result"]


def ask(df, question):
    base = (f"Схема df (JSON):\n{json.dumps(schema(df), ensure_ascii=False, default=str)}\n\n"
            f"Питання аналітика: {question}")
    answer = call_llm(base, system=NL2PANDAS_SYSTEM, temperature=0)
    attempts = [answer]
    result, error = None, None
    for attempt in range(2):
        code = _clean_code(answer.get("code"))
        if not code:
            break
        try:
            result, error = _run(code, df), None
            break
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if attempt == 0:
                answer = call_llm(f"{base}\n\nТвій попередній код:\n{code}\nвпав з помилкою: {error}\nВиправ код.",
                                  system=NL2PANDAS_SYSTEM, temperature=0)
                attempts.append(answer)
    return {"question": question, "code": _clean_code(answer.get("code")), "explanation": answer.get("explanation"),
            "result": result, "error": error, "attempts": len(attempts)}


def show_answer(answer):
    display(Markdown(f"**Питання:** {answer['question']}"))
    if answer["code"]:
        display(Markdown(f"```python\n{answer['code']}\n```"))
    display(Markdown(f"*{answer['explanation']}*"
                     + (f" (код виправлено з {answer['attempts']}-ї спроби)" if answer["attempts"] > 1 else "")))
    if answer["error"]:
        display(Markdown(f"Код не виконався: `{answer['error']}`"))
    elif answer["result"] is not None:
        result = answer["result"]
        if isinstance(result, (pd.DataFrame, pd.Series)) and len(result) == 0:
            display(Markdown("Результат порожній: у даних немає записів під цю умову."))
        else:
            display(result)


SUMMARY_SYSTEM = """Ти – продуктовий аналітик і пишеш короткий executive summary для стейкхолдера (продакт-менеджера чи CEO).
Отримуєш набір уже порахованих метрик і їхніх змін. Пиши українською, просто й по суті, без жаргону.
Правила:
- використовуй лише числа з наданих метрик, нічого не перераховуй і не округлюй по-своєму;
- не вигадуй причин як факт: причину формулюй як гіпотезу, яку треба перевірити;
- до 120 слів у сумі.
Відповідай JSON: {"headline": "одне речення – головне", "what_happened": "що змінилося, з цифрами",
"why_it_matters": "чому це важливо для бізнесу", "next_steps": ["конкретна дія 1", "конкретна дія 2"]}"""


def exec_summary(metrics, context=""):
    prompt = f"Контекст: {context}\n\nМетрики (JSON, пораховані pandas):\n{json.dumps(metrics, ensure_ascii=False)}"
    return call_llm(prompt, system=SUMMARY_SYSTEM)


def show_summary(summary):
    steps = "\n".join(f"- {step}" for step in summary.get("next_steps", []))
    display(Markdown(f"### {summary.get('headline', '')}\n\n**Що сталося.** {summary.get('what_happened', '')}\n\n"
                     f"**Чому це важливо.** {summary.get('why_it_matters', '')}\n\n**Що робити далі**\n{steps}"))


EDA_PROMPT_V1 = "Ось профіль таблиці. Напиши висновки про дані.\n\n{facts}"
NL2PANDAS_PROMPT_V1 = "Напиши код pandas для DataFrame df з колонками {columns}. Питання: {question}"
SUMMARY_PROMPT_V1 = "Ось метрики продукту за два тижні. Напиши executive summary для CEO.\n\n{metrics}"
