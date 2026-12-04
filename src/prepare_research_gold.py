import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CANDIDATES = ROOT / "data/derived/research_candidates.csv"
RAW = ROOT / "data/raw/research_effective_lr2.csv"
OUT = ROOT / "data/student/research_morphology.csv"

FIELDS = [
    "occurrence_id", "record_id", "source_id",
    "document_id", "sentence", "target",
    "target_occurrence", "gold_lemma", "gold_upos",
    "gold_status", "gold_rationale", "primary_tool",
    "selection_reason", "selection_rule",
    "sampling_rationale", "gold_include",
    "tool_include", "impact_rationale"
]

REASONS = [
    "Творительный падеж множественного числа.",
    "Существительное после предлога в.",
    "Название сетевого сервера; нарушено падежное оформление.",
    "Дательный падеж после предлога по.",
    "Название интернет-ресурса в перечислении.",
    "Родительный падеж множественного числа.",
    "Существительное после определения ближайший.",
    "Термин в позиции подлежащего.",
    "Подлежащее при глаголе меняет.",
    "Дательный падеж после предлога к.",
    "Подлежащее при глаголе формирует.",
    "Название сетевого адреса.",
    "Родительный падеж после предлога кроме.",
    "Родительный падеж после слова передачи.",
    "Родительный падеж множественного числа.",
    "Существительное в названии статьи.",
    "Существительное множественного числа.",
    "Название объектов передачи данных.",
    "Согласование с прилагательным локальные.",
    "Родительный падеж множественного числа.",
    "Родительный падеж после слова пару.",
    "Название адреса целевого сервера.",
    "Родительный падеж после слова быстродействия.",
    "Существительное в конструкции есть IP-адрес.",
    "Дополнение при глаголе связывают.",
    "Дополнение при глаголе запрашиваем."
]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


candidates = read_csv(CANDIDATES)
docs = read_csv(RAW)

assert len(candidates) == 26

if OUT.exists() and read_csv(OUT):
    raise ValueError("Research GOLD already contains rows")

rows = []

for i, row in enumerate(candidates):
    lemma = row["reference_lemma"]

    rows.append({
        "occurrence_id": row["occurrence_id"],
        "record_id": row["record_id"],
        "source_id": row["source_id"],
        "document_id": row["document_id"],
        "sentence": row["sentence"],
        "target": row["target"],
        "target_occurrence": row["target_occurrence"],
        "gold_lemma": lemma,
        "gold_upos": "NOUN",
        "gold_status": "FIXED",
        "gold_rationale": REASONS[i],
        "primary_tool": "pymorphy3",
        "selection_reason": "Целевой кандидат ЛР3",
        "selection_rule": f"LEMMA_UPOS_EQ:{lemma}|NOUN",
        "sampling_rationale": "Все 26 кандидатов ЛР3",
        "gold_include": "YES",
        "tool_include": "",
        "impact_rationale": ""
    })


controls = [
    ("mdn-http", "веб-сайтов", "веб-сайт", "веб-страница"),
    ("mdn-url", "URL-адрес", "URL-адрес", "IP-адрес"),
    ("doka-url", "веб-сайт", "веб-сайт", "веб-страница"),
    ("doka-html", "XHTML-документов", "XHTML-документ",
     "веб-страница")
]

for key, target, lemma, expected in controls:
    doc = next(d for d in docs if d["record_key"] == key)
    text = doc["text"]

    pattern = r"(?<!\w)" + re.escape(target) + r"(?!\w)"
    match = re.search(pattern, text, re.IGNORECASE)

    if match is None:
        raise ValueError(f"Control not found: {target}")

    start = 0
    end = len(text)

    for b in re.finditer(r"(?<=[.!?])\s+|\n+", text):
        if b.end() <= match.start():
            start = b.end()
        elif b.start() >= match.end():
            end = b.start()
            break

    sentence = text[start:end]

    if text.count(sentence) != 1:
        sentence = text
        start = 0

    matches = list(re.finditer(
        pattern, sentence, re.IGNORECASE
    ))

    occurrence = next(
        i for i, m in enumerate(matches, 1)
        if m.start() == match.start() - start
    )

    rows.append({
        "occurrence_id": f"r{len(rows)+1:03d}",
        "record_id": doc["record_id"],
        "source_id": doc["source_id"],
        "document_id": doc["document_id"],
        "sentence": sentence,
        "target": match.group(),
        "target_occurrence": occurrence,
        "gold_lemma": lemma,
        "gold_upos": "NOUN",
        "gold_status": "FIXED",
        "gold_rationale": "Существительное вне целевого списка.",
        "primary_tool": "pymorphy3",
        "selection_reason": "Контрастный пример",
        "selection_rule": f"LEMMA_UPOS_EQ:{expected}|NOUN",
        "sampling_rationale": "Первое вхождение контрольной формы",
        "gold_include": "NO",
        "tool_include": "",
        "impact_rationale": ""
    })

with OUT.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)

print("RESEARCH_ROWS:", len(rows))
print("GOLD_YES:", sum(r["gold_include"] == "YES" for r in rows))
print("GOLD_NO:", sum(r["gold_include"] == "NO" for r in rows))
print("GOLD_DRAFT_CREATED:", OUT)
