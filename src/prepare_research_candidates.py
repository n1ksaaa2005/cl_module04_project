
import csv
import re
import sys
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LR3 = (
    Path.home() / "Desktop" / "lab3_self"
    / "cl_module03_project" / "src"
)

sys.path.insert(0, str(LR3))

from preprocess_lm import TOKEN_RE
from student_research import FORMS

RAW = ROOT / "data/raw/research_effective_lr2.csv"
OUT = ROOT / "data/derived/research_candidates.csv"

STEMS = {
    "чат-бот": "чат-бот",
    "it-специалист": "IT-специалист",
    "e-mail": "e-mail",
    "веб-страниц": "веб-страница",
    "веб-сервер": "веб-сервер",
    "веб-приложени": "веб-приложение",
    "ip-адрес": "IP-адрес",
    "http-запрос": "HTTP-запрос",
    "dns-сервер": "DNS-сервер"
}

before_sha = hashlib.sha256(RAW.read_bytes()).hexdigest()

with RAW.open(encoding="utf-8-sig", newline="") as f:
    docs = list(csv.DictReader(f))

rows = []

for doc in docs:
    text = doc["text"]

    # Границы контекстов без изменения исходного текста
    boundaries = list(
        re.finditer(r"(?<=[.!?])\s+|\n+", text)
    )

    for match in TOKEN_RE.finditer(text):
        target = match.group()

        if not FORMS.fullmatch(target):
            continue

        lemma = next(
            value for stem, value in STEMS.items()
            if target.casefold().startswith(stem)
        )

        start = 0
        end = len(text)

        for boundary in boundaries:
            if boundary.end() <= match.start():
                start = boundary.end()
            elif boundary.start() >= match.end():
                end = boundary.start()
                break

        sentence = text[start:end]

        # Расширяем контекст при неоднозначной привязке
        if text.count(sentence) != 1:
            start = 0
            sentence = text

        matches = list(re.finditer(
            r"(?<!\w)" + re.escape(target) + r"(?!\w)",
            sentence,
            flags=re.IGNORECASE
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
            "record_key": doc["record_key"],
            "sentence": sentence,
            "target": target,
            "target_occurrence": occurrence,
            "reference_lemma": lemma
        })

OUT.parent.mkdir(parents=True, exist_ok=True)

with OUT.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "occurrence_id",
            "record_id",
            "source_id",
            "document_id",
            "record_key",
            "sentence",
            "target",
            "target_occurrence",
            "reference_lemma"
        ]
    )
    writer.writeheader()
    writer.writerows(rows)

print("DOCUMENTS:", len(docs))
print("CANDIDATES:", len(rows))

for row in rows:
    print(
        row["occurrence_id"],
        row["record_key"],
        row["target"],
        "->",
        row["reference_lemma"]
    )

print("RAW_UNCHANGED:",
      hashlib.sha256(RAW.read_bytes()).hexdigest()
      == before_sha)

print("OUTPUT:", OUT)
