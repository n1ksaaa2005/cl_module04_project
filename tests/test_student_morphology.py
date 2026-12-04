
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from morph_compare import (
    norm,
    evaluate,
    spacy_analysis,
    mystem_analysis
)


class StudentMorphologyTests(unittest.TestCase):

    def check_error(self, lemma, upos):
        gold = [{
            "case_id": "test01",
            "gold_status": "FIXED",
            "gold_lemma": "сталь",
            "gold_upos": "NOUN"
        }]

        predictions = [{
            "case_id": "test01",
            "tool": "spacy",
            "pred_lemma": lemma,
            "pred_upos": upos,
            "raw_features": "",
            "tool_error": ""
        }]

        details, summary = evaluate(gold, predictions)
        return details[0]["error_type"]

    # Тест 1. Нормализация регистра и пробелов
    def test_normalization(self):
        self.assertEqual(norm("  СТАЛЬ  "), "сталь")

    # Тест 2. Ошибка только в лемме
    def test_lemma_error(self):
        self.assertEqual(
            self.check_error("сталька", "NOUN"),
            "LEMMA_ERROR"
        )

    # Тест 3. Ошибка только в части речи
    def test_pos_error(self):
        self.assertEqual(
            self.check_error("сталь", "VERB"),
            "POS_ERROR"
        )

    # Тест 4. Совместная ошибка
    def test_lemma_and_pos_error(self):
        self.assertEqual(
            self.check_error("стать", "VERB"),
            "LEMMA_AND_POS"
        )

    # Тест 5. Разделение дефисного слова в spaCy
    def test_spacy_hyphen_alignment(self):
        tokens = [
            SimpleNamespace(text="телеграм"),
            SimpleNamespace(text="-"),
            SimpleNamespace(text="ботик")
        ]

        result = spacy_analysis(
            lambda sentence: tokens,
            "Мы создали телеграм-ботик.",
            "телеграм-ботик"
        )

        self.assertEqual(
            result["raw"], "TARGET_NOT_ALIGNED"
        )
        self.assertEqual(result["upos"], "X")

    # Тест 6. Разделение дефисного слова в MyStem
    def test_mystem_hyphen_alignment(self):
        fake_mystem = SimpleNamespace(
            analyze=lambda sentence: [
                {"text": "телеграм",
                 "analysis": [{"lex": "телеграм", "gr": "S"}]},
                {"text": "-"},
                {"text": "ботик",
                 "analysis": [{"lex": "ботик", "gr": "S"}]}
            ]
        )

        result = mystem_analysis(
            fake_mystem,
            "Мы создали телеграм-ботик.",
            "телеграм-ботик"
        )

        self.assertEqual(
            result["raw"], "TARGET_NOT_ALIGNED"
        )
        self.assertEqual(result["lemma"], "")

    # Тест 7. Успешное сопоставление целого слова
    def test_spacy_exact_alignment(self):
        tokens = [
            SimpleNamespace(
                text="нейроответ",
                lemma_="нейроответ",
                pos_="NOUN",
                morph="Number=Sing"
            )
        ]

        result = spacy_analysis(
            lambda sentence: tokens,
            "Появился нейроответ.",
            "нейроответ"
        )

        self.assertEqual(result["lemma"], "нейроответ")
        self.assertEqual(result["upos"], "NOUN")


if __name__ == "__main__":
    unittest.main()
