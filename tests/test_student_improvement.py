
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from student_improvement import apply_fallback


class StudentImprovementTests(unittest.TestCase):

    def make_rows(self):
        return [
            {
                "case_id": "test01",
                "tool": "pymorphy3",
                "target": "телеграм-ботик",
                "pred_lemma": "телеграм-ботик",
                "pred_upos": "NOUN",
                "raw_features": "NOUN",
                "confidence": "1.0",
                "alternatives": "",
                "tool_error": ""
            },
            {
                "case_id": "test01",
                "tool": "spacy",
                "target": "телеграм-ботик",
                "pred_lemma": "",
                "pred_upos": "X",
                "raw_features": "TARGET_NOT_ALIGNED",
                "confidence": "",
                "alternatives": "",
                "tool_error": ""
            }
        ]

    # Тест 1. Успешный резервный разбор
    def test_fallback_success(self):
        rows = self.make_rows()
        improved, audit = apply_fallback(rows)

        self.assertEqual(len(audit), 1)
        self.assertEqual(
            improved[1]["pred_lemma"],
            "телеграм-ботик"
        )
        self.assertEqual(improved[1]["pred_upos"], "NOUN")
        self.assertEqual(improved[1]["fallback_used"], "YES")
        self.assertEqual(
            improved[1]["prediction_source"],
            "pymorphy3"
        )

        # Исходное предсказание не изменилось
        self.assertEqual(rows[1]["pred_upos"], "X")

    # Тест 2. Успешный исходный разбор не заменяется
    def test_successful_prediction_preserved(self):
        rows = self.make_rows()

        rows[1]["pred_lemma"] = "телеграм-ботик"
        rows[1]["pred_upos"] = "NOUN"
        rows[1]["raw_features"] = "Number=Sing"

        improved, audit = apply_fallback(rows)

        self.assertEqual(len(audit), 0)
        self.assertEqual(improved[1]["fallback_used"], "NO")
        self.assertEqual(
            improved[1]["prediction_source"], "spacy"
        )
        self.assertEqual(improved[1]["pred_upos"], "NOUN")

    # Тест 3. Не используем ошибочный резервный ответ
    def test_failed_backup_rejected(self):
        rows = self.make_rows()
        rows[0]["tool_error"] = "RuntimeError"

        improved, audit = apply_fallback(rows)

        self.assertEqual(len(audit), 0)
        self.assertEqual(improved[1]["fallback_used"], "NO")
        self.assertEqual(improved[1]["pred_upos"], "X")


if __name__ == "__main__":
    unittest.main()
