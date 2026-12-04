import sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from morph_compare import norm, PYMORPHY_TO_UPOS, MYSTEM_TO_UPOS, evaluate

class Module04StarterTests(unittest.TestCase):
    def test_norm_yo(self):
        self.assertEqual(norm("Всё"),norm("Все"))
    def test_pymorphy_noun_mapping(self):
        self.assertEqual(PYMORPHY_TO_UPOS["NOUN"],"NOUN")
    def test_mystem_verb_mapping(self):
        self.assertEqual(MYSTEM_TO_UPOS["V"],"VERB")
    def test_unknown_mapping_not_silently_noun(self):
        self.assertNotIn("UNKNOWN",PYMORPHY_TO_UPOS)
    def test_duplicate_predictions_rejected(self):
        p={"case_id":"a","tool":"x","pred_lemma":"кот","pred_upos":"NOUN","raw_features":"","tool_error":""}
        g=[{"case_id":"a","gold_status":"FIXED","gold_lemma":"кот","gold_upos":"NOUN"}]
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            evaluate(g,[p,p])

    def test_incomplete_prediction_matrix_rejected(self):
        gold=[{"case_id":c,"gold_status":"FIXED","gold_lemma":"кот","gold_upos":"NOUN"} for c in ("a","b")]
        preds=[{"case_id":c,"tool":t,"pred_lemma":"кот","pred_upos":"NOUN","raw_features":"","tool_error":""}
               for c,t in (("a","mystem"),("a","spacy"),("b","mystem"))]
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            evaluate(gold,preds)

    def test_missing_prediction_case_rejected(self):
        g=[{"case_id":"a","gold_status":"FIXED","gold_lemma":"кот","gold_upos":"NOUN"}]
        with self.assertRaisesRegex(ValueError,"case_id"):
            evaluate(g,[])

    def test_tool_failure_never_counts_as_correct(self):
        gold=[{"case_id":"a","gold_status":"FIXED","gold_lemma":"кот","gold_upos":"NOUN"}]
        pred=[{"case_id":"a","tool":"spacy","pred_lemma":"кот","pred_upos":"NOUN","raw_features":"","tool_error":"RuntimeError"}]
        details,summary=evaluate(gold,pred)
        self.assertEqual(details[0]["error_type"],"TOOL_FAILURE")
        self.assertFalse(details[0]["lemma_ok"])
        self.assertFalse(details[0]["pos_ok"])
        self.assertEqual(summary[0]["joint_accuracy"],0)

    def test_unaligned_target_never_counts_as_correct(self):
        gold=[{"case_id":"a","gold_status":"FIXED","gold_lemma":"кот","gold_upos":"NOUN"}]
        pred=[{"case_id":"a","tool":"spacy","pred_lemma":"кот","pred_upos":"NOUN","raw_features":"TARGET_NOT_ALIGNED","tool_error":""}]
        details,summary=evaluate(gold,pred)
        self.assertEqual(details[0]["error_type"],"TOKENIZATION_ALIGNMENT")
        self.assertFalse(details[0]["joint_ok"])
        self.assertEqual(summary[0]["joint_accuracy"],0)

    def test_evaluate_excludes_needs_review(self):
        gold=[
            {"case_id":"a","gold_status":"FIXED","gold_lemma":"кот","gold_upos":"NOUN"},
            {"case_id":"b","gold_status":"NEEDS_REVIEW","gold_lemma":"идти","gold_upos":"VERB"},
        ]
        preds=[
            {"case_id":"a","tool":"x","pred_lemma":"кот","pred_upos":"NOUN","raw_features":"","tool_error":""},
            {"case_id":"b","tool":"x","pred_lemma":"ошибка","pred_upos":"NOUN","raw_features":"","tool_error":""},
        ]
        details,summary=evaluate(gold,preds)
        self.assertEqual(len(details),1)
        self.assertEqual(summary[0]["n_fixed"],1)

    def test_duplicate_gold_rejected(self):
        g=[{"case_id":"a","gold_status":"FIXED","gold_lemma":"кот","gold_upos":"NOUN"}]
        p=[{"case_id":"a","tool":"spacy","pred_lemma":"кот","pred_upos":"NOUN","raw_features":"","tool_error":""}]
        with self.assertRaisesRegex(ValueError,"Duplicate gold"):
            evaluate(g+g,p)
    def test_invalid_gold_upos_rejected(self):
        g=[{"case_id":"a","gold_status":"FIXED","gold_lemma":"кот","gold_upos":"INVALID"}]
        p=[{"case_id":"a","tool":"spacy","pred_lemma":"кот","pred_upos":"NOUN","raw_features":"","tool_error":""}]
        with self.assertRaisesRegex(ValueError,"Invalid fixed gold"):
            evaluate(g,p)
    def test_unknown_tool_rejected_in_strict_mode(self):
        g=[{"case_id":"a","gold_status":"FIXED","gold_lemma":"кот","gold_upos":"NOUN"}]
        p=[{"case_id":"a","tool":"madeup","pred_lemma":"кот","pred_upos":"NOUN","raw_features":"","tool_error":""}]
        with self.assertRaisesRegex(ValueError,"Unexpected prediction tool"):
            evaluate(g,p,allowed_tools={"pymorphy3","spacy","mystem"})

if __name__=="__main__":
    unittest.main()
