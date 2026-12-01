import unittest

from baseline.evaluation import evaluate, scores


class EvaluationTests(unittest.TestCase):
    def test_scores_handle_regular_and_zero_denominator_cases(self):
        self.assertEqual(scores(2, 1, 1), {"precision": 2 / 3, "recall": 2 / 3, "f1": 2 / 3})
        self.assertEqual(scores(0, 0, 0), {"precision": 0.0, "recall": 0.0, "f1": 0.0})

    def test_evaluate_computes_micro_and_category_metrics(self):
        result = evaluate([
            {"text": "I am alone, but love makes me smile.", "gold": [
                {"category": "theme", "label": "loneliness"},
                {"category": "theme", "label": "love"},
                {"category": "emotion", "label": "joy"},
                {"category": "emotion", "label": "fear"},
            ]},
            {"text": "Grief filled the room.", "gold": [
                {"category": "emotion", "label": "sadness"},
            ]},
        ])

        self.assertEqual(result["examples"], 2)
        self.assertEqual(result["micro"]["precision"], 1.0)
        self.assertEqual(result["micro"]["recall"], 0.8)
        self.assertAlmostEqual(result["micro"]["f1"], 8 / 9)
        self.assertEqual(result["by_category"]["theme"], {"precision": 1.0, "recall": 1.0, "f1": 1.0})
        self.assertEqual(result["by_category"]["emotion"]["precision"], 1.0)
        self.assertAlmostEqual(result["by_category"]["emotion"]["recall"], 2 / 3)
        self.assertAlmostEqual(result["by_category"]["emotion"]["f1"], 0.8)

    def test_empty_evaluation_has_zero_scores(self):
        self.assertEqual(evaluate([]), {
            "examples": 0,
            "micro": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
            "by_category": {},
        })


if __name__ == "__main__":
    unittest.main()
