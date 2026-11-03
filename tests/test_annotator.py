import unittest

from baseline.annotator import annotate


class AnnotatorTests(unittest.TestCase):
    def test_finds_case_insensitive_phrases_with_exact_offsets(self):
        text = "Alone, she remembered the end of life."

        result = annotate(text)

        self.assertEqual(result["text"], text)
        annotations = result["annotations"]
        self.assertEqual(
            [(item["category"], item["label"], item["evidence"]) for item in annotations],
            [("theme", "loneliness", "Alone"), ("theme", "death", "end of life")],
        )
        for item in annotations:
            self.assertEqual(text[item["start"]:item["end"]], item["evidence"])

    def test_does_not_match_keyword_inside_a_longer_word(self):
        result = annotate("The lover walked alone in the loveliness of the valley.")

        labels = [item["label"] for item in result["annotations"]]
        self.assertEqual(labels, ["loneliness"])

    def test_returns_no_annotations_for_empty_or_unmatched_text(self):
        self.assertEqual(annotate("")["annotations"], [])
        self.assertEqual(annotate("A quiet winter afternoon.")["annotations"], [])


if __name__ == "__main__":
    unittest.main()
