import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import storage


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "test.sqlite3"
        self.database_patch = patch.object(storage, "DATABASE", self.database)
        self.database_patch.start()
        self.iterations_patch = patch.object(storage, "PBKDF2_ITERATIONS", 1_000)
        self.iterations_patch.start()
        storage.initialize_store()

    def tearDown(self):
        self.iterations_patch.stop()
        self.database_patch.stop()
        self.temp_dir.cleanup()

    def test_account_email_is_normalized_and_password_is_checked(self):
        user = storage.create_account(" Reader@Example.com ", "a-long-test-password")

        self.assertEqual(user["email"], "reader@example.com")
        self.assertEqual(storage.authenticate("READER@example.com", "a-long-test-password"), user)
        self.assertIsNone(storage.authenticate("reader@example.com", "wrong-password"))
        with self.assertRaisesRegex(ValueError, "already exists"):
            storage.create_account("reader@example.com", "another-long-password")

    def test_favorites_are_private_and_only_owner_can_update_or_delete(self):
        favorite_id = storage.add_favorite("alice", "Poem", "Author", ["love"], ["time is a thief"])
        storage.update_favorite("bob", favorite_id, "Changed", "Other", [], [])
        self.assertEqual(storage.get_favorites("bob"), [])
        self.assertEqual(storage.get_favorites("alice")[0]["title"], "Poem")

        storage.delete_favorite("bob", favorite_id)
        self.assertEqual(len(storage.get_favorites("alice")), 1)
        storage.delete_favorite("alice", favorite_id)
        self.assertEqual(storage.get_favorites("alice"), [])

    def test_feedback_is_personal_and_rejection_reason_is_in_learning_examples(self):
        suggestion = [{"category": "metaphor", "label": "time is a thief", "evidence": "time stole my youth"}]
        storage.log_suggestions("alice", "alice-analysis", suggestion, "model", True)
        storage.log_suggestions("bob", "bob-analysis", [
            {"category": "metaphor", "label": "time is a thief", "evidence": "another person's time"}
        ], "model", True)
        storage.record_feedback("alice-analysis", 0, "reject", "time is a thief", "This is literal, not figurative.")

        alice_examples = storage.build_examples_block("alice")
        bob_examples = storage.build_examples_block("bob")
        self.assertIn("This is literal, not figurative.", alice_examples)
        self.assertNotIn("another person's time", alice_examples)
        self.assertNotIn("This is literal, not figurative.", bob_examples)

    def test_undo_restores_pending_reward_and_logs_undo_event(self):
        storage.log_suggestions("alice", "analysis", [
            {"category": "theme", "label": "love", "evidence": "I love you"}
        ], "model", False)
        storage.record_feedback("analysis", 0, "reject", "love", "wrong reading")
        storage.restore_suggestion("analysis", 0, {"status": "pending", "label": "love"})

        with storage._connect() as db:
            suggestion = db.execute(
                "SELECT status, final_label, reason, reward FROM suggestions WHERE analysis_id='analysis'"
            ).fetchone()
            events = db.execute(
                "SELECT action FROM streamlit_feedback WHERE analysis_id='analysis' ORDER BY id"
            ).fetchall()
        self.assertEqual(tuple(suggestion), ("pending", None, "", 0.0))
        self.assertEqual([row["action"] for row in events], ["reject", "undo"])

    def test_label_reranking_uses_only_the_requested_users_history(self):
        for index in range(9):
            analysis_id = f"alice-{index}"
            storage.log_suggestions("alice", analysis_id, [
                {"category": "theme", "label": "loneliness", "evidence": "I am alone"}
            ], "model", True)
            storage.record_feedback(analysis_id, 0, "reject", "loneliness")

        suggestion = [{"category": "theme", "label": "loneliness", "confidence": 0.8}]
        self.assertEqual(storage.adjust_annotations("alice", [dict(suggestion[0])]), [])
        self.assertEqual(len(storage.adjust_annotations("bob", [dict(suggestion[0])])), 1)

    def test_gold_xml_import_captures_spans_and_replaces_same_document(self):
        first_xml = b'<corpus><document id="poem"><theme label="love">love</theme> remains.</document></corpus>'
        replacement_xml = b'<corpus><document id="poem"><emotion label="joy">joy</emotion> remains.</document></corpus>'

        self.assertEqual(storage.import_gold_xml(first_xml), 1)
        self.assertEqual(storage.import_gold_xml(replacement_xml), 1)
        _, recent = storage.get_gold_overview()
        self.assertEqual(len(recent), 1)
        self.assertEqual((recent[0]["category"], recent[0]["label"], recent[0]["span"]), ("emotion", "joy", "joy"))

    def test_invalid_gold_xml_raises_a_clear_value_error(self):
        with self.assertRaisesRegex(ValueError, "Invalid XML"):
            storage.import_gold_xml(b"<corpus>")


if __name__ == "__main__":
    unittest.main()
