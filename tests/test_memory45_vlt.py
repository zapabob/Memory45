import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
import memory45_vlt as vlt


class FixtureBackbone:
    meta = {"weights_sha256": "test-only"}

    def __init__(self, root):
        self.tok = self

    def encode(self, text, **_):
        return list(text.encode())

    def decode(self, ids, **_):
        return bytes(ids).decode()

    def feature(self, question, image, basis):
        return torch.tensor([float(question == "who?"), float(question != "who?")])


class RevisionTests(TestCase):
    def test_alias_addressing_rejects_unregistered_and_ambiguous_subjects(self):
        names = ("Mira", "仮番号", "Other")
        keys = {}
        for name in names:
            words = vlt.phrase_words(name)
            keys.setdefault(len(words), set()).add(vlt.phrase_id(words))
        self.assertEqual(vlt.addressed_alias("What was MIRA's code?", keys), "mira")
        self.assertEqual(vlt.addressed_alias("仮番号を教えて。", keys), "仮 番 号")
        self.assertIsNone(vlt.addressed_alias("What was Mirabel's code?", keys))
        self.assertIsNone(vlt.addressed_alias("Compare Mira and Other.", keys))

    def test_explicit_recall_phrase_is_bound_to_the_selected_answer(self):
        def required(text):
            words = vlt.phrase_words(text)
            return {len(words): {vlt.phrase_id(words)}}

        self.assertTrue(
            vlt.intent_allowed(
                "Which MEETING place for this badge?", required("meeting place for")
            )
        )
        self.assertFalse(
            vlt.intent_allowed(
                "Is the meeting place made of stone?", required("meeting place for")
            )
        )
        self.assertTrue(
            vlt.intent_allowed("この札の集合場所を教えて。", required("札の集合場所"))
        )
        self.assertFalse(
            vlt.intent_allowed("この札の材質は？", required("札の集合場所"))
        )

    def test_unrelated_image_cannot_open_memory_through_visual_similarity_alone(self):
        packing = torch.from_numpy(
            vlt.np.packbits(vlt.cue_bits("Who owns this badge?"))[None]
        )
        labels = torch.tensor([0])
        self.assertGreater(
            vlt.cue_support("Who owns this badge?", packing, labels, 0), 0.99
        )
        self.assertLess(
            vlt.cue_support("How many days are in a week?", packing, labels, 0), 0.3
        )
        self.assertEqual(vlt.cue_support("Who owns this badge?", packing, labels, 1), 0)
        request = vlt.chat_request(
            "test", "What is seven plus one?", {"answer": None}, "chat"
        )
        self.assertEqual(
            request["messages"],
            [{"role": "user", "content": "What is seven plus one?"}],
        )
        missing = vlt.chat_request(
            "test",
            "Where do we meet?",
            {"answer": None, "recall_requested": True},
            "chat",
        )
        self.assertIn("UNKNOWN", missing["messages"][0]["content"])
        known = vlt.chat_request(
            "test", "What is your name?", {"answer": "Neri"}, "chat"
        )
        self.assertIn("Neri", known["messages"][0]["content"])
        self.assertIn("What is your name?", known["messages"][0]["content"])

    def test_live_reader_rejects_old_revision_and_cap_failure_is_atomic(self):
        with (
            TemporaryDirectory() as td,
            patch.object(vlt, "load_backbone", FixtureBackbone),
        ):
            root = Path(td) / "deployment"
            root.mkdir()
            spec = Path(td) / "profile.json"
            uid = "1cc65a56-6337-4e72-a704-1331e8b12cb4"

            def revision(answer, previous):
                rows = [
                    {"question": "who?", "answer": answer},
                    {"question": "unknown?", "answer": None},
                ]
                spec.write_text(
                    json.dumps(dict(schema=vlt.SCHEMA, identity=uid, examples=rows))
                )
                return vlt.fit(root, spec, previous)["revision"]

            first = revision("Aster", None)
            old = vlt.Reader(root, uid, first)
            self.assertEqual(old.answer("who?")["answer"], "Aster")
            with patch.object(vlt.loop, "MAX_BYTES", vlt.total(root)):
                with self.assertRaisesRegex(ValueError, "exceed"):
                    revision("Mira", first)
            self.assertEqual(old.answer("who?")["answer"], "Aster")
            second = revision("Mira", first)
            with self.assertRaisesRegex(ValueError, "reopen"):
                old.answer("who?")
            current = vlt.Reader(root, uid, second)
            self.assertEqual(current.answer("who?")["answer"], "Mira")
            third = revision(None, second)
            with self.assertRaisesRegex(ValueError, "reopen"):
                current.answer("who?")
            self.assertIsNone(vlt.Reader(root, uid, third).answer("who?")["answer"])
            with self.assertRaisesRegex(ValueError, "identity"):
                vlt.Reader(root, "ba79438e-83b8-4263-b01a-3b80627ad4ae", third)
