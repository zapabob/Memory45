import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from memory45_vlt import (
    SCHEMA,
    Reader,
    chat_request,
    fit_profile,
    check_persona_identity,
)
from test_memory45_vlt import FixtureBackbone


class PersonaChatTests(TestCase):
    def test_denied_row_fails_before_reading_an_image_or_loading_weights(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            profile = {
                "schema": SCHEMA,
                "identity": str(uuid4()),
                "examples": [{"approved": False, "image": "missing.png"}],
            }
            with self.assertRaisesRegex(ValueError, "unapproved"):
                fit_profile(root, profile, root)

    def test_soul_and_retrieved_answer_have_separate_scopes(self):
        identity = str(uuid4())
        with TemporaryDirectory() as directory:
            config = Path(directory) / "identity.json"
            config.write_text(
                json.dumps({"identity": identity, "system_prompt": "Speak quietly."}),
                "utf8",
            )
            check_persona_identity(config, identity)
            with self.assertRaisesRegex(ValueError, "different identities"):
                check_persona_identity(config, str(uuid4()))
            persona = "Speak quietly."
        neutral = chat_request(
            "local", "What is 4+2?", {"answer": None}, "chat", persona=persona
        )
        self.assertEqual(
            neutral["messages"],
            [
                {"role": "system", "content": "Speak quietly."},
                {"role": "user", "content": "What is 4+2?"},
            ],
        )
        recall = chat_request(
            "local",
            "Where do we meet?",
            {"answer": "Oak room"},
            "chat",
            persona=persona,
        )
        self.assertIn("Speak quietly.", recall["messages"][0]["content"])
        self.assertIn("Oak room", json.dumps(recall))

    def test_live_persona_follows_correction_and_withdrawal(self):
        identity = str(uuid4())
        with (
            TemporaryDirectory() as directory,
            patch("memory45_vlt.load_backbone", side_effect=FixtureBackbone),
        ):
            root = Path(directory)
            name = dict(
                question="who?", answer="Sora", persona_field="name", language="en"
            )
            episode = dict(question="where?", answer="Oak room")
            spec = dict(schema=SCHEMA, identity=identity, examples=[name, episode])
            previous = None
            reader = None
            for answer in ("Sora", "Yuri", None):
                name["answer"] = answer
                rev = fit_profile(root, spec, root, previous)["revision"]
                if reader is not None:
                    with self.assertRaisesRegex(ValueError, "revision changed"):
                        reader.answer("who?")
                reader = Reader(root, identity, rev)
                body = chat_request(
                    "local",
                    "Hello",
                    {"answer": None},
                    "chat",
                    persona="\n".join(reader.persona),
                )
                system = [
                    m["content"] for m in body["messages"] if m["role"] == "system"
                ]
                self.assertEqual(system, [f"name (en): {answer}"] if answer else [])
                previous = rev
