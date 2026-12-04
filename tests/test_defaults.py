import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
import memory45_defaults as defaults  # noqa: E402 - standalone runtime modules


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class DefaultsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.source = self.base / "editable"
        self.source.mkdir()
        for name in ("SOUL.md", "Memory.md"):
            shutil.copyfile(ROOT / name, self.source / name)
        self.dest = self.base / "character"

    def create(self, **kwargs):
        return defaults.bootstrap(self.dest, defaults_dir=self.source, **kwargs)

    def test_first_run_fields_editable_and_episodes_are_scoped(self):
        soul = self.source / "SOUL.md"
        soul.write_text(
            soul.read_text(encoding="utf-8").replace("Sora", "Mina"), encoding="utf-8"
        )
        self.dest = self.base / "local" / "personas" / "character"
        uid = self.create()
        self.assertEqual(UUID(uid).version, 4)
        identity = read_json(self.dest / "identity.json")
        self.assertEqual(identity["identity"], uid)
        self.assertIn("Mina", identity["system_prompt"])
        self.assertIn("そら", identity["system_prompt"])
        self.assertNotIn("indigo", identity["system_prompt"])
        self.assertNotIn("藍色", identity["system_prompt"])
        native = read_json(self.dest / "native-profile.json")
        lora = read_json(self.dest / "lora-profile.json")
        self.assertEqual(native["schema"], "memory45.compact-vlt.v2")
        self.assertEqual(lora["schema"], "memory45.approved-profile.v1")
        labels = [
            (r["persona_field"], r["language"])
            for r in native["examples"]
            if "persona_field" in r
        ]
        self.assertEqual(
            labels,
            [
                (key.lower(), lang)
                for key in defaults.PERSONA
                for lang in defaults.LANGUAGES
            ],
        )
        for row in native["examples"]:
            if "persona_field" in row:
                self.assertIn(row["answer"], identity["system_prompt"])
        self.assertEqual(
            [
                {k: v for k, v in row.items() if k != "persona_field"}
                for row in native["examples"]
            ],
            lora["examples"],
        )
        self.assertEqual({uid}, {native["identity"], lora["identity"]})
        rows = lora["examples"]
        self.assertTrue(all(row["approved"] is True for row in rows))
        self.assertEqual(
            {row["language"] for row in rows if row["answer"] is None}, {"en", "ja"}
        )
        self.assertIn("藍色でした。", [r["answer"] for r in rows])

    def test_restart_refuses_edited_or_deleted_files(self):
        uid = self.create()
        native = self.dest / "native-profile.json"
        native.write_text("corrected locally", encoding="utf-8")
        lora = self.dest / "lora-profile.json"
        lora.unlink()
        with self.assertRaises(FileExistsError):
            self.create()
        self.assertEqual(uid, read_json(self.dest / "identity.json")["identity"])
        self.assertEqual(native.read_text(encoding="utf-8"), "corrected locally")
        self.assertFalse(lora.exists())

    def test_empty_episodes_and_explicit_uuid(self):
        (self.source / "Memory.md").write_text("# Memory\n", encoding="utf-8")
        uid = "1cc65a56-6337-4e72-a704-1331e8b12cb4"
        self.assertEqual(self.create(identity=uid), uid)
        self.assertEqual(
            len(read_json(self.dest / "native-profile.json")["examples"]), 8
        )

    def test_bad_input_and_failed_seed_leave_no_identity(self):
        with patch.object(
            defaults, "seed_hakua", side_effect=RuntimeError("ledger failure")
        ):
            with self.assertRaisesRegex(RuntimeError, "ledger failure"):
                self.create(with_hakua=True)
        self.assertEqual(list(self.base.iterdir()), [self.source])
        episode = self.source / "Memory.md"
        episode.write_text("## New\n- en question: Test?\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "four bilingual fields"):
            self.create()
        self.assertFalse(self.dest.exists())

    def test_atomic_publish_preserves_an_empty_racing_destination(self):
        staging = self.base / "stage"
        staging.mkdir()
        (staging / "identity.json").touch()
        self.dest.mkdir()
        with self.assertRaises(OSError):
            defaults.publish_new(staging, self.dest)
        self.assertFalse(list(self.dest.iterdir()))

    @unittest.skipUnless(
        importlib.util.find_spec("hakua_memory"), "requires portable Hakua"
    )
    def test_hakua_correction_and_retraction_survive_restart(self):
        from hakua_memory.composite import CompositeMemory

        uid = self.create(with_hakua=True)
        bindings = read_json(self.dest / "bindings.json")
        self.assertEqual(bindings["identity"], uid)
        for binding in bindings["bindings"]:
            for cue in binding["questions"]:
                self.assertIn(cue["language"], defaults.LANGUAGES)
                self.assertEqual(
                    "persona_field" in cue, binding["kind"] == "portable_persona"
                )
        ids = tuple(
            b["belief_id"]
            for b in bindings["bindings"]
            if b["kind"] == "portable_episode"
        )
        ledger = self.dest / "hakua"
        memory = CompositeMemory.for_identity(ledger, uid)
        try:
            default_entries = memory.continuity()["entries"]
            self.assertTrue(
                all(e["kind"] == "portable_persona" for e in default_entries)
            )
            current = {
                e["belief_id"]: e
                for e in memory.continuity(episode_beliefs=ids)["entries"]
            }
            content = json.loads(current[ids[0]]["content"])
            self.assertEqual(content["answers"]["ja"], "藍色でした。")
            content["answers"] = {"ja": "緑色でした。", "en": "It was green."}
            memory.ebbinghaus.revise_memory(
                current[ids[0]]["memory_id"],
                json.dumps(content),
                session_id=uid,
                reason="corrected",
            )
            memory.ebbinghaus.retract_memory(
                current[ids[1]]["memory_id"], session_id=uid, reason="withdrawn"
            )
        finally:
            memory.close()
        with self.assertRaises(FileExistsError):
            self.create(with_hakua=True)
        memory = CompositeMemory.for_identity(ledger, uid)
        try:
            current = {
                e["belief_id"]: e
                for e in memory.continuity(episode_beliefs=ids)["entries"]
            }
            self.assertEqual(
                json.loads(current[ids[0]]["content"])["answers"]["ja"], "緑色でした。"
            )
            self.assertNotIn(ids[1], current)
            self.assertNotIn("indigo", json.dumps(bindings))
        finally:
            memory.close()

    @unittest.skipUnless(
        all(
            importlib.util.find_spec(name) for name in ("gguf", "torch", "PIL", "numpy")
        ),
        "requires stock writer dependencies",
    )
    def test_stock_writer_reads_bilingual_profile(self):
        uid = self.create()
        # Run from the stock writer's normal import directory.
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from pathlib import Path; from refit import profile; "
                "uid, rows = profile(Path(sys.argv[1])); "
                "assert any(row['answer'] is None for row in rows); print(uid)",
                str(self.dest / "lora-profile.json"),
            ],
            cwd=ROOT / "writer",
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), uid)


if __name__ == "__main__":
    unittest.main()
