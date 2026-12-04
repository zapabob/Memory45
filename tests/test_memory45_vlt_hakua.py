import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hakua_memory.composite import CompositeMemory
from memory45_vlt_hakua import refit, snapshot


class HakuaSnapshotTests(unittest.TestCase):
    def test_correction_retraction_and_edit_during_fit(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ledger = base / "ledger"
            uid = "baff9184-96b1-4641-886f-e6b999c5ebbc"
            m = CompositeMemory.for_identity(ledger, uid)
            try:
                old = m.remember(
                    "Aster", memory_type="portable_episode", session_id=uid
                )
                b = dict(
                    belief_id=old["belief_id"],
                    kind="portable_episode",
                    questions=[dict(language="en", question="Who?", image="blue.png")],
                )
                spec = dict(identity=uid, bindings=[b])
                source = base / "bindings.json"
                source.write_text(json.dumps(spec))
                self.assertEqual(snapshot(m, spec)["examples"][0]["answer"], "Aster")
                revised = m.ebbinghaus.revise_memory(
                    old["memory_id"], "Mira", session_id=uid, reason="corrected"
                )
                self.assertEqual(snapshot(m, spec)["examples"][0]["answer"], "Mira")

                def race(root, profile, images, previous, guard):
                    m.ebbinghaus.retract_memory(
                        revised["new_memory_id"], session_id=uid, reason="withdrawn"
                    )
                    with guard():
                        self.fail("stale result published")

                with patch("memory45_vlt_hakua.fit_profile", side_effect=race):
                    with self.assertRaisesRegex(ValueError, "changed during training"):
                        refit(base / "deployment", ledger, source)
                self.assertIsNone(snapshot(m, spec)["examples"][0]["answer"])
            finally:
                m.close()
