"""Refit a local VLT revision from explicitly selected, current Hakua beliefs."""

import argparse
import hashlib
from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
from uuid import UUID

from memory45_vlt import SCHEMA, check_revision, fit_profile


def snapshot(memory, bindings):
    uid = str(UUID(bindings["identity"]))
    selected = bindings["bindings"]
    ids = tuple(b["belief_id"] for b in selected)
    if not 1 <= len(ids) <= 128 or len(set(ids)) != len(ids):
        raise ValueError("select 1 to 128 distinct beliefs")
    state = memory.continuity(episode_beliefs=ids, limit=256)
    if state["truncated"] or state["identity_id"] != uid:
        raise ValueError("incomplete snapshot or different identity")
    live = {b["belief_id"]: b for b in state["entries"]}
    versions, rows = {}, []
    for item in selected:
        belief = item["belief_id"]
        kind = item["kind"]
        if kind not in {"portable_persona", "portable_episode"}:
            raise ValueError("unsupported memory kind")
        active = live.get(belief)
        if active is not None:
            if active["kind"] != kind:
                raise ValueError("binding kind changed")
            versions[belief] = active["version"]
            content = active["content"]
            try:
                record = json.loads(content)
            except ValueError:
                record = None
            multilingual = (
                isinstance(record, dict)
                and record.get("schema") == "memory45.dialogue.v1"
            )
        if not item["questions"]:
            raise ValueError("binding needs explicit questions")
        for cue in item["questions"]:
            answer = None
            if active is not None:
                answer = record["answers"][cue["language"]] if multilingual else content
            row = dict(question=cue["question"], image=cue.get("image"), answer=answer)
            if "persona_field" in cue:
                if kind != "portable_persona":
                    raise ValueError("an episode cannot set a persona field")
                row.update(persona_field=cue["persona_field"], language=cue["language"])
            if "recall_phrases" in cue:
                row["recall_phrases"] = cue["recall_phrases"]
            rows.append(row)
    for cue in bindings.get("neutral", []):
        rows.append(dict(question=cue["question"], image=cue.get("image"), answer=None))
    profile = dict(schema=SCHEMA, identity=uid, versions=versions, examples=rows)
    if "address_mode" in bindings:
        profile["address_mode"] = bindings["address_mode"]
    return profile


def refit(root, ledger, binding_path, previous=None, *, sleep=False):
    from hakua_memory.composite import CompositeMemory

    bindings = json.loads(binding_path.read_text("utf-8-sig"))
    uid = str(UUID(bindings["identity"]))
    db = ledger / "identities" / uid / "ebbinghaus.db"
    if (
        not db.is_file()
        or root.resolve().is_relative_to(ledger.resolve())
        or ledger.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("use a separate deployment and an existing identity")
    memory = CompositeMemory.for_identity(ledger, uid)
    try:
        current = snapshot(memory, bindings)
        sleep_report = None
        if sleep:
            check_revision(root, hashlib.sha256(uid.encode()).hexdigest(), previous)
            episodes = tuple(
                b["belief_id"]
                for b in bindings["bindings"]
                if b["kind"] == "portable_episode"
            )
            sleep_report = memory.ebbinghaus.sleep_portable_episodes(
                episode_beliefs=episodes
            )
            current = snapshot(memory, bindings)

        @contextmanager
        def guard():
            with closing(sqlite3.connect(db)) as lock, lock:
                lock.execute("BEGIN IMMEDIATE")
                if snapshot(memory, bindings) != current:
                    raise ValueError(
                        "Hakua changed during training; refit the latest revision"
                    )
                yield

        receipt = fit_profile(root, current, binding_path.parent, previous, guard)
        return dict(
            **receipt, current_beliefs=len(current["versions"]), sleep=sleep_report
        )
    finally:
        memory.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("bindings", type=Path)
    parser.add_argument("--previous-revision")
    parser.add_argument("--sleep", action="store_true")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    print(
        json.dumps(
            refit(
                args.root,
                args.ledger,
                args.bindings,
                args.previous_revision,
                sleep=args.sleep,
            )
        )
    )
