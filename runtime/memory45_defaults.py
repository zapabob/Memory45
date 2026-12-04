"""Create a new, offline identity from reviewed SOUL.md and Memory.md defaults."""

import argparse
from contextlib import closing
import ctypes
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4


DEFAULTS = Path(__file__).resolve().parents[1]
LANGUAGES = ("en", "ja")
PERSONA = ("Name", "Personality", "Tone")
FIELDS = {f"{lang} {field}" for lang in LANGUAGES for field in ("question", "answer")}
NEUTRAL = (
    ("en", "How do I fold a sheet of paper?"),
    ("ja", "紙を折る手順を教えてください。"),
)


def read_sections(directory, filename):
    path = directory / filename
    if not path.is_file() or path.resolve().parent != directory:
        raise ValueError(f"expected a local {filename} in the defaults directory")
    with path.open("rb") as stream:
        data = stream.read(262145)
    if len(data) > 262144:
        raise ValueError(f"{filename} exceeds 256 KiB")
    sections = {}
    fields = None
    for line_number, raw in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        line = raw.strip()
        where = f"{filename} line {line_number}"
        if line.startswith("## "):
            title = line[3:].strip()
            if not title or title in sections:
                raise ValueError(f"{where}: expected a distinct section title")
            fields = sections[title] = {}
        elif not line:
            continue
        elif fields is None:
            if line.startswith(("-", "##")):
                raise ValueError(f"{where}: expected a section heading before fields")
        else:
            match = re.fullmatch(r"- (en|ja) (question|answer):\s*(.+)", line)
            if not match:
                raise ValueError(f"{where}: expected a question or answer field")
            lang, field, value = match.groups()
            key = f"{lang} {field}"
            value = value.strip()
            limit = 256 if field == "answer" else 2048
            if (
                key in fields
                or not value
                or len(value) > limit
                or any(ord(char) < 32 for char in value)
                or any(marker in value for marker in ("<|", "<__media_"))
            ):
                raise ValueError(f"{where}: duplicate, oversized or invalid {key}")
            fields[key] = value
    for title, fields in sections.items():
        if fields.keys() != FIELDS:
            raise ValueError(f"{filename}, {title}: supply all four bilingual fields")
    return sections


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def seed_hakua(stage, uid, entries):
    from hakua_memory.composite import CompositeMemory

    bindings = []
    with closing(CompositeMemory.for_identity(stage / "hakua", uid)) as memory:
        for persona_field, fields in entries:
            kind = "portable_persona" if persona_field else "portable_episode"
            content = {
                "schema": "memory45.dialogue.v1",
                "answers": {lang: fields[f"{lang} answer"] for lang in LANGUAGES},
            }
            record = memory.remember(
                json.dumps(content, ensure_ascii=False),
                memory_type=kind,
                session_id=uid,
            )
            bindings.append(
                {
                    "belief_id": record["belief_id"],
                    "kind": kind,
                    "questions": [
                        {
                            "language": lang,
                            "question": fields[f"{lang} question"],
                            **(
                                {"persona_field": persona_field}
                                if persona_field
                                else {}
                            ),
                        }
                        for lang in LANGUAGES
                    ],
                }
            )
    write_json(
        stage / "bindings.json",
        {
            "identity": uid,
            "bindings": bindings,
            "neutral": [{"language": lang, "question": q} for lang, q in NEUTRAL],
        },
    )


def publish_new(stage, destination):
    """Publish the complete directory without replacing even an empty race winner."""
    if os.name == "nt":
        stage.rename(destination)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        # AT_FDCWD with RENAME_NOREPLACE.
        result = libc.renameat2(
            -100, os.fsencode(stage), -100, os.fsencode(destination), 1
        )
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        # RENAME_EXCL
        result = libc.renamex_np(os.fsencode(stage), os.fsencode(destination), 4)
    else:
        raise OSError("atomic no-replace directory publication is unavailable")
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def bootstrap(destination, *, defaults_dir=DEFAULTS, identity=None, with_hakua=False):
    destination = Path(destination).absolute()
    if os.path.lexists(destination):
        raise FileExistsError("identity destination exists; open the existing identity")
    directory = Path(defaults_dir).resolve(strict=True)
    soul = read_sections(directory, "SOUL.md")
    episodes = read_sections(directory, "Memory.md")
    if set(soul) != set(PERSONA):
        raise ValueError("SOUL.md needs Name, Personality and Tone sections")
    entries = [(key.lower(), soul[key]) for key in PERSONA]
    entries.extend((None, fields) for fields in episodes.values())
    if len(entries) * len(LANGUAGES) + len(NEUTRAL) > 256:
        raise ValueError("too many sections for the 256-example writer")
    uid = str(uuid4() if identity is None else UUID(str(identity)))
    prompt = [
        "Use the following name, personality and speaking style. Reply in the user's language."
    ]
    for lang in LANGUAGES:
        prompt.extend(
            f"{key} ({lang}): {soul[key][f'{lang} answer']}" for key in PERSONA
        )
    rows = [
        {
            "language": lang,
            "question": fields[f"{lang} question"],
            "answer": fields[f"{lang} answer"],
            "approved": True,
            **({"persona_field": persona_field} if persona_field else {}),
        }
        for persona_field, fields in entries
        for lang in LANGUAGES
    ]
    rows.extend(
        {"language": lang, "question": q, "answer": None, "approved": True}
        for lang, q in NEUTRAL
    )
    if len({row["question"].casefold() for row in rows}) != len(rows):
        raise ValueError("each memory or neutral question must be distinct")
    # TemporaryDirectory creates an owner-only directory on POSIX. Only its
    # child is renamed, so cleanup never touches the published destination.
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".memory45-") as scratch:
        stage = Path(scratch) / "identity"
        stage.mkdir(mode=0o700)
        write_json(
            stage / "identity.json",
            {
                "schema": "memory45.identity.v1",
                "identity": uid,
                "system_prompt": "\n".join(prompt),
            },
        )
        write_json(
            stage / "native-profile.json",
            {
                "schema": "memory45.compact-vlt.v2",
                "identity": uid,
                "examples": rows,
            },
        )
        write_json(
            stage / "lora-profile.json",
            {
                "schema": "memory45.approved-profile.v1",
                "identity": uid,
                "examples": [
                    {k: v for k, v in row.items() if k != "persona_field"}
                    for row in rows
                ],
            },
        )
        if with_hakua:
            seed_hakua(stage, uid, entries)
        publish_new(stage, destination)
    return uid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "destination",
        type=Path,
        help="new identity directory; missing parents are created",
    )
    parser.add_argument(
        "--defaults-dir",
        type=Path,
        default=DEFAULTS,
        help="directory with reviewed defaults",
    )
    parser.add_argument(
        "--identity", type=UUID, help="explicit UUID (otherwise generated once)"
    )
    parser.add_argument(
        "--with-hakua",
        action="store_true",
        help="also create a local, scoped Hakua ledger",
    )
    args = parser.parse_args()
    try:
        uid = bootstrap(
            args.destination,
            defaults_dir=args.defaults_dir,
            identity=args.identity,
            with_hakua=args.with_hakua,
        )
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(uid)


if __name__ == "__main__":
    main()
