"""Fit and query a compact Inkling loop model on approved image/text memory episodes."""

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import unicodedata
from contextlib import nullcontext
from pathlib import Path
from uuid import UUID

import numpy as np
import torch
from filelock import FileLock
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import save_file

import memory45_loop as loop

HEAD = "vision-memory.safetensors"
SCHEMA = "memory45.compact-vlt.v2"
LEGACY = "memory45.compact-vlt.v1"
GRID = 4
PATCH = 4


def total(root):
    size = 0
    for p in root.rglob("*"):
        if p.is_symlink() or (hasattr(p, "is_junction") and p.is_junction()):
            raise ValueError("deployment contains a filesystem link")
        if p.is_file():
            size += p.stat().st_size
    return size


def setup(source, dest):
    if (source / "native-vlt.json").is_file():
        from memory45_native_vlt import NativeBackbone

        expected = {
            "model.safetensors",
            "config.json",
            "generation_config.json",
            "chat_template.jinja",
            "tokenizer.json.gz",
            "native-vlt.json",
        }
        if {p.name for p in source.iterdir()} != expected:
            raise ValueError(
                "select the native backbone directory containing the six model files"
            )
        size = loop.pack_bytes(source)
        if (
            dest.exists()
            or dest.is_symlink()
            or dest.resolve().is_relative_to(source.resolve())
        ):
            raise ValueError("select a new deployment outside the source")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            stage = Path(td) / "kit"
            shutil.copytree(source, stage / "backbone")
            model = NativeBackbone(stage)
            weights = model.meta["weights_sha256"]
            stage.rename(dest)
        return {"bytes": size, "backbone": weights}
    meta = loop.validate_pack(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("select a new deployment outside the source")
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        stage = Path(td) / "kit"
        core = stage / "backbone"
        core.mkdir(parents=True)
        for name in loop.PACK_FILES - {"memory45-loop.json"}:
            shutil.copyfile(source / name, core / name)
        keys = (
            "schema",
            "reference_commit",
            "weights_sha256",
            "config_sha256",
            "tokenizer_gzip_sha256",
            "parameters",
            "initialization",
            "training_examples",
            "teacher_sha256",
            "distillation",
        )
        info = {k: meta[k] for k in keys if k in meta}
        if "question_conditioning_sha256" in meta:
            info.pop("training_examples", None)
            if "parent_training_examples" in meta:
                info["training_examples"] = meta["parent_training_examples"]
        (core / "memory45-loop.json").write_text(json.dumps(info), "utf8")
        loop.validate_pack(core)
        if total(stage) > loop.MAX_BYTES:
            raise ValueError("backbone exceeds the deployment limit")
        stage.rename(dest)
    return {"bytes": total(dest), "backbone": meta["weights_sha256"]}


def pixels(path):
    with Image.open(path) as im:
        if im.width * im.height > 16_000_000:
            raise ValueError("image exceeds 16 megapixels")
        image = (
            ImageOps.exif_transpose(im)
            .convert("RGB")
            .resize((GRID * PATCH, GRID * PATCH), Image.Resampling.BILINEAR)
        )
        return np.asarray(image).copy()


def patches(image):
    return (
        (image.astype(np.float32) / 127.5 - 1)
        .reshape(GRID, PATCH, GRID, PATCH, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(GRID * GRID, -1)
    )


def projection(images):
    rows = np.concatenate([patches(a) for a in images])
    # Learn the linear patch basis on training pixels. No evaluation image enters this fit.
    _, basis = np.linalg.eigh(rows.T @ rows)
    return torch.from_numpy(np.ascontiguousarray(basis[:, -32:]))


class Backbone:
    def __init__(self, root):
        self.net, self.tok, self.meta = loop.load(root / "backbone")
        self.embedding = self.net.get_input_embeddings()
        self.scale = float(
            self.embedding.weight[:1024].detach().float().square().mean().sqrt()
        )

    @torch.inference_mode()
    def feature(self, q, image, basis):
        if not isinstance(q, str) or not q.strip() or len(q.encode()) > 4096:
            raise ValueError("expected a bounded question")
        ids = self.tok.encode(q, add_special_tokens=False)
        if not 1 <= len(ids) <= 128:
            raise ValueError("question exceeds the compact context")
        text = self.embedding(torch.tensor(ids)).float()
        vision = torch.zeros(GRID * GRID, 32)
        if image is not None:
            vision = (torch.from_numpy(patches(image)) @ basis) * self.scale
        seq = torch.cat((vision, text)).unsqueeze(0)
        h = (
            self.net.model(inputs_embeds=seq, use_cache=False)
            .last_hidden_state[0]
            .float()
        )
        # Both image patches and words have passed through the shared recurrent blocks.
        visual = (
            h[: GRID * GRID]
            .reshape(2, GRID // 2, 2, GRID // 2, 32)
            .mean((1, 3))
            .flatten()
        )
        verbal = h[GRID * GRID :].mean(0)
        parts = (visual, verbal, h[-1])
        return (
            torch.cat([torch.nn.functional.normalize(v, dim=0) for v in parts])
            / len(parts) ** 0.5
        )


def load_backbone(root):
    config = json.loads((root / "backbone" / "config.json").read_bytes())
    if config.get("architectures") == ["Inkling2LoopForConditionalGeneration"]:
        from memory45_native_vlt import NativeBackbone

        return NativeBackbone(root)
    if config.get("architectures") != ["Inkling2LoopForCausalLM"]:
        raise ValueError("unsupported Memory45 backbone architecture")
    return Backbone(root)


def binding(path):
    with safe_open(path, framework="pt", device="cpu") as f:
        return f.metadata()


def cue_bits(question):
    """Hash words and character trigrams; no raw question is saved in the head."""
    bits = np.zeros(4096, dtype=np.uint8)
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", question).casefold())
    for word in words:
        features = [word, *(":" + word[i : i + 3] for i in range(len(word) - 2))]
        if any("\u3040" <= c <= "\u9fff" for c in word):
            features.extend("+" + word[i : i + 2] for i in range(len(word) - 1))
        for feature in features:
            digest = hashlib.blake2s(feature.encode(), digest_size=4).digest()
            bits[int.from_bytes(digest, "little") % bits.size] = 1
    return bits


def cue_support(question, packed, labels, best):
    cues = np.unpackbits(packed.numpy(), axis=1)
    query = cue_bits(question)
    # Downweight fragments shared by the approved questions for this identity.
    unique = np.unique(cues, axis=0)
    weight = np.log((1 + len(unique)) / (1 + unique.sum(axis=0))) + 1
    intersection = (cues * query) @ weight
    norm = np.sqrt((cues @ weight) * float(query @ weight))
    similarity = intersection / np.maximum(norm, 1e-8)
    allowed = labels.numpy() == best
    return float(similarity[allowed].max()) if allowed.any() else 0.0


def phrase_words(text):
    return re.findall(
        r"[a-z0-9]+|[^\W_]", unicodedata.normalize("NFKC", text).casefold()
    )


def phrase_id(words):
    return int.from_bytes(
        hashlib.blake2b(" ".join(words).encode(), digest_size=8).digest(),
        "little",
        signed=True,
    )


def intent_allowed(q, required):
    if not required:
        return True
    words = phrase_words(q)
    return any(
        phrase_id(words[i : i + n]) in hashes
        for n, hashes in required.items()
        for i in range(len(words) - n + 1)
    )


def addressed_alias(question, registered):
    if (
        not isinstance(question, str)
        or not question.strip()
        or len(question.encode()) > 4096
    ):
        raise ValueError("expected a bounded question")
    words = phrase_words(question)
    matches = set()
    for n, hashes in registered.items():
        for i in range(len(words) - n + 1):
            part = words[i : i + n]
            if phrase_id(part) in hashes:
                matches.add(" ".join(part))
    return matches.pop() if len(matches) == 1 else None


def fit(root, profile_path, previous=None):
    spec = json.loads(profile_path.read_text("utf-8-sig"))
    return fit_profile(root, spec, profile_path.parent, previous)


def check_revision(root, scope, previous):
    head = root / HEAD
    if head.exists():
        old = binding(head)
        if previous != old["revision"] or scope != old["scope"]:
            raise ValueError("wrong previous revision or identity")
    elif previous is not None:
        raise ValueError("previous revision missing")


def fit_profile(root, spec, image_dir, previous=None, publish_guard=nullcontext):
    if spec["schema"] not in ("memory45.training.v1", LEGACY, SCHEMA):
        raise ValueError("unsupported profile")
    uid = str(UUID(spec["identity"]))
    scope = hashlib.sha256(uid.encode()).hexdigest()
    head = root / HEAD

    check_revision(root, scope, previous)
    rows = spec["examples"]
    address_mode = spec.get("address_mode", "question")
    if address_mode not in ("question", "alias"):
        raise ValueError("expected question or alias address mode")
    aliases = set()
    if not 1 <= len(rows) <= 512:
        raise ValueError("expected 1 to 512 approved examples")
    images = {}
    items = {}
    intents = {}
    persona_slots = {}
    for r in rows:
        if r.get("approved", True) is not True:
            raise ValueError("profile contains an unapproved example")
        if "persona_field" in r:
            slot = (r["persona_field"], r.get("language"))
            if (
                slot[0] not in ("name", "personality", "tone")
                or slot[1] not in ("en", "ja")
                or r.get("image") is not None
            ):
                raise ValueError("invalid persona field or language")
            if slot in persona_slots and persona_slots[slot] != r["answer"]:
                raise ValueError("conflicting answers for a persona field")
            persona_slots[slot] = r["answer"]
        key = None
        if r.get("image") is not None:
            p = (image_dir / r["image"]).resolve(strict=True)
            if not p.is_relative_to(image_dir.resolve()):
                raise ValueError("image must belong to the profile directory")
            img = pixels(p)
            key = hashlib.sha256(img.tobytes()).hexdigest()
            images[key] = img
        question = r["question"]
        if address_mode == "alias":
            if not isinstance(question, str) or len(question.encode()) > 256:
                raise ValueError("expected a short, explicitly registered alias")
            parts = phrase_words(question)
            if not 1 <= len(parts) <= 24:
                raise ValueError("alias requires 1 to 24 normalized terms")
            aliases.add((len(parts), phrase_id(parts)))
            question = " ".join(parts)
        pair = (question, key)
        if pair in items and items[pair] != r["answer"]:
            raise ValueError("conflicting targets for the same image and question")
        items[pair] = r["answer"]
        if "recall_phrases" in r and r["answer"] is not None:
            phrases = r["recall_phrases"]
            if not isinstance(phrases, list) or not 1 <= len(phrases) <= 32:
                raise ValueError("supply 1 to 32 approved recall phrases")
            for phrase in phrases:
                if not isinstance(phrase, str) or not 1 <= len(phrase.encode()) <= 256:
                    raise ValueError("invalid recall phrase")
                parts = phrase_words(phrase)
                if not 1 <= len(parts) <= 24:
                    raise ValueError("recall phrase exceeds the supported length")
                intents.setdefault(r["answer"], set()).add(
                    (len(parts), phrase_id(parts))
                )
    core = load_backbone(root)
    # Text-only revisions keep the same image input shape and a neutral projection.
    # The native vision tower owns the trained patch transform across revisions.
    basis = torch.empty(0)
    if isinstance(core, Backbone):
        basis = (
            projection(list(images.values()))
            if images
            else torch.eye(PATCH * PATCH * 3, 32)
        )
    keys = torch.stack([core.feature(q, images.get(k), basis) for q, k in items])
    answers = list(dict.fromkeys(items.values()))
    targets = torch.eye(len(answers))[
        torch.tensor([answers.index(a) for a in items.values()])
    ]
    token_rows = []
    for a in answers:
        if a is not None and (
            not isinstance(a, str) or not a.strip() or len(a.encode()) > 4096
        ):
            raise ValueError("invalid approved answer")
        ids = core.tok.encode(a, add_special_tokens=False) if a is not None else []
        if len(ids) > 128:
            raise ValueError("answer exceeds 128 tokens")
        token_rows.append(ids)
    values = torch.full(
        (len(answers), max(1, max(map(len, token_rows)))), -1, dtype=torch.int32
    )
    for i, ids in enumerate(token_rows):
        if ids:
            values[i, : len(ids)] = torch.tensor(ids)
    kernel = ((1 + keys.double() @ keys.double().T) / 2).pow(6)
    kernel.diagonal().add_(0.001)
    coeff = torch.linalg.solve(kernel, targets.double()).float().contiguous()
    if not torch.isfinite(coeff).all():
        raise ValueError("non-finite associative memory")
    cue_pairs = list(
        dict.fromkeys((q, answers.index(a)) for (q, _), a in items.items())
    )
    cues = np.stack([np.packbits(cue_bits(q)) for q, _ in cue_pairs])
    canon = [
        SCHEMA,
        core.meta["weights_sha256"],
        uid,
        spec.get("versions", {}),
        [(q, k, a) for (q, k), a in items.items()],
    ]
    restrictions = sorted(
        (answers.index(a), n, h) for a, terms in intents.items() for n, h in terms
    )
    if restrictions:
        canon.append(restrictions)
    if aliases:
        canon.append({"address_mode": "alias", "aliases": sorted(aliases)})
    # Only store references to this revision's token rows, never the seed prompt.
    persona_indices = [
        (field, lang, answers.index(answer))
        for (field, lang), answer in sorted(persona_slots.items())
        if answer is not None
    ]
    if persona_indices:
        canon.append({"persona_slots": persona_indices})
    rev = hashlib.sha256(
        json.dumps(canon, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    meta = dict(
        schema=SCHEMA, scope=scope, revision=rev, backbone=core.meta["weights_sha256"]
    )
    if persona_indices:
        meta["persona_slots"] = json.dumps(persona_indices)
    with (
        FileLock(str(root / ".vlt.lock")),
        publish_guard(),
        tempfile.TemporaryDirectory(dir=root.parent) as td,
    ):
        check_revision(root, scope, previous)
        out = Path(td) / HEAD
        save_file(
            dict(
                keys=keys,
                coeff=coeff,
                values=values,
                vision=basis,
                cues=torch.from_numpy(cues),
                cue_labels=torch.tensor([i for _, i in cue_pairs]),
                **(
                    {"aliases": torch.tensor(sorted(aliases), dtype=torch.int64)}
                    if aliases
                    else {}
                ),
                **(
                    {"recall_phrases": torch.tensor(restrictions, dtype=torch.int64)}
                    if restrictions
                    else {}
                ),
            ),
            out,
            metadata=meta,
        )
        peak = total(root) + out.stat().st_size
        if peak > loop.MAX_BYTES:
            raise ValueError("replacement would exceed 45,000,000 bytes")
        os.replace(out, head)
    return dict(
        revision=rev,
        bytes=total(root),
        peak_bytes=peak,
        examples=len(items),
        images=len(images),
    )


class Reader:
    def __init__(self, root, identity, revision):
        size = total(root)
        if size > loop.MAX_BYTES:
            raise ValueError("deployment exceeds 45 MB")
        self.core = load_backbone(root)
        # Read metadata and tensors from the same open revision.
        with safe_open(root / HEAD, framework="pt", device="cpu") as f:
            m = f.metadata()
            if (
                m["schema"] != SCHEMA
                or m["backbone"] != self.core.meta["weights_sha256"]
                or m["scope"]
                != hashlib.sha256(str(UUID(identity)).encode()).hexdigest()
                or m["revision"] != revision
            ):
                raise ValueError("memory identity, backbone or revision mismatch")
            # Release the file mapping so a writer can replace it on Windows.
            self.w = {
                k: f.get_tensor(k).clone()
                for k in ("keys", "coeff", "values", "vision", "cues", "cue_labels")
            }
            self.intents = {}
            self.persona = []
            for field, lang, label in json.loads(m.get("persona_slots", "[]")):
                ids = [i for i in self.w["values"][label].tolist() if i >= 0]
                value = self.core.tok.decode(ids, skip_special_tokens=True)
                self.persona.append(f"{field} ({lang}): {value}")
            self.aliases = {}
            if "aliases" in f.keys():
                for length, digest in f.get_tensor("aliases").tolist():
                    self.aliases.setdefault(length, set()).add(digest)
            if "recall_phrases" in f.keys():
                for label, n, digest in f.get_tensor("recall_phrases").tolist():
                    self.intents.setdefault(label, {}).setdefault(n, set()).add(digest)
        self.head = root / HEAD
        self.revision = revision

    def answer(self, q, image=None):
        # Serialize completed reads with publication of a correction or retraction.
        with FileLock(str(self.head.parent / ".vlt.lock")):
            if binding(self.head)["revision"] != self.revision:
                raise ValueError("memory revision changed: reopen the reader")
            return self._answer(q, image)

    def _answer(self, q, image):
        address = addressed_alias(q, self.aliases) if self.aliases else q
        if address is None:
            return dict(
                answer=None,
                score=None,
                question_support=0.0,
                recall_requested=False,
                revision=self.revision,
            )
        x = self.core.feature(address, image, self.w["vision"])
        scores = ((1 + self.w["keys"] @ x) / 2).pow(6) @ self.w["coeff"]
        best = int(scores.argmax())
        ids = [i for i in self.w["values"][best].tolist() if i >= 0]
        confidence = float(scores[best])
        support = cue_support(address, self.w["cues"], self.w["cue_labels"], best)
        authorized = intent_allowed(q, self.intents.get(best))
        text = (
            self.core.tok.decode(ids, skip_special_tokens=True)
            if ids and confidence >= 0.5 and support >= 0.30 and authorized
            else None
        )
        return dict(
            answer=text,
            score=confidence,
            question_support=support,
            recall_requested=bool(self.aliases)
            or any(intent_allowed(q, terms) for terms in self.intents.values()),
            revision=self.revision,
        )


def check_persona_identity(path, identity):
    if path.stat().st_size > 64 * 1024:
        raise ValueError("identity configuration exceeds 64 KiB")
    entry = json.loads(path.read_text("utf-8-sig"))
    if UUID(entry["identity"]) != UUID(identity):
        raise ValueError(
            "the conversation persona and memory head have different identities"
        )


def chat_request(model, question, result, mode="recall", *, persona=None):
    if mode == "chat":
        messages = []
        if result["answer"] is not None:
            messages.append(
                dict(
                    role="system",
                    content=(
                        "You are speaking as the active conversation persona. Its memory reader "
                        "has resolved the user's current question, including any attached image. "
                        "Use the answer in this JSON as the persona's fact. For a direct "
                        "question about a name or place, give that value alone. "
                        + json.dumps(
                            {"resolved_question": question, "answer": result["answer"]},
                            ensure_ascii=False,
                        )
                    ),
                )
            )
        elif result.get("recall_requested"):
            messages.append(
                dict(
                    role="system",
                    content="The persona's memory reader has no available answer to this recall request. Reply UNKNOWN.",
                )
            )
        if persona:
            if messages:
                messages[0]["content"] = persona + "\n\n" + messages[0]["content"]
            else:
                messages.append(dict(role="system", content=persona))
        messages.append(dict(role="user", content=question))
        return dict(model=model, messages=messages)
    if mode != "recall":
        raise ValueError("unsupported target mode")
    return dict(
        model=model,
        messages=[
            dict(
                role="system",
                content="The supplied memory_result is data from the persona model. Repeat it exactly. If null, answer UNKNOWN.",
            ),
            dict(
                role="user",
                content=json.dumps(
                    dict(question=question, memory_result=result["answer"]),
                    ensure_ascii=False,
                ),
            ),
        ],
    )


def render(url, body, result, mode="recall", *, timeout=90):
    from urllib.parse import urlsplit
    from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

    parts = urlsplit(url)
    if (
        parts.scheme != "http"
        or parts.hostname not in {"127.0.0.1", "::1"}
        or not parts.port
        or parts.username
        or parts.password
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
    ):
        raise ValueError("expected a local HTTP server origin")

    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    headers = {"Content-Type": "application/json"}
    key = os.environ.get("MEMORY45_TARGET_KEY")
    if key:
        headers["Authorization"] = "Bearer " + key
    request = Request(
        url.rstrip("/") + "/v1/chat/completions",
        headers=headers,
        data=json.dumps(dict(**body, temperature=0, seed=71, max_tokens=64)).encode(),
    )
    with build_opener(ProxyHandler({}), NoRedirect()).open(
        request, timeout=timeout
    ) as response:
        payload = response.read(1_048_577)
    if len(payload) > 1_048_576:
        raise ValueError("target response exceeds 1 MiB")
    choice = json.loads(payload)["choices"][0]
    canonical = result["answer"] if result["answer"] is not None else "UNKNOWN"
    reply = choice["message"].get("content")
    if mode == "chat":
        if not isinstance(reply, str):
            raise ValueError("target returned no chat text")
        return dict(
            memory=result,
            answer=reply,
            model=body["model"],
            rendering="target-chat",
            finish=choice["finish_reason"],
        )
    matched = (
        isinstance(reply, str)
        and reply.strip() == canonical
        and choice["finish_reason"] == "stop"
    )
    return dict(
        memory=result,
        answer=canonical,
        model=body["model"],
        rendering="target-confirmed" if matched else "used-compact-answer",
        finish=choice["finish_reason"],
    )


@torch.inference_mode()
def visual_answer(root, question, image, max_tokens):
    """Decode the native multimodal model's vocabulary head without consulting a memory."""
    from memory45_native_vlt import NativeBackbone, inputs

    if not 1 <= max_tokens <= 64 or total(root) > loop.MAX_BYTES:
        raise ValueError(
            "expected a 45 MB deployment and a token limit between 1 and 64"
        )
    encoder = NativeBackbone(root)
    batch = inputs(encoder.net, encoder.tok, question, [image])
    tokens = []
    finish = "length"
    for _ in range(max_tokens):
        logits = encoder.net(**batch, use_cache=False, logits_to_keep=1).logits
        token = logits[0, -1].argmax().item()
        if token == encoder.tok.eos_token_id:
            finish = "stop"
            break
        tokens.append(token)
        batch["input_ids"] = torch.cat(
            (batch["input_ids"], torch.tensor([[token]])), dim=1
        )
    return dict(
        answer=encoder.tok.decode(tokens, skip_special_tokens=False),
        finish=finish,
        tokens=len(tokens),
        backbone=encoder.meta["weights_sha256"],
    )


def main():
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    c = p.add_subparsers(dest="action", required=True)
    visual = c.add_parser(
        "visual", help="generate directly with the native Inkling VLT"
    )
    visual.add_argument("root", type=Path)
    visual.add_argument("image", type=Path)
    visual.add_argument("question")
    visual.add_argument("--max-tokens", type=int, default=8)
    build = c.add_parser("setup")
    build.add_argument("source", type=Path)
    build.add_argument("root", type=Path)
    train = c.add_parser("fit")
    train.add_argument("root", type=Path)
    train.add_argument("profile", type=Path)
    train.add_argument("--previous-revision")
    ask = c.add_parser("ask")
    ask.add_argument("root", type=Path)
    ask.add_argument("identity")
    ask.add_argument("revision")
    ask.add_argument("question")
    ask.add_argument("--image", type=Path)
    ask.add_argument(
        "--persona",
        type=Path,
        help="identity.json created from SOUL.md for ordinary target chat",
    )
    ask.add_argument(
        "--target-mode",
        choices=("chat", "recall"),
        default="recall",
        help="ordinary conversation or an exact memory readback",
    )
    ask.add_argument(
        "--target-url", help="send the derived answer to this loopback llama-server"
    )
    ask.add_argument(
        "--target-model", help="emit a chat request for a separate GGUF server"
    )
    args = p.parse_args()
    if args.action == "visual":
        r = visual_answer(args.root, args.question, pixels(args.image), args.max_tokens)
    elif args.action == "setup":
        r = setup(args.source, args.root)
    elif args.action == "fit":
        r = fit(args.root, args.profile, args.previous_revision)
    else:
        if args.persona and (args.target_mode != "chat" or not args.target_model):
            p.error("--persona requires --target-mode chat and --target-model")
        if args.persona:
            check_persona_identity(args.persona, args.identity)
        reader = Reader(args.root, args.identity, args.revision)
        persona = "\n".join(reader.persona) if args.persona else None
        r = reader.answer(args.question, pixels(args.image) if args.image else None)
        if args.target_url and not args.target_model:
            p.error("--target-url requires --target-model")
        if args.target_model:
            body = chat_request(
                args.target_model, args.question, r, args.target_mode, persona=persona
            )
            r = (
                render(args.target_url, body, r, args.target_mode)
                if args.target_url
                else body
            )
    print(json.dumps(r, ensure_ascii=True))


if __name__ == "__main__":
    main()
