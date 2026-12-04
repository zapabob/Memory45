"""Fit a separable GGUF LoRA to an approved synthetic or personal snapshot on CPU."""

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import uuid

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
from PIL import Image
import torch
from gguf import GGUFReader, GGUFWriter, GGUFValueType

from objectives import fit, guarded
from runtime import collect

BASE_SHA = "ee9ab9c2bc859063517caef8a8b687b2b5ec84667fb3269bf1f8888e2ef13a32"
PROJ_SHA = "8096c3e9f41a3a24b1b4808a0344fc537af31194649583118e5c26fcf6ca8785"
LIMIT = 45_000_000


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def profile(path):
    if path.stat().st_size > 2_000_000:
        raise ValueError("profile exceeds 2 MB")
    data = json.loads(path.read_text("utf-8-sig"))
    if data.get("schema") != "memory45.approved-profile.v1":
        raise ValueError("unknown profile schema")
    uid = str(uuid.UUID(data["identity"]))
    rows = data["examples"]
    if not isinstance(rows, list) or len(rows) > 256:
        raise ValueError("expected up to 256 examples")
    out = []
    seen = {}
    prepared = {}
    for i, row in enumerate(rows, 1):
        if row.get("approved") is not True or row.get("language") not in ("en", "ja"):
            raise ValueError(
                f"example {i} needs explicit approval and language en or ja"
            )
        q = row["question"]
        a = row["answer"]
        if (
            not isinstance(q, str)
            or not q.strip()
            or len(q) > 2048
            or (
                a is not None
                and (not isinstance(a, str) or not a.strip() or len(a) > 256)
            )
        ):
            raise ValueError(f"invalid question or answer at example {i}")
        if "<|" in q + (a or "") or "<__media_" in q:
            raise ValueError(f"reserved control marker at example {i}")
        im = None
        if row.get("image") is not None:
            raw = Path(row["image"])
            if raw.is_absolute() or ".." in raw.parts:
                raise ValueError("expected a relative image path")
            p = (path.parent / raw).resolve(strict=True)
            if not p.is_relative_to(path.parent) or p.stat().st_size > 10_000_000:
                raise ValueError("image outside profile directory or over 10 MB")
            if p not in prepared:
                with Image.open(p) as source:
                    if source.width * source.height > 16_000_000:
                        raise ValueError("image exceeds 16 million pixels")
                    buf = io.BytesIO()
                    source.convert("RGB").resize(
                        (16, 16), Image.Resampling.BILINEAR
                    ).save(buf, format="PNG")
                    prepared[p] = base64.b64encode(buf.getvalue()).decode("ascii")
            im = prepared[p]
        key = (q, im)
        if key in seen:
            if seen[key] != a:
                raise ValueError(f"conflicting labels at example {i}")
            continue
        seen[key] = a
        out.append(dict(question=q, answer=a, image=im))
    return uid, out


def validate_previous(path, scope):
    if not path:
        return
    r = GGUFReader(path)
    required = {
        "general.type": "adapter",
        "general.architecture": "inkling2_loop",
        "adapter.type": "lora",
        "memory45.scope_sha256": scope,
        "memory45.base_sha256": BASE_SHA,
        "adapter.alora.invocation_tokens": [200053],
    }
    if any(
        r.get_field(k) is None or r.get_field(k).contents() != v
        for k, v in required.items()
    ):
        raise ValueError(
            "previous adapter is not bound to this identity and compact GGUF"
        )


def publish(target, scope, revision, a, b):
    with tempfile.TemporaryDirectory(dir=target.parent) as td:
        staged = Path(td) / "adapter.gguf"
        writer = GGUFWriter(staged, "inkling2_loop")
        try:
            writer.add_type("adapter")
            writer.add_string("adapter.type", "lora")
            writer.add_key_value("adapter.alora.invocation_tokens", [200053], GGUFValueType.ARRAY, GGUFValueType.UINT32)
            writer.add_float32("adapter.lora.alpha", float(len(a)))
            for key, value in (
                ("scope_sha256", scope),
                ("base_sha256", BASE_SHA),
                ("revision", revision),
            ):
                writer.add_string("memory45." + key, value)
            writer.add_tensor("output.weight.lora_a", np.ascontiguousarray(a))
            writer.add_tensor("output.weight.lora_b", np.ascontiguousarray(b))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        if staged.stat().st_size > LIMIT:
            raise ValueError("adapter exceeds limit")
        os.link(staged, target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--server", type=Path, required=True, help="local llama-server executable"
    )
    p.add_argument("--kit", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new GGUF file; existing files are protected",
    )
    p.add_argument(
        "--previous",
        type=Path,
        help="optional bound adapter for mining neutral continuations",
    )
    p.add_argument("--mode", choices=("recall", "guarded"), default="recall")
    args = p.parse_args()
    kit = args.kit.resolve(strict=True)
    model = kit / "compact.gguf"
    projector = kit / "mmproj-f16.gguf"
    if digest(model) != BASE_SHA or digest(projector) != PROJ_SHA:
        raise ValueError("compact base or projector hash mismatch")
    out = args.out.resolve()
    if out.exists() or out.suffix.lower() != ".gguf" or not out.parent.is_dir():
        raise ValueError("choose a new GGUF in an existing directory")
    uid, rows = profile(args.profile.resolve(strict=True))
    scope = hashlib.sha256(uid.encode()).hexdigest()
    previous = args.previous.resolve(strict=True) if args.previous else None
    validate_previous(previous, scope)
    positive = any(r["answer"] is not None for r in rows)
    if positive and not any(r["answer"] is None for r in rows):
        raise ValueError(
            "supply at least one approved neutral question with answer null"
        )
    if positive:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        x, y = collect(
            args.server.resolve(strict=True), model, projector, rows, previous
        )
        base = GGUFReader(model)
        h = next(t for t in base.tensors if t.name == "output.weight")
        a, b, stats = (fit if args.mode == "recall" else guarded)(x, y, h)
    else:
        base = GGUFReader(model)
        h = next(t for t in base.tensors if t.name == "output.weight")
        a = np.zeros((1, int(h.shape[0])), np.float16)
        b = np.zeros((int(h.shape[1]), 1), np.float16)
        stats = {"supervised": 0}
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid fitted factors")
    rev = hashlib.sha256(
        a.tobytes() + b.tobytes() + scope.encode() + BASE_SHA.encode()
    ).hexdigest()
    # External output is measured as a replacement kit; an additional file inside the kit coexists with its head.
    sample = (kit / "persona.gguf").resolve()
    omitted = None if out.is_relative_to(kit) else sample
    installed = sum(
        f.stat().st_size
        for f in kit.rglob("*")
        if f.is_file() and f.resolve() != omitted
    )
    old = (
        previous.stat().st_size
        if previous and (not previous.is_relative_to(kit) or previous == omitted)
        else 0
    )
    if installed + old + a.nbytes + b.nbytes + 4096 > LIMIT:
        raise ValueError(
            "deployment with the specified previous adapter would exceed 45 MB"
        )
    publish(out, scope, rev, a, b)
    print(
        json.dumps(
            dict(
                revision=rev,
                bytes=out.stat().st_size,
                rank=len(a),
                base_sha256=BASE_SHA,
                sha256=digest(out),
                deployment_with_previous_bytes=installed + old + out.stat().st_size,
                fitted_examples=len(rows),
                mode=args.mode,
                training=stats,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
