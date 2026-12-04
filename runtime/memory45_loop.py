"""Memory45 text-only loop decoder using the pinned Hugging Face Inkling-2-Mini graph."""

import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import torch

MAX_BYTES = 45_000_000
UPSTREAM = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
PINNED = {
    "config.json": "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
    "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "chat_template.jinja": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
}
# Keep the original token vocabulary, expert population and number of heads.
WIDTHS = dict(
    hidden_size=32,
    moe_intermediate_size=16,
    head_dim=8,
    swa_head_dim=8,
    d_rel=4,
    loop_gate_rank=8,
)
INPUT_LIMIT = 512  # admission limit of this experimental CPU runner
SCHEMA = "inkling2.memory45.loop.v1"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack_bytes(directory):
    total = 0
    for item in directory.iterdir():
        if item.is_symlink() or not item.is_file():
            raise ValueError("pack must contain regular files only")
        total += item.stat().st_size
    if total > MAX_BYTES:
        raise ValueError(f"pack exceeds {MAX_BYTES} bytes: {total}")
    return total


@contextmanager
def new_pack(destination):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        out = Path(staging) / "pack"
        out.mkdir()
        yield out
        pack_bytes(out)
        # Publish a completed new directory. Existing packs and journals are never overwritten.
        if destination.exists():
            raise FileExistsError(destination)
        out.rename(destination)


def configure(config):
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    return config


def text_config(source):
    from transformers import Inkling2LoopTextConfig

    source = json.loads((source / "config.json").read_bytes())["text_config"]
    cfg = Inkling2LoopTextConfig.from_dict(source)
    expected_local = [i for i, t in enumerate(cfg.layer_types) if t == "hybrid_sliding"]
    assert expected_local == source["local_layer_ids"]
    assert (
        cfg.num_hidden_layers,
        cfg.loop_layer_index_start,
        cfg.loop_layer_index_end,
        cfg.loop_num_passes,
        cfg.loop_gate_rank,
    ) == (24, 6, 18, 3, 64)
    assert cfg.moe_intermediate_size == 1152 and cfg.conv_kernel_size == 4
    return configure(cfg)


def save_checkpoint(net, out, info):
    net.half().save_pretrained(out, safe_serialization=True)
    info = {
        **info,
        "schema": SCHEMA,
        "reference_commit": UPSTREAM,
        "weights_sha256": sha(out / "model.safetensors"),
        "config_sha256": sha(out / "config.json"),
        "tokenizer_gzip_sha256": sha(out / "tokenizer.json.gz"),
    }
    (out / "memory45-loop.json").write_text(json.dumps(info, indent=2), encoding="utf8")


def create(source, destination, seed):
    from transformers import Inkling2LoopForCausalLM

    for name, expected in PINNED.items():
        if sha(source / name) != expected:
            raise ValueError(f"pinned upstream file mismatch: {name}")
    cfg = text_config(source)
    with torch.device("meta"):
        original = Inkling2LoopForCausalLM(cfg)
    full_params = sum(p.numel() for p in original.parameters())
    del original
    for field, value in WIDTHS.items():
        setattr(cfg, field, value)
    # The raw publisher config carries the original nested gate rank. Avoid it
    # overriding our explicit compact field during a later config round trip.
    if hasattr(cfg, "loop_config"):
        delattr(cfg, "loop_config")
    torch.manual_seed(seed)
    net = Inkling2LoopForCausalLM(cfg)
    count = sum(p.numel() for p in net.parameters())
    with new_pack(destination) as out:
        (out / "tokenizer.json.gz").write_bytes(
            gzip.compress((source / "tokenizer.json").read_bytes(), mtime=0)
        )
        shutil.copyfile(source / "chat_template.jinja", out / "chat_template.jinja")
        save_checkpoint(
            net,
            out,
            {
                "initialization": "random",
                "seed": seed,
                "training_examples": 0,
                "parameters": count,
                "reference_text_parameters": full_params,
            },
        )
    return {
        "bytes": pack_bytes(destination),
        "parameters": count,
        "reference_text_parameters": full_params,
    }


# Canonical JSON digests of the compact configuration and greedy generation defaults.
# Pin their content independently of the mutable checkpoint manifest.
CONFIG_CONTRACT = {
    "config.json": "791409a113c60f1c251659bd6da95a90fb0a10ac5c8cd17997d494108059f7ae",
    "generation_config.json": "9d9fb19177a2586f19052542c118b532fcd135018362686d6abd6a266046924e",
}


PACK_FILES = {
    *CONFIG_CONTRACT,
    "model.safetensors",
    "tokenizer.json.gz",
    "memory45-loop.json",
    "chat_template.jinja",
}
CONDITIONING_FILE = "question-conditioning.safetensors"
HAKUA_FILES = ("hakua-latent.safetensors", "hakua-encoder.safetensors")


def validate_pack(directory):
    pack_bytes(directory)
    present = {p.name for p in directory.iterdir()}
    if (
        present
        - {
            ".lock",
            "memory.ikmem2",
            "memory-weights.safetensors",
            CONDITIONING_FILE,
            *HAKUA_FILES,
        }
        != PACK_FILES
    ):
        raise ValueError("unexpected checkpoint layout")
    for name, expected in CONFIG_CONTRACT.items():
        config = json.loads((directory / name).read_bytes())
        canonical = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(canonical).hexdigest() != expected:
            raise ValueError(f"unexpected compact model configuration: {name}")
    info = json.loads((directory / "memory45-loop.json").read_bytes())
    if info["schema"] != SCHEMA:
        raise ValueError("unsupported pack")
    if (CONDITIONING_FILE in present) != ("question_conditioning_sha256" in info):
        raise ValueError(
            "declared question-conditioning weights and pack contents disagree"
        )
    if (
        CONDITIONING_FILE in present
        and sha(directory / CONDITIONING_FILE) != info["question_conditioning_sha256"]
    ):
        raise ValueError("question-conditioning weight checksum mismatch")
    for name, expected in [
        ("model.safetensors", info["weights_sha256"]),
        ("config.json", info["config_sha256"]),
        ("tokenizer.json.gz", info["tokenizer_gzip_sha256"]),
        ("chat_template.jinja", PINNED["chat_template.jinja"]),
    ]:
        if sha(directory / name) != expected:
            raise ValueError(f"pack checksum mismatch: {name}")
    declared = "weight_memory_sha256" in info
    if declared != ("memory-weights.safetensors" in present):
        raise ValueError("declared weight memory and pack contents disagree")
    if (
        declared
        and sha(directory / "memory-weights.safetensors")
        != info["weight_memory_sha256"]
    ):
        raise ValueError("weight memory checksum mismatch")
    registered = info.get("hakua_latent")
    if registered is None:
        if present.intersection(HAKUA_FILES):
            raise ValueError("undeclared Hakua memory")
    else:
        if (
            not isinstance(registered, dict)
            or registered.get("format") != 1
            or not isinstance(registered.get("scope"), str)
            or not registered["scope"].strip()
            or not isinstance(registered.get("roots"), list)
            or not isinstance(registered.get("origin_sha256"), str)
            or len(registered["origin_sha256"]) != 64
            or any(type(r) is not int or not 0 < r < 2**63 for r in registered["roots"])
            or registered["roots"] != sorted(set(registered["roots"]))
        ):
            raise ValueError("invalid Hakua memory binding")
        history = registered.get("history")
        if not isinstance(history, dict) or set(history) != {
            str(r) for r in registered["roots"]
        }:
            raise ValueError("invalid Hakua record history")
        for entry in history.values():
            if (
                not isinstance(entry, dict)
                or type(entry.get("inactive")) is not bool
                or type(entry.get("revision")) is not int
                or not 0 < entry["revision"] < 2**63
                or any(
                    not isinstance(entry.get(k), str) or len(entry[k]) != 64
                    for k in ("belief", "digest")
                )
            ):
                raise ValueError("invalid Hakua revision history")
        for name in HAKUA_FILES:
            if name not in present or sha(directory / name) != registered.get(name):
                raise ValueError("Hakua memory tensor checksum mismatch")
    return info


def load(directory):
    return _load_model(directory, validate_pack(directory))


def _load_model(directory, info):
    from tokenizers import Tokenizer
    from transformers import (
        Inkling2LoopForCausalLM,
        Inkling2LoopTextConfig,
        PreTrainedTokenizerFast,
    )

    cfg = configure(Inkling2LoopTextConfig.from_json_file(directory / "config.json"))
    net, details = Inkling2LoopForCausalLM.from_pretrained(
        directory,
        output_loading_info=True,
        use_safetensors=True,
        config=cfg,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
        experts_implementation="eager",
    )
    if any(
        details.get(key)
        for key in (
            "missing_keys",
            "unexpected_keys",
            "mismatched_keys",
            "error_msgs",
            "conversion_errors",
        )
    ):
        raise ValueError("incomplete model weights")
    with gzip.open(directory / "tokenizer.json.gz", "rb") as stream:
        raw = stream.read(26_178_679)
    if (
        len(raw) != 26_178_678
        or hashlib.sha256(raw).hexdigest() != PINNED["tokenizer.json"]
    ):
        raise ValueError("tokenizer content mismatch")
    backend = Tokenizer.from_str(raw.decode("utf8"))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token=backend.id_to_token(cfg.eos_token_id),
        chat_template=(directory / "chat_template.jinja").read_text(encoding="utf8"),
    )
    return net.eval(), tokenizer, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create a compact language checkpoint from three pinned upstream configuration and tokenizer files."
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=45)
    args = parser.parse_args()
    print(json.dumps(create(args.source, args.output, args.seed)))
