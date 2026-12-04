"""Compact native vision and recurrent language backbone for Memory45."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import (
    Inkling2LoopConfig,
    Inkling2LoopForConditionalGeneration,
)

import memory45_loop as loop


SCHEMA = "memory45.native-inkling2-vlt.v1"


class NativeTokenizer:
    def __init__(self, backend, eos_token_id, chat_template):
        self.backend = backend
        self.eos_token_id = eos_token_id
        self.chat_template = chat_template

    def encode(self, text, *, add_special_tokens=True):
        return self.backend.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, *, skip_special_tokens=True):
        return self.backend.decode(ids, skip_special_tokens=skip_special_tokens)


def tokenizer(directory, config):
    with gzip.open(directory / "tokenizer.json.gz", "rb") as stream:
        raw = stream.read(26_178_679)
    if hashlib.sha256(raw).hexdigest() != loop.PINNED["tokenizer.json"]:
        raise ValueError("unexpected native tokenizer")
    backend = Tokenizer.from_str(raw.decode("utf8"))
    # Keep the pinned vocabulary in its original backend. A wrapper that
    # deep-copies it serializes the large BPE vocabulary a second time.
    return NativeTokenizer(
        backend,
        config.eos_token_id,
        chat_template=(directory / "chat_template.jinja").read_text("utf8"),
    )


def initialise(text_directory, upstream):
    if loop.sha(upstream) != loop.PINNED["config.json"]:
        raise ValueError("expected the pinned upstream Mini configuration")
    text, tok, info = loop.load(text_directory)
    if text.config.hidden_size != 32:
        raise ValueError("expected the 32-wide compact language checkpoint")
    vision = dict(json.loads(upstream.read_bytes())["vision_config"])
    vision.update(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        native_patch_size=4,
        posemb_grid_size=4,
        projection_hidden_dim=64,
        text_hidden_size=32,
    )
    cfg = Inkling2LoopConfig(text_config=text.config, vision_config=vision)
    cfg.text_config._name_or_path = ""
    cfg._attn_implementation = "eager"
    cfg.text_config._experts_implementation = "eager"
    net = Inkling2LoopForConditionalGeneration(cfg)
    net.model.language_model.load_state_dict(text.model.state_dict(), strict=True)
    net.lm_head.load_state_dict(text.lm_head.state_dict(), strict=True)
    return net, tok, info


def inputs(net, tok, question, images, suffix=()):
    if not question.strip() or len(question.encode()) > 4096:
        raise ValueError("expected a bounded text question")
    tokens = tok.encode(question, add_special_tokens=False)
    marker = net.config.image_token_id
    if not 1 <= len(tokens) <= 128 or marker in tokens:
        raise ValueError("unsupported question length or image marker in the question")
    count = len(images)
    if not count or any((im is None) != (images[0] is None) for im in images):
        raise ValueError("a batch must contain either images or text-only examples")
    batch = {}
    if images[0] is not None:
        array = np.stack(images)
        if array.dtype != np.uint8 or array.shape != (count, 16, 16, 3):
            raise ValueError("expected 16 by 16 RGB uint8 pixels")
        tiles = (
            torch.from_numpy(array)
            .reshape(count, 2, 8, 2, 8, 3)
            .permute(0, 1, 3, 2, 4, 5)
        )
        batch["pixel_values"] = tiles.reshape(-1, 8, 8, 3).float().div_(127.5).sub_(1)
        batch["image_grid_thw"] = torch.tensor([[1, 2, 2]] * count)
        tokens = [marker] * 4 + tokens
    batch["input_ids"] = torch.tensor([tokens + list(suffix)] * count, dtype=torch.long)
    return batch


class NativeBackbone:
    def __init__(self, root):
        directory = Path(root) / "backbone"
        loop.pack_bytes(directory)
        meta = json.loads((directory / "native-vlt.json").read_bytes())
        if meta["schema"] != SCHEMA:
            raise ValueError("unknown native VLT schema")
        for name, key in (
            ("model.safetensors", "weights_sha256"),
            ("config.json", "config_sha256"),
            ("chat_template.jinja", "chat_template_sha256"),
        ):
            if loop.sha(directory / name) != meta[key]:
                raise ValueError(f"unexpected backbone file {name}")
        self.meta = meta
        self.net, report = Inkling2LoopForConditionalGeneration.from_pretrained(
            directory,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.float32,
            attn_implementation="eager",
            experts_implementation="eager",
            output_loading_info=True,
        )
        if any(
            report.get(k)
            for k in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
                "conversion_errors",
            )
        ):
            raise ValueError("incomplete native VLT checkpoint")
        self.net.eval()
        self.tok = tokenizer(directory, self.net.config.text_config)

    @torch.inference_mode()
    def feature(self, q, image, basis=None):
        batch = inputs(self.net, self.tok, q, [image])
        h = self.net.model(**batch, use_cache=False).last_hidden_state[0].float()
        visual = h[:4].flatten() if image is not None else h.new_zeros(128)
        verbal = h[4:] if image is not None else h
        blocks = (visual, verbal.mean(0), verbal[-1])
        feature = torch.cat([torch.nn.functional.normalize(v, dim=0) for v in blocks])
        return torch.nn.functional.normalize(feature, dim=0)
