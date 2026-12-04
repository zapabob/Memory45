"""Reproducible single-thread CPU trial for the native compact Inkling VLT."""

import argparse
import ctypes
import os
import gc
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from memory45_native_vlt import NativeBackbone, SCHEMA, initialise, inputs
import memory45_loop as loop


QUESTIONS = {
    "en": ["What colour is this tile?", "Name the colour of this square."],
    "ja": ["このタイルは何色？", "この正方形の色を答えて。"],
}
HELDOUT = {
    "en": ["Which hue do you see?", "Tell me its colour."],
    "ja": ["写っているのはどんな色？", "見えている色の名は？"],
}
ANSWERS = {"en": ["red", "blue"], "ja": ["赤", "青"]}


def write(output, name, data):
    (output / name).write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", "utf8"
    )


def memory():
    if os.name != "nt":
        pages = os.sysconf("SC_AVPHYS_PAGES")
        return {"available_ram": pages * os.sysconf("SC_PAGE_SIZE")}

    class Status(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (n, ctypes.c_uint64)
            for n in ("total", "available", "page", "commit", "v", "free_v", "ex")
        ]

    s = Status()
    s.size = ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        raise OSError("cannot read system memory")
    return {"available_ram": s.available, "available_commit": s.commit}


def digest(module):
    result = hashlib.sha256()
    for name, param in sorted(module.named_parameters()):
        result.update(name.encode())
        result.update(param.detach().contiguous().numpy().tobytes())
    return result.hexdigest()


def image_pair(seed):
    rng = np.random.default_rng(seed)
    # Same texture and stripe in both colours; swapping the colour is the intervention.
    noise = rng.integers(-24, 25, (16, 16, 3))
    stripe = int(rng.integers(1, 13))
    output = []
    for rgb in ((184, 48, 37), (38, 58, 185)):
        array = np.clip(noise + rgb, 0, 255).astype("uint8")
        array[stripe : stripe + 2, 2:13, :] = 143
        output.append(array)
    return output


def fixtures(output):
    directory = output / "images"
    directory.mkdir(exist_ok=True)
    records = []
    for split, seeds, wording in (
        ("train", [11, 37], QUESTIONS),
        ("heldout", [103, 211], HELDOUT),
    ):
        for seed in seeds:
            for colour, img in enumerate(image_pair(seed)):
                name = f"{split}-{seed}-{colour}.png"
                Image.fromarray(img).save(directory / name)
                for lang, qs in wording.items():
                    for question in qs:
                        records.append(
                            dict(
                                split=split,
                                image="images/" + name,
                                sha256=loop.sha(directory / name),
                                language=lang,
                                question=question,
                                answer=ANSWERS[lang][colour],
                            )
                        )
    write(output, "dataset.json", records)


@torch.no_grad()
def evaluate(net, tok):
    net.eval()
    rows = []
    for lang, qs in HELDOUT.items():
        for q in qs:
            for seed in (103, 211):
                batch = inputs(net, tok, q, image_pair(seed))
                result = [[], []]
                stopped = [False, False]
                for _ in range(4):
                    ids = (
                        net(**batch, use_cache=False, logits_to_keep=1)
                        .logits[:, -1]
                        .argmax(-1)
                    )
                    for i, token in enumerate(ids.tolist()):
                        if not stopped[i]:
                            if token == tok.eos_token_id:
                                stopped[i] = True
                            else:
                                result[i].append(token)
                    if all(stopped):
                        break
                    batch["input_ids"] = torch.cat(
                        [batch["input_ids"], ids[:, None]], dim=1
                    )
                for i in range(2):
                    text = tok.decode(result[i], skip_special_tokens=False)
                    rows.append(
                        dict(
                            seed=seed,
                            language=lang,
                            question=q,
                            colour=i,
                            expected=ANSWERS[lang][i],
                            text=text,
                            ids=result[i],
                            eos=stopped[i],
                            correct=stopped[i] and text == ANSWERS[lang][i],
                        )
                    )
    return dict(
        samples=rows,
        exact=sum(r["correct"] for r in rows),
        total=len(rows),
        swap_both_correct=sum(
            a["correct"] and b["correct"] for a, b in zip(rows[::2], rows[1::2])
        ),
        swap_changed=sum(a["ids"] != b["ids"] for a, b in zip(rows[::2], rows[1::2])),
        swap_pairs=len(rows) // 2,
    )


def train(text_backbone, mini_config, output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(451209)
    initial_memory = memory()
    write(output, "resource-start.json", initial_memory)
    if min(initial_memory.values()) < 1_500_000_000:
        raise RuntimeError("insufficient system headroom for CPU training")
    fixtures(output)
    net, tok, source_meta = initialise(text_backbone, mini_config)
    net.requires_grad_(False)
    vision = net.model.vision_tower
    recurrent = net.model.language_model.layers[17].mlp_message_gate
    vision.requires_grad_(True)
    recurrent.requires_grad_(True)
    target_ids = {
        lang: torch.tensor([tok.encode(a, add_special_tokens=False)[0] for a in aa])
        for lang, aa in ANSWERS.items()
    }
    assert all(
        len(tok.encode(a, add_special_tokens=False)) == 1
        for aa in ANSWERS.values()
        for a in aa
    )
    selected = torch.tensor(
        sorted(
            {tok.eos_token_id, *target_ids["en"].tolist(), *target_ids["ja"].tolist()}
        )
    )
    head = net.lm_head.weight
    rows = torch.nn.Parameter(head[selected].clone())
    head.requires_grad_(True)
    opt = torch.optim.Adam(
        [
            dict(params=vision.parameters(), lr=0.002),
            dict(params=recurrent.parameters(), lr=0.002),
            dict(params=[rows], lr=0.035),
        ]
    )
    before = {
        "vision": digest(vision),
        "loop17_mlp_message_gate": digest(recurrent),
        "lm_head": digest(net.lm_head),
    }
    write(output, "baseline.json", evaluate(net, tok))
    write(output, "before.json", before)
    # For these short, cache-free training sequences, all gathered relative
    # distances are below 64. Compute precisely those columns; export the
    # original complete frozen table after training.
    full_tables = []
    for mod in net.model.language_model.modules():
        if (
            type(mod).__name__ == "Inkling2LoopRelativePositionBias"
            and mod.rel_extent > 64
        ):
            assert not mod.proj.requires_grad
            full_tables.append((mod, mod.rel_extent, mod.proj))
            mod.rel_extent = 64
            mod.proj = torch.nn.Parameter(
                mod.proj[:, :64].detach().contiguous(), requires_grad=False
            )
    net.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    losses = []
    grad_max = [0.0, 0.0]
    for epoch in range(8):
        net.train()
        hits = 0
        loss_sum = 0.0
        for seed in (11, 37):
            for form in (0, 1):
                for lang, qs in QUESTIONS.items():
                    wanted = target_ids[lang]
                    batch = inputs(net, tok, qs[form], image_pair(seed))
                    batch["input_ids"] = torch.cat(
                        [batch["input_ids"], wanted[:, None]], dim=1
                    )
                    assert batch["input_ids"].shape[1] < 64
                    if min(memory().values()) < 1_200_000_000:
                        raise RuntimeError(
                            "insufficient system headroom before backward"
                        )
                    pred = net(**batch, use_cache=False, logits_to_keep=2).logits
                    labels = torch.stack(
                        [wanted, torch.full_like(wanted, tok.eos_token_id)], dim=1
                    )
                    loss = F.cross_entropy(
                        pred.reshape(-1, pred.shape[-1]), labels.flatten()
                    )
                    if not loss.isfinite():
                        raise ValueError("nonfinite training loss")
                    opt.zero_grad(set_to_none=True)
                    head.grad = None
                    loss.backward()
                    rows.grad = head.grad[selected].clone()
                    head.grad = None
                    for i, module in enumerate((vision, recurrent)):
                        grad_max[i] = max(
                            grad_max[i],
                            float(
                                torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
                            ),
                        )
                    opt.step()
                    with torch.no_grad():
                        head.index_copy_(0, selected, rows)
                    loss_sum += loss.item()
                    hits += int((pred.argmax(-1) == labels).sum())
        status = dict(
            epoch=epoch + 1, loss=loss_sum / 8, teacher_forced_hits=hits, targets=32
        )
        losses.append(status)
        write(output, "loss.json", losses)
        print(status, flush=True)
        if status["loss"] < 0.045 and hits == 32:
            break
        if min(memory().values()) < 500_000_000:
            raise RuntimeError("system memory fell below CPU reserve")
    net.gradient_checkpointing_disable()
    for mod, extent, full in full_tables:
        mod.proj = full
        mod.rel_extent = extent
    after = {
        "vision": digest(vision),
        "loop17_mlp_message_gate": digest(recurrent),
        "lm_head": digest(net.lm_head),
    }
    if (
        any(before[k] == after[k] for k in before)
        or not all(np.isfinite(grad_max))
        or min(grad_max) <= 0
    ):
        raise ValueError(
            "expected measured native vision, recurrent gate and output row updates"
        )
    write(
        output,
        "updates.json",
        dict(
            before=before,
            after=after,
            peak_gradient_norm=grad_max,
            trainable_vision=sum(p.numel() for p in vision.parameters()),
            trainable_loop=sum(p.numel() for p in recurrent.parameters()),
            native_lm_head_rows=selected.tolist(),
        ),
    )
    del opt, pred, loss, rows
    head.grad = None
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp) / "kit"
        core = staging / "backbone"
        core.mkdir(parents=True)
        net.eval().half().save_pretrained(core, safe_serialization=True)
        for filename in ("tokenizer.json.gz", "chat_template.jinja"):
            shutil.copyfile(text_backbone / filename, core / filename)
        meta = dict(
            schema=SCHEMA,
            weights_sha256=loop.sha(core / "model.safetensors"),
            config_sha256=loop.sha(core / "config.json"),
            chat_template_sha256=loop.sha(core / "chat_template.jinja"),
            source_text_sha256=source_meta["weights_sha256"],
            upstream_config_sha256=loop.sha(mini_config),
            vision="inkling2_vision",
            native_vision_examples=16,
        )
        (core / "native-vlt.json").write_text(json.dumps(meta, indent=2) + "\n", "utf8")
        size = loop.pack_bytes(core)
        del net, head, vision, recurrent
        gc.collect()
        deployed = NativeBackbone(staging)
        sample = image_pair(103)[0]
        for im in (sample, None):
            f = deployed.feature("Which hue do you see?", im, None)
            assert f.shape == (192,) and abs(float(f.norm()) - 1) < 1e-5
        results = evaluate(deployed.net, deployed.tok)
        write(output, "heldout.json", results)
        del deployed
        gc.collect()
        staging.rename(output / "kit")
    write(
        output,
        "receipt.json",
        dict(
            schema=SCHEMA,
            bytes=size,
            weights_sha256=meta["weights_sha256"],
            epochs=len(losses),
            exact=results["exact"],
            total=results["total"],
            swap_both_correct=results["swap_both_correct"],
            swap_pairs=results["swap_pairs"],
            memory_end=memory(),
            cpu_threads=1,
        ),
    )
    print("native kit complete", size, results["exact"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "text_backbone", type=Path, help="trained compact Inkling language checkpoint"
    )
    parser.add_argument(
        "mini_config", type=Path, help="pinned upstream Inkling-2-Mini config.json"
    )
    parser.add_argument(
        "output",
        type=Path,
        help="new directory for receipts, fixtures and the trained VLT",
    )
    options = parser.parse_args()
    train(options.text_backbone, options.mini_config, options.output)
