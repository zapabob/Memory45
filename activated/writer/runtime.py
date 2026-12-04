"""Local CPU capture using a separately installed stock llama-server."""

from contextlib import contextmanager
import json
import os
import socket
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np


@contextmanager
def serve(exe, model, projector, adapter=None, embeddings=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [
        str(exe),
        "-m",
        str(model),
        "--mmproj",
        str(projector),
        "--device",
        "none",
        "-ngl",
        "0",
        "--no-mmproj-offload",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-t",
        "1",
        "-tb",
        "1",
        "-c",
        "512",
        "-np",
        "1",
        "-b",
        "512",
        "-ub",
        "512",
        "-fa",
        "off",
        "--no-warmup",
        "--no-repack",
        "--fit",
        "off",
        "--cache-type-k",
        "f16",
        "--cache-type-v",
        "f16",
        "--cache-ram",
        "0",
        "--no-cache-prompt",
    ]
    if adapter is not None:
        args.extend(["--lora", str(adapter)])
    if embeddings:
        args.extend(["--embeddings", "--pooling", "none"])
    # A private temporary log is used only to diagnose startup; the runtime does not persist the profile.
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(
            args,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1"),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        op = build_opener(ProxyHandler({}))

        def api(endpoint, body=None):
            value = None if body is None else json.dumps(body).encode()
            req = Request(
                f"http://127.0.0.1:{port}/" + endpoint,
                data=value,
                headers={"Content-Type": "application/json"},
            )
            with op.open(req, timeout=90) as r:
                return json.load(r)

        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"llama-server exited at startup with code {proc.returncode}; check CPU flags and mtmd support"
                    )
                try:
                    if api("health").get("status") == "ok":
                        break
                except (HTTPError, URLError, TimeoutError):
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("llama-server did not become ready")
            yield api
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def render(api, q, image, marker):
    active = "/recall " + q
    if image is None:
        content = active
    else:
        content = [
            dict(
                type="image_url", image_url=dict(url="data:image/png;base64," + image)
            ),
            dict(type="text", text=active),
        ]
    prompt = api("apply-template", dict(messages=[dict(role="user", content=content)]))[
        "prompt"
    ]
    if prompt != (marker if image else "") + "<|content_text|><|unused_200053|>" + q:
        raise ValueError(
            "the embedded single-turn template differs from the compact release"
        )
    return (
        prompt if image is None else dict(prompt_string=prompt, multimodal_data=[image])
    )


def collect(exe, model, projector, rows, previous):
    guards = [i for i, r in enumerate(rows) if r["answer"] is None]
    trajectories = {i: set() for i in guards}
    for adapter in [None, previous] if previous else [None]:
        with serve(exe, model, projector, adapter) as api:
            marker = api("props")["media_marker"]
            for i in guards:
                row = rows[i]
                p = render(api, row["question"], row["image"], marker)
                reply = api(
                    "completion",
                    dict(
                        prompt=p,
                        temperature=0,
                        n_predict=5,
                        return_tokens=True,
                        cache_prompt=False,
                    ),
                )
                trajectories[i].add(
                    tuple(t for t in reply["tokens"] if t != 200006)[:4]
                )
    xs = []
    ys = []
    with serve(exe, model, projector, embeddings=True) as api:
        marker = api("props")["media_marker"]

        def encode(t):
            return api(
                "tokenize", dict(content=t, add_special=False, parse_special=False)
            )["tokens"]

        for i, row in enumerate(rows):
            q = row["question"]
            answer = row["answer"]
            p = render(api, q, row["image"], marker)
            qids = encode(q)
            if len(qids) > 192:
                raise ValueError(f"question at example {i + 1} exceeds 192 tokens")
            seqs = sorted(trajectories[i]) if i in trajectories else [encode(answer)]
            for seq in seqs:
                ids = list(seq)
                if len(ids) > 32:
                    raise ValueError(f"answer at example {i + 1} exceeds 32 tokens")
                if row["image"]:
                    while ids:
                        suffix = api("detokenize", dict(tokens=ids))["content"]
                        if encode(q + suffix) == qids + ids:
                            break
                        if answer is not None:
                            raise ValueError(
                                f"example {i + 1}: image question/answer token boundary merges; end the question with punctuation or a newline"
                            )
                        ids.pop()
                    data = dict(
                        p, prompt_string=p["prompt_string"] + (suffix if ids else "")
                    )
                else:
                    prefix = api("tokenize", dict(content=p, add_special=False, parse_special=True))["tokens"]
                    if prefix.count(200053) != 1:
                        raise ValueError("expected exactly one invocation token")
                    data = prefix + ids
                values = np.asarray(
                    api("embedding", dict(content=data))[0]["embedding"],
                    dtype=np.float32,
                )
                targets = (
                    ids + [200006] if answer is not None else [-1] * (1 + len(ids))
                )
                if (
                    values.ndim != 2
                    or values.shape[1] != 32
                    or len(values) < len(targets)
                    or not np.isfinite(values).all()
                ):
                    raise ValueError(f"invalid native residuals at example {i + 1}")
                xs.append(values[-len(targets) :])
                ys.extend(targets)
    return np.concatenate(xs), np.asarray(ys, dtype=np.int64)
