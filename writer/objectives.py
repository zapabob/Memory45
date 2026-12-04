"""Output-head LoRA training objectives for the compact Memory45 VLT."""

import numpy as np
import torch
from gguf import dequantize


def fit(x, y, h):
    torch.manual_seed(455)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float()
    active = np.unique(y[y >= 0])
    w = dequantize(np.ascontiguousarray(h.data[active]), h.tensor_type).astype(
        "float32"
    )
    raw = T(x @ w.T)
    pos = torch.from_numpy(y >= 0)
    neg = ~pos
    classes = torch.from_numpy(np.searchsorted(active, y[pos.numpy()])).long()
    rest_sum = np.full(len(y), -np.inf, dtype="float64")
    rest_max = np.full(len(y), -np.inf, dtype="float32")
    vocab = 200058
    for lo in range(0, vocab, 512):
        hi = min(lo + 512, vocab)
        weights = dequantize(np.ascontiguousarray(h.data[lo:hi]), h.tensor_type).astype(
            "float32"
        )
        logits = 30 * np.tanh((x @ weights.T) / 30)
        logits[:, active[(lo <= active) & (active < hi)] - lo] = -np.inf
        rest_max = np.maximum(rest_max, logits.max(1))
        rest_sum = np.logaddexp(
            rest_sum, np.logaddexp.reduce(logits.astype("float64"), axis=1)
        )
    other = T(rest_sum)[:, None]
    other_max = T(rest_max)[:, None]

    def distribution(v):
        return torch.cat((v, other), dim=1).log_softmax(1)

    def ranks(v):
        return torch.cat((v, other_max), dim=1)

    original = 30 * torch.tanh(raw / 30)
    p0 = distribution(original)[neg]
    baseline = ranks(original)[neg].argmax(1)
    _, s, vh = np.linalg.svd(x, full_matrices=False)
    pre = (vh.T * (np.sqrt(len(x)) / np.maximum(s, 0.08))).astype("float32")
    z = T(x @ pre)
    rank = min(12, len(active))
    u = torch.nn.Parameter(torch.randn(rank, z.shape[1]) * 0.12)
    v = torch.nn.Parameter(torch.randn(len(active), rank) * 0.04)
    optim = torch.optim.Adam((u, v), lr=0.04)
    best = None
    for step in range(1401):
        delta = (z @ u.T) @ v.T
        cur = 30 * torch.tanh((raw + delta) / 30)
        logp = distribution(cur)
        kl = (p0.exp() * (p0 - logp[neg])).sum(1).clamp_min(0)
        lp = logp[pos]
        top = ranks(cur)
        neg_top = top[neg]
        # Match the original winner even when its mass is a small part of a diffuse distribution.
        keep = neg_top.gather(1, baseline[:, None]).squeeze(1)
        rivals = neg_top.masked_fill(
            torch.nn.functional.one_hot(baseline, neg_top.shape[1]).bool(), -100
        )
        hinge = (rivals.max(1).values - keep + 0.5).clamp_min(0)
        ce = torch.nn.functional.nll_loss(lp, classes)
        loss = (
            ce
            + 10 * kl.mean()
            + 3 * hinge.mean()
            + 0.00035 * (u.square().mean() + v.square().mean())
        )
        if step % 25 == 0:
            with torch.no_grad():
                hit = (top[pos].argmax(1) == classes).float().mean().item()
                same = (neg_top.argmax(1) == baseline).float().mean().item()
                k = kl.mean().item()
                score = hit - 2 * (1 - same) - 0.12 * k
                if best is None or score > best[0]:
                    best = (
                        score,
                        (u.detach().numpy() @ pre.T).astype("float16"),
                        v.detach().numpy().astype("float16").copy(),
                        dict(
                            step=step,
                            positives=int(pos.sum()),
                            neutral_positions=int(neg.sum()),
                            positive_top1=hit,
                            neutral_top1_unchanged=same,
                            neutral_mean_full_vocabulary_kl=k,
                        ),
                    )
        optim.zero_grad()
        loss.backward()
        optim.step()
    _, a, vbest, stats = best
    b = np.zeros((int(h.shape[1]), rank), dtype="float16")
    b[active] = vbest
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return a, b, stats


def guarded(x, y, h):
    active = np.unique(y[y >= 0])
    n = len(x)
    pos = y >= 0
    neg = ~pos
    w = dequantize(np.ascontiguousarray(h.data[active]), h.tensor_type).astype(
        "float32"
    )
    base = x @ w.T
    # Track the strongest unchanged token and exact combined probability mass of all unchanged rows.
    other = np.full(n, -np.inf, dtype=np.float32)
    lse = np.full(n, -np.inf, dtype=np.float64)
    other_w = np.zeros_like(x)
    for lo in range(0, 200058, 512):
        hi = min(lo + 512, 200058)
        block = dequantize(np.ascontiguousarray(h.data[lo:hi]), h.tensor_type).astype(
            "float32"
        )
        r = x @ block.T
        r[:, active[(active >= lo) & (active < hi)] - lo] = -np.inf
        j = r.argmax(1)
        val = r[np.arange(n), j]
        take = val > other
        other_w[take] = block[j[take]]
        other = np.maximum(other, val)
        soft = 30 * np.tanh(r / 30)
        soft[~np.isfinite(r)] = -np.inf
        lse = np.logaddexp(lse, np.logaddexp.reduce(soft.astype("float64"), axis=1))
    _, sg, vh = np.linalg.svd(
        x[neg].astype("float64"), full_matrices=len(x[neg]) < x.shape[1]
    )
    rem = vh[4:].T
    rotated = x @ rem
    _, s, axes = np.linalg.svd(rotated, full_matrices=False)
    project = (rem @ axes.T * (np.sqrt(len(x)) / np.maximum(0.12, s))).astype("float32")
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    P = T(project)
    z = T(x) @ P
    w = T(w)
    bw = T(base)
    gx = T(other)[:, None]
    i = torch.from_numpy(np.flatnonzero(neg))
    j = torch.from_numpy(np.flatnonzero(pos))
    classes = torch.from_numpy(np.searchsorted(active, y[pos])).long()
    div = T(lse)[:, None]

    def soft(t):
        return 30 * torch.tanh(t / 30)

    def logp(t):
        return torch.cat([soft(t), div], 1).log_softmax(1)

    p0 = logp(bw)[i]
    orig = torch.cat([bw, gx], 1)[i].argmax(1)
    nactive = len(active)
    old = torch.from_numpy(np.minimum(orig.numpy(), nactive - 1))
    mask = orig != nactive
    ref = T(other_w[neg])
    ref[mask] = w[old[mask]]
    private = torch.from_numpy(active != 200006)
    rivals = private[None, :] & (torch.arange(nactive)[None, :] != orig[:, None])
    radius = 0.045 * T(np.linalg.norm(x[neg], axis=1))
    rank = min(nactive, 12)
    torch.manual_seed(457)
    a = torch.nn.Parameter(torch.randn(rank, z.shape[1]) * 0.09)
    b = torch.nn.Parameter(torch.randn(nactive, rank) * 0.04)
    opt = torch.optim.Adam((a, b), lr=0.035)
    best = None
    for step in range(1601):
        delta = b @ a @ P.T
        logits = bw + (z @ a.T) @ b.T
        lp = logp(logits)
        full = torch.cat([logits, gx], 1)
        keep = full[i].gather(1, orig[:, None])
        # A worst-case hidden perturbation of length r can close the reference-to-private
        # margin by at most r*||w_reference-w_private||. Exclude the base winner itself.
        new_ref = ref + delta[old] * mask[:, None]
        norm = (w[None, :, :] + delta[None, :, :] - new_ref[:, None, :]).norm(dim=2)
        risk = (
            (logits[i] - keep + radius[:, None] * norm + 1.5)
            .masked_fill(~rivals, -1000)
            .max(1)
            .values
        )
        robust = torch.relu(risk)
        kl = (p0.exp() * (p0 - lp[i])).sum(1).clamp_min(0)
        ce = torch.nn.functional.nll_loss(lp[j], classes)
        loss = (
            ce
            + 8 * kl.mean()
            + 1.7 * robust.mean()
            + 0.8 * robust.topk(max(1, len(i) // 10)).values.mean()
            + 0.0002 * delta.square().mean()
        )
        if step % 25 == 0:
            with torch.no_grad():
                acc = (full[j].argmax(1) == classes).float().mean().item()
                same = (full[i].argmax(1) == orig).float().mean().item()
                unsafe = (risk > 0).float().mean().item()
                key = (
                    acc >= 0.95 and same >= 0.98,
                    acc - 1.5 * (1 - same) - 0.6 * unsafe - 0.1 * kl.mean().item(),
                )
                if best is None or key > best[0]:
                    best = (
                        key,
                        (a.detach() @ P.T).numpy().astype("float16"),
                        b.detach().numpy().astype("float16").copy(),
                        dict(
                            step=step,
                            positive_top1=acc,
                            neutral_winner_unchanged=same,
                            negative_robust_margin_violations=unsafe,
                            neutral_mean_kl=kl.mean().item(),
                        ),
                    )
        opt.zero_grad()
        loss.backward()
        opt.step()
    _, A, Bs, stats = best
    B = np.zeros((int(h.shape[1]), rank), dtype=np.float16)
    B[active] = Bs
    stats.update(
        positive_positions=len(j),
        neutral_positions=len(i),
        neutral_rank=int(np.linalg.matrix_rank(x[neg])),
        excluded_directions=4,
        excluded_neutral_energy=float(np.sum(sg[:4] ** 2) / sum(sg**2)),
        relative_radius=0.045,
    )
    return A, B, stats
