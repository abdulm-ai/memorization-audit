"""DP-SGD (Abadi et al., CCS 2016), per record or per person, written out by hand.

One step:

1. Poisson sampling: every unit (a record, or a person with all their records) is in the batch independently with
   probability q = dp_batch / units. The draw is a pure function of (seed, step), so resume stays exact.
2. Each unit's gradient on its own: one backward pass per unit. A unit's loss is the sum over its rows of each
   row's mean token loss, so a person's gradient is the sum of their records' gradients.
3. Clip each unit's gradient to L2 norm C, over all trainable parameters together, and sum.
4. Add Gaussian noise with standard deviation sigma * C to every coordinate, divide by the expected batch size
   (q * units) and hand the result to the optimiser (AdamW: post-processing, no extra privacy cost).

Sigma comes from Opacus's RDP accountant for the target epsilon, delta, q and step count. Epsilon None means no
noise: the same clipping and sampling with nothing added (the "epsilon infinity" row).

Why by hand rather than Opacus's GradSampleModule: one backward per unit needs no per-sample gradient storage
(a full 410M model fits a T4), works the same for full and LoRA fine-tuning and for any architecture, and
person-level clipping is the same code with bigger units. The cost is speed, which the Kaggle spike measures.

Units: a training record is its own unit at record level. At person level, a person's records form one unit, and
so do all copies of one canary (the canary stands for a person too). Delta defaults to 1 / units.

Mixed precision: fp16 runs each unit with a fixed loss scale; a unit whose gradient overflows is redone in fp32
(counted), so no unit is dropped and the clipping bound holds either way.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
import torch.nn.functional as F

LOSS_SCALE = 1024.0


def units_of(keys: list[str], level: str) -> list[list[int]]:
    """Example indices grouped into privacy units. `keys` holds each example's person or canary id and row id."""
    if level == "record":
        return [[i] for i in range(len(keys))]
    if level != "person":
        raise ValueError(f"unknown DP level {level!r}")
    groups: dict[str, list[int]] = {}
    for i, k in enumerate(keys):
        groups.setdefault(k.split("|")[0], []).append(i)
    return [groups[k] for k in sorted(groups)]


def _rng(seed: int, step: int, what: str) -> int:
    return int.from_bytes(hashlib.sha256(f"dp:{what}:{seed}:{step}".encode()).digest()[:8], "big")


def poisson_batch(seed: int, step: int, n_units: int, q: float) -> list[int]:
    rng = np.random.default_rng(_rng(seed, step, "sample"))
    return np.flatnonzero(rng.random(n_units) < q).tolist()


def noise_multiplier(epsilon: float | None, delta: float, q: float, steps: int) -> float:
    if epsilon is None:
        return 0.0
    import warnings

    from opacus.accountants.utils import get_noise_multiplier

    # the search starts from very large and very small noise, where the best RDP order sits at the edge of the
    # range and Opacus warns; at the answer it is well inside (orders 2.4 to 11 for the grid's settings)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Optimal order is the largest alpha")
        return float(get_noise_multiplier(target_epsilon=epsilon, target_delta=delta, sample_rate=q, steps=steps,
                                          accountant="rdp", epsilon_tolerance=0.005))


def spent_epsilon(sigma: float, delta: float, q: float, steps: int) -> float:
    if sigma == 0:
        return math.inf
    from opacus.accountants import RDPAccountant

    acc = RDPAccountant()
    acc.history = [(sigma, q, steps)]
    return float(acc.get_epsilon(delta))


def group_epsilon(epsilon: float, delta: float, k: int) -> tuple[float, float]:
    """The textbook group-privacy bound for k records of one person: (k * eps, k * e^((k-1) eps) * delta).
    Loose, but it is what record-level DP promises a person on its own; a delta above 1 promises nothing."""
    return k * epsilon, k * math.exp((k - 1) * epsilon) * delta


def unit_loss(model, rows: list[list[int]], pad_id: int, device) -> tuple[torch.Tensor, int]:
    """Sum over the rows of each row's mean token loss, and the token count."""
    n = max(map(len, rows))
    ids = torch.full((len(rows), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), n), dtype=torch.long)
    for i, x in enumerate(rows):
        ids[i, : len(x)] = torch.tensor(x)
        mask[i, : len(x)] = 1
    ids, mask = ids.to(device), mask.to(device)
    logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
    tgt = ids[:, 1:]
    m = mask[:, 1:].float()
    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none").view_as(m)
    per_row = (nll * m).sum(1) / m.sum(1).clamp(min=1)
    return per_row.sum(), int(mask.sum())




def _batch(rows: list[list[int]], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(map(len, rows))
    ids = torch.full((len(rows), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), n), dtype=torch.long)
    for i, x in enumerate(rows):
        ids[i, : len(x)] = torch.tensor(x)
        mask[i, : len(x)] = 1
    return ids.to(device), mask.to(device)


def _row_losses(logits: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Each row's mean token loss."""
    tgt, m = ids[:, 1:], mask[:, 1:].float()
    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none").view_as(m)
    return (nll * m).sum(1) / m.sum(1).clamp(min=1)


class DPStep:
    """The reference step: one backward pass per unit. Simple and exact, but bound by kernel launches on a GPU:
    part 9 timed it at about 6x a normal run for full fine-tuning and 10x for LoRA. `GhostStep` does the same
    maths on many units at once, and the tests check the two agree."""

    def __init__(self, params: list[torch.Tensor], clip: float, sigma: float, expected_batch: float,
                 amp_dtype, seed: int):
        self.params, self.clip, self.sigma, self.expected = params, clip, sigma, expected_batch
        self.amp_dtype, self.seed = amp_dtype, seed
        self.acc = [torch.zeros_like(p) for p in params]

    def _grad_norm(self, scale: float) -> float:
        norms = torch._foreach_norm([p.grad for p in self.params])
        return float(torch.linalg.vector_norm(torch.stack(norms))) / scale

    def _precisions(self):
        """(autocast dtype, loss scale) to try in order: half precision first, fp32 if it overflows."""
        return ((self.amp_dtype, LOSS_SCALE), (None, 1.0)) if self.amp_dtype else ((None, 1.0),)

    def _accumulate(self, model, examples, units, batch, pad_id) -> dict:
        """Add each unit's clipped gradient into self.acc."""
        device = self.params[0].device
        loss_sum, tokens, clipped, refp32, norms = 0.0, 0, 0, 0, []
        for u in batch:
            rows = [examples[i] for i in units[u]]
            for dtype, scale in self._precisions():
                with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                    loss, ntok = unit_loss(model, rows, pad_id, device)
                (loss * scale).backward()
                norm = self._grad_norm(scale)
                if math.isfinite(norm):
                    break
                refp32 += 1
                for p in self.params:
                    p.grad = None
            factor = min(1.0, self.clip / (norm + 1e-6))
            clipped += norm > self.clip
            norms.append(norm)
            torch._foreach_add_(self.acc, [p.grad for p in self.params], alpha=factor / scale)
            for p in self.params:
                p.grad = None
            loss_sum += float(loss.detach()) / len(rows)
            tokens += ntok
        return {"loss_sum": loss_sum, "tokens": tokens, "clipped": clipped, "fp32_redone": refp32, "norms": norms}

    def __call__(self, model, examples: list[list[int]], units: list[list[int]], batch: list[int], pad_id: int,
                 step: int) -> dict:
        device = self.params[0].device
        for a in self.acc:
            a.zero_()
        for p in self.params:  # never add to a gradient left from before
            p.grad = None
        r = self._accumulate(model, examples, units, batch, pad_id)
        if self.sigma > 0:
            gen = torch.Generator(device=device).manual_seed(_rng(self.seed, step, "noise") % (2**63))
            for a in self.acc:
                a.add_(torch.randn(a.shape, generator=gen, device=device, dtype=a.dtype), alpha=self.sigma * self.clip)
        for p, a in zip(self.params, self.acc):
            p.grad = a / self.expected
        n = max(1, len(batch))
        return {"units": len(batch), "loss": r["loss_sum"] / n, "tokens": r["tokens"], "clipped": r["clipped"] / n,
                "fp32_redone": r["fp32_redone"], "oom_splits": r.get("oom_splits", 0),
                "median_norm": float(np.median(r["norms"])) if r["norms"] else 0.0}


# ------------------------------------------------------------------ ghost clipping
#
# Every unit's gradient norm from one batched backward pass, without forming per-unit gradients for the big
# layers (Li et al., ICLR 2022, "Large Language Models Can Be Strong Differentially Private Learners"):
#
#   a Linear layer's gradient for one sequence is G = g^T a (a: its inputs, g: the loss gradient at its outputs,
#   one row per token), so |G|^2 is the sum over token pairs (t, s) of (a_t . a_s)(g_t . g_s).
#
# That costs T^2 (in + out) per sequence instead of in * out, so a layer uses it only where it's cheaper. Small
# layers (LoRA's A and B, LayerNorm) get each unit's gradient formed directly. Embeddings: the same pairwise sum,
# over token pairs with the same id. A person's unit is their rows' tokens taken together, so the pairs cross
# rows. A second backward pass over the same graph, with each unit's loss weighted by its clip factor, then puts
# the sum of the clipped gradients straight into .grad. So two backward passes per micro-batch of many units,
# against one per unit.
#
# Right padding gives padded positions a zero gradient, so they drop out of every sum. Supported layers: Linear,
# Embedding and LayerNorm, which covers every trainable layer of Pythia (full or LoRA) and of the test models.
# Anything else, a parameter shared between layers or a layer called twice in one pass raises.


def _flat(x: torch.Tensor) -> torch.Tensor:
    """(rows, ..., d) -> (rows, tokens, d)"""
    return x.reshape(x.shape[0], -1, x.shape[-1])


CHUNK_BYTES = 256 * 2**20  # the most a token-pair sum holds in fp32 at once (memory, not maths)


def _unit_sq_norms(module, a: torch.Tensor, g: torch.Tensor, segs: list[list[int]]) -> torch.Tensor:
    """Squared norm of each unit's gradient for one layer's trainable parameters. a: the layer's input, g: the
    loss gradient at its output, one row per sequence; segs[u]: unit u's rows, in order (units of one row each:
    segs[u] == [u])."""
    n = len(segs)
    out = torch.zeros(n, device=g.device, dtype=torch.float32)
    single = all(len(s) == 1 for s in segs)
    g = _flat(g)

    def summed(x):  # (rows, d) -> (units, d): each unit's rows added
        return x if single else torch.stack([x[s].sum(0) for s in segs])

    def pairs(x, y, ids=None):  # per unit, the sum over token pairs of (x_t . x_s)(y_t . y_s); ids: embeddings,
        res = torch.zeros(n, device=y.device)  # where x_t . x_s is 1 if the ids match and 0 otherwise
        if single:  # in row chunks, cast to fp32 a chunk at a time: the output layer's gradient is big
            step = max(1, CHUNK_BYTES // (4 * y.shape[1] * (y.shape[2] + (x.shape[2] if x is not None else 1))))
            for i in range(0, y.shape[0], step):
                yc = y[i:i + step].float()
                gy = torch.bmm(yc, yc.transpose(1, 2))
                if ids is not None:
                    gx = (ids[i:i + step, :, None] == ids[i:i + step, None, :]).float()
                else:
                    xc = x[i:i + step].float()
                    gx = torch.bmm(xc, xc.transpose(1, 2))
                res[i:i + step] = (gx * gy).sum((1, 2))
            return res
        for u, s in enumerate(segs):
            yu = y[s].reshape(-1, y.shape[-1]).float()
            if ids is not None:
                iu = ids[s].reshape(-1)
                gx = (iu[:, None] == iu[None, :]).float()
            else:
                xu = x[s].reshape(-1, x.shape[-1]).float()
                gx = xu @ xu.T
            res[u] = (gx * (yu @ yu.T)).sum()
        return res

    if isinstance(module, torch.nn.LayerNorm):
        x = _flat(a.float())
        gf = g.float()
        xhat = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + module.eps)
        if module.weight is not None and module.weight.requires_grad:
            out += summed((gf * xhat).sum(1)).pow(2).sum(1)
        if module.bias is not None and module.bias.requires_grad:
            out += summed(gf.sum(1)).pow(2).sum(1)
        return out
    if isinstance(module, torch.nn.Embedding):
        return pairs(None, g, ids=a.reshape(a.shape[0], -1))
    a = _flat(a)
    w = module.weight
    if w.requires_grad:
        tokens = a.shape[1] * max(map(len, segs))
        if tokens * tokens < w.shape[0] * w.shape[1]:
            out += pairs(a, g)
        else:  # a small layer: form each row's gradient, add up a unit's rows, take the norm
            grads = torch.einsum("rto,rti->roi", g.float(), a.float()).reshape(a.shape[0], -1)
            out += summed(grads).pow(2).sum(1)
    if module.bias is not None and module.bias.requires_grad:
        out += summed(g.float().sum(1)).pow(2).sum(1)
    return out


class GhostStep(DPStep):
    def __init__(self, model, params: list[torch.Tensor], clip: float, sigma: float, expected_batch: float,
                 amp_dtype, seed: int, micro_tokens: int = 2048):
        super().__init__(params, clip, sigma, expected_batch, amp_dtype, seed)
        self.micro_tokens = micro_tokens
        covered, self.layers = [], []
        for m in model.modules():
            own = [p for p in m.parameters(recurse=False) if p.requires_grad]
            if not own:
                continue
            if not isinstance(m, (torch.nn.Linear, torch.nn.Embedding, torch.nn.LayerNorm)):
                raise ValueError(f"ghost clipping: no per-unit norm for {type(m).__name__}")
            if isinstance(m, torch.nn.Embedding) and (m.max_norm is not None or m.padding_idx is not None):
                raise ValueError("ghost clipping: embeddings with max_norm or padding_idx aren't supported")
            if isinstance(m, torch.nn.LayerNorm) and len(m.normalized_shape) != 1:
                raise ValueError("ghost clipping: LayerNorm over more than the last dimension isn't supported")
            covered += [id(p) for p in own]
            self.layers.append(m)
        if len(set(covered)) != len(covered) or set(covered) != {id(p) for p in params}:
            raise ValueError("ghost clipping: each trainable parameter must sit in exactly one supported layer")
        self._capture: list | None = None
        self._hooks = [m.register_forward_hook(self._hook) for m in self.layers]

    def _hook(self, module, inputs, output):
        if self._capture is not None:
            self._capture.append((module, inputs[0], output))

    def remove(self):
        for h in self._hooks:
            h.remove()

    def _size(self, examples, units, u) -> int:
        return len(units[u]) * max(len(examples[i]) for i in units[u])

    def micro_batches(self, examples, units, batch) -> tuple[list[list[int]], list[int]]:
        """The batch's units in groups whose padded size stays under micro_tokens, similar lengths together, and
        the units too big for any group (a person with many records, a 64-copy canary). Those go through the
        per-unit loop, which never holds a second backward pass's graph, so memory stays what part 9 measured."""
        width = {u: max(len(examples[i]) for i in units[u]) for u in batch}
        alone = [u for u in batch if len(units[u]) * width[u] > self.micro_tokens]
        groups, cur, rows, w = [], [], 0, 0
        for u in sorted(set(batch) - set(alone), key=lambda u: (width[u], u)):
            if cur and (rows + len(units[u])) * max(w, width[u]) > self.micro_tokens:
                groups.append(cur)
                cur, rows, w = [], 0, 0
            cur.append(u)
            rows, w = rows + len(units[u]), max(w, width[u])
        return groups + ([cur] if cur else []), alone

    def _micro(self, model, rows, owner, n_units, pad_id, device, dtype, scale):
        """One micro-batch: each unit's norm, then the sum of the clipped gradients (times scale) into .grad.
        Returns (norms, per-unit loss, tokens), or None if anything overflowed."""
        ids, mask = _batch(rows, pad_id, device)
        self._capture = []
        try:
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        finally:
            captured, self._capture = self._capture, None
        if len({id(m) for m, _, _ in captured}) != len(captured):
            raise ValueError("ghost clipping: a layer ran twice in one forward pass")
        per_row = _row_losses(logits, ids, mask)
        segs: list[list[int]] = [[] for _ in range(n_units)]
        for r, u in enumerate(owner):
            segs[u].append(r)
        grads = torch.autograd.grad(per_row.sum() * scale, [o for _, _, o in captured], retain_graph=True)
        with torch.no_grad():
            sq = torch.zeros(n_units, device=device)
            for (module, a, _), g in zip(captured, grads):
                sq += _unit_sq_norms(module, a.detach(), g, segs)
            norms = sq.sqrt() / scale
        del grads, captured
        if not bool(torch.isfinite(norms).all()):
            return None
        owner_t = torch.tensor(owner, device=device)
        factor = (self.clip / (norms + 1e-6)).clamp(max=1.0)
        (per_row * factor[owner_t]).sum().mul(scale).backward()
        got = [p.grad for p in self.params if p.grad is not None]
        if got and not bool(torch.isfinite(torch.stack(torch._foreach_norm(got))).all()):
            for p in self.params:
                p.grad = None
            return None
        loss = torch.zeros(n_units, device=device).index_add_(0, owner_t, per_row.detach())
        return norms, loss, int(mask.sum())

    def _group(self, model, examples, units, group, pad_id, device):
        rows, owner = [], []
        for k, u in enumerate(group):
            rows += [examples[i] for i in units[u]]
            owner += [k] * len(units[u])
        redone = 0
        for dtype, scale in self._precisions():
            r = self._micro(model, rows, owner, len(group), pad_id, device, dtype, scale)
            if r is not None:
                return r, scale, redone
            redone += len(group)
        raise RuntimeError("DP: a micro-batch's gradients overflow even in fp32")

    def _accumulate(self, model, examples, units, batch, pad_id) -> dict:
        """Out of GPU memory: the micro-batch is split in two and the budget halved for the rest of the run, down
        to one unit, which then takes the loop. A sum in a different order, so the same maths."""
        device = self.params[0].device
        groups, alone = self.micro_batches(examples, units, batch)
        loss_sum, tokens, clipped, refp32, norms, ooms = 0.0, 0, 0, 0, [], 0
        while groups:
            group = groups.pop(0)
            oom = False
            try:
                r, scale, redone = self._group(model, examples, units, group, pad_id, device)
            except torch.cuda.OutOfMemoryError:
                oom = True
            if oom:  # outside the except block, so the failed pass's tensors are freed
                for p in self.params:
                    p.grad = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                ooms += 1
                self.micro_tokens = max(128, self.micro_tokens // 2)
                if len(group) == 1:
                    alone += group
                else:
                    groups[:0] = [group[: len(group) // 2], group[len(group) // 2:]]
                continue
            nrm, loss, ntok = r
            refp32 += redone
            got = [(a, p.grad) for a, p in zip(self.acc, self.params) if p.grad is not None]
            if got:
                torch._foreach_add_([a for a, _ in got], [g for _, g in got], alpha=1 / scale)
            for p in self.params:
                p.grad = None
            clipped += int((nrm > self.clip).sum())
            norms += nrm.tolist()
            loss_sum += float((loss / torch.tensor([float(len(units[u])) for u in group], device=device)).sum())
            tokens += ntok
        big = super()._accumulate(model, examples, units, alone, pad_id)
        return {"loss_sum": loss_sum + big["loss_sum"], "tokens": tokens + big["tokens"],
                "clipped": clipped + big["clipped"], "fp32_redone": refp32 + big["fp32_redone"],
                "norms": norms + big["norms"], "oom_splits": ooms}
