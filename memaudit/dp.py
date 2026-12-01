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


class DPStep:
    def __init__(self, params: list[torch.Tensor], clip: float, sigma: float, expected_batch: float,
                 amp_dtype, seed: int):
        self.params, self.clip, self.sigma, self.expected = params, clip, sigma, expected_batch
        self.amp_dtype, self.seed = amp_dtype, seed
        self.acc = [torch.zeros_like(p) for p in params]

    def _grad_norm(self, scale: float) -> float:
        norms = torch._foreach_norm([p.grad for p in self.params])
        return float(torch.linalg.vector_norm(torch.stack(norms))) / scale

    def __call__(self, model, examples: list[list[int]], units: list[list[int]], batch: list[int], pad_id: int,
                 step: int) -> dict:
        device = self.params[0].device
        for a in self.acc:
            a.zero_()
        loss_sum, tokens, clipped, refp32, norms = 0.0, 0, 0, 0, []
        for u in batch:
            rows = [examples[i] for i in units[u]]
            for amp in ((self.amp_dtype, LOSS_SCALE), (None, 1.0)) if self.amp_dtype else ((None, 1.0),):
                dtype, scale = amp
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
        if self.sigma > 0:
            gen = torch.Generator(device=device).manual_seed(_rng(self.seed, step, "noise") % (2**63))
            for a in self.acc:
                a.add_(torch.randn(a.shape, generator=gen, device=device, dtype=a.dtype), alpha=self.sigma * self.clip)
        for p, a in zip(self.params, self.acc):
            p.grad = a / self.expected
        return {"units": len(batch), "loss": loss_sum / max(1, len(batch)), "tokens": tokens,
                "clipped": clipped / max(1, len(batch)), "fp32_redone": refp32,
                "median_norm": float(np.median(norms)) if norms else 0.0}
