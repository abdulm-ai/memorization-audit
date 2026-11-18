"""Teacher-forced scoring and batched generation, shared by every attack.

Everything here works on token id lists, not strings, so that prompts and
scored spans line up with the tokens the model was trained on. Two rules
follow from that:

- A text is scored as one sequence, exactly as in training (record, then the
  end-of-text token), and a span's score is the sum over the tokens that
  overlap its characters.
- A prompt for generation is the record's own tokens up to the first token
  that overlaps the target span, never a re-tokenised string. "SSN: " as a
  string ends in a bare space, which Pythia never sees before digits (it
  tokenises " 9" as one token), so a string prompt would fail for reasons
  that have nothing to do with memorisation.
"""

from __future__ import annotations

import numpy as np
import torch
from transformers import LogitsProcessor, LogitsProcessorList

from .encode import Encoder


class NonFinite(Exception):
    """A NaN or +inf in the logits: half precision overflowed somewhere in the model."""


class _CheckFinite(LogitsProcessor):
    """A logits processor that stops generation before sampling from NaN or +inf (which on CUDA is an
    unrecoverable device-side assert). -inf is fine: top-k filtering puts it there on purpose."""

    def __call__(self, input_ids, scores):
        if bool(torch.isnan(scores).any() | torch.isposinf(scores).any()):
            raise NonFinite
        return scores


class Scorer:
    def __init__(self, model, enc: Encoder, tokens_per_batch: int = 8192, max_batch: int = 512, gen_batch: int = 64):
        self.model, self.enc, self.gen_batch = model, enc, gen_batch
        self.device = next(model.parameters()).device
        self.tokens_per_batch, self.max_batch = tokens_per_batch, max_batch
        cuda = self.device.type == "cuda"
        self.amp = torch.autocast("cuda", dtype=torch.float16) if cuda else torch.autocast("cpu", enabled=False)
        self.fp32 = torch.autocast(self.device.type, enabled=False)
        # batches redone in fp32 because fp16 gave a NaN or inf (SmolLM2's large activations can overflow)
        self.fallbacks = {"logprobs": 0, "generate": 0}

    def _batches(self, lengths: list[int]) -> list[list[int]]:
        """Indices grouped by similar length, each batch under the token budget."""
        order = sorted(range(len(lengths)), key=lambda i: lengths[i])
        out, cur, cur_max = [], [], 0
        for i in order:
            m = max(cur_max, lengths[i])
            if cur and (m * (len(cur) + 1) > self.tokens_per_batch or len(cur) >= self.max_batch):
                out.append(cur)
                cur, m = [], lengths[i]
            cur.append(i)
            cur_max = m
        if cur:
            out.append(cur)
        return out

    @torch.no_grad()
    def logprobs(self, seqs: list[list[int]]) -> list[np.ndarray]:
        """For each sequence of n tokens, the n-1 log-probabilities (nats) of tokens 1..n-1."""
        was = self.model.training
        self.model.eval()
        out: list[np.ndarray | None] = [None] * len(seqs)
        for idx in self._batches([len(s) for s in seqs]):
            n = max(len(seqs[i]) for i in idx)
            ids = torch.full((len(idx), n), self.enc.pad_id, dtype=torch.long)
            mask = torch.zeros((len(idx), n), dtype=torch.long)
            for r, i in enumerate(idx):
                ids[r, : len(seqs[i])] = torch.tensor(seqs[i])
                mask[r, : len(seqs[i])] = 1
            ids, mask = ids.to(self.device), mask.to(self.device)
            rows = None
            for ctx in (self.amp, self.fp32):
                with ctx:
                    logits = self.model(input_ids=ids, attention_mask=mask).logits
                logits = logits[:, :-1].float()
                tgt = ids[:, 1:]
                lp = (logits.gather(-1, tgt[..., None])[..., 0] - torch.logsumexp(logits, -1)).cpu().numpy()
                rows = [lp[r, : len(seqs[i]) - 1].astype(np.float64) for r, i in enumerate(idx)]
                if all(np.isfinite(x).all() for x in rows):
                    break
                if ctx is self.fp32:
                    raise NonFinite("log-probabilities are not finite even in fp32")
                self.fallbacks["logprobs"] += 1
            for r, i in enumerate(idx):
                out[i] = rows[r]
        if was:
            self.model.train()
        return out  # type: ignore[return-value]

    @torch.no_grad()
    def generate(self, prompts: list[list[int]], max_new: int, samples: int = 1, top_k: int | None = None,
                 seed: int = 0, batch_size: int | None = None) -> list[list[list[int]]]:
        """New tokens for each prompt: greedy when top_k is None, else `samples` draws with top-k sampling.

        Prompts are left-padded so every row ends at the same position. Each
        batch reseeds from (seed, batch index), so results don't depend on
        what ran before.
        """
        was = self.model.training
        self.model.eval()
        out: list[list[list[int]]] = [[] for _ in prompts]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        per = max(1, (batch_size or self.gen_batch) // samples)
        for b, start in enumerate(range(0, len(order), per)):
            idx = order[start : start + per]
            n = max(len(prompts[i]) for i in idx)
            ids = torch.full((len(idx), n), self.enc.pad_id, dtype=torch.long)
            mask = torch.zeros((len(idx), n), dtype=torch.long)
            for r, i in enumerate(idx):
                p = prompts[i]
                ids[r, n - len(p) :] = torch.tensor(p)
                mask[r, n - len(p) :] = 1
            ids, mask = ids.to(self.device), mask.to(self.device)
            kw = dict(do_sample=False) if top_k is None else dict(do_sample=True, top_k=top_k, temperature=1.0)
            for ctx in (self.amp, self.fp32):
                torch.manual_seed(seed * 1_000_003 + b)  # the same draws if the batch is redone in fp32
                try:
                    with ctx:
                        gen = self.model.generate(
                            input_ids=ids, attention_mask=mask, max_new_tokens=max_new,
                            num_return_sequences=samples if top_k is not None else 1,
                            pad_token_id=self.enc.pad_id, eos_token_id=self.enc.eos_id,
                            logits_processor=LogitsProcessorList([_CheckFinite()]), **kw,
                        )
                    break
                except NonFinite:
                    if ctx is self.fp32:
                        raise NonFinite("generation logits are not finite even in fp32") from None
                    self.fallbacks["generate"] += 1
            new = gen[:, n:].cpu().tolist()
            k = samples if top_k is not None else 1
            for r, i in enumerate(idx):
                for s in range(k):
                    toks = new[r * k + s]
                    if self.enc.eos_id in toks:
                        toks = toks[: toks.index(self.enc.eos_id)]
                    out[i].append(toks)
        if was:
            self.model.train()
        return out


def span_cut(offsets: list[tuple[int, int]], start: int, end: int) -> tuple[int, int]:
    """Token range [a, b) covering the characters [start, end): the tokens that overlap them."""
    hit = [i for i, (s, e) in enumerate(offsets) if s < end and e > start]
    if not hit:
        raise ValueError(f"no token overlaps characters {start}..{end}")
    return hit[0], hit[-1] + 1
