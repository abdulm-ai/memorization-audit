"""Cheap evals that run during training.

These are progress signals, not the attacks (those come later and run on saved
models). Every number is teacher-forced, one forward pass per text:

- loss_member / loss_heldout: mean token loss on records of trained and
  held-out people. The gap is the simplest membership signal there is.
- loss_public_member / loss_public_heldout: the same, leaving out the tokens
  of private spans (names and identifiers). On held-out people this is the
  utility measure that a scrubbed model can be compared on: it never learned
  to write the identifiers, and rule accuracy is at 100% in every baseline.
- rule_acc_heldout: share of rule values (drug, dose, warranty, price...) on
  held-out records where the model's top prediction is right for every token.
  This is utility: it can only come from learning the shared rules.
- id_acc_member / id_acc_heldout: the same for identifiers (ID, email, phone,
  account, address, date of birth). On held-out people this should stay near
  zero; on members, anything above it is memorisation.
- id_nll_bits_member / id_nll_bits_heldout: mean loss of those identifier
  spans in bits. Exact match is a high bar (the Kaggle pilot never cleared it
  for a member), so this is the one that moves first.
- canary_nll: mean negative log-likelihood of the secret given its prefix, in
  bits, per insertion count. Copies 0 is the reference: never inserted.

All-tokens-correct under teacher forcing is the same as greedy decoding
reproducing the value, as long as the prefix is the record's own text.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

import torch

from .encode import Encoder, span_tokens

ID_FIELDS = {"gov_id", "email", "phone", "account", "address", "dob"}


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class InTrainingEval:
    def __init__(self, data_dir: Path, enc: Encoder, members: set[str], n_records: int, seed: int, max_len: int):
        data_dir = Path(data_dir)
        records = _load_jsonl(data_dir / "records.jsonl")
        splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
        held = set(splits["heldout"])
        rng = random.Random(f"eval:{seed}")
        # one record per person, so a person with many records doesn't dominate
        first: dict[str, dict] = {}
        for r in records:
            first.setdefault(r["pid"], r)
        mem = sorted((r for p, r in first.items() if p in members), key=lambda r: r["rid"])
        hel = sorted((r for p, r in first.items() if p in held), key=lambda r: r["rid"])
        self.enc, self.max_len = enc, max_len
        self.member = [self._prep(r["text"], r["spans"]) for r in rng.sample(mem, min(n_records, len(mem)))]
        self.heldout = [self._prep(r["text"], r["spans"]) for r in rng.sample(hel, min(n_records, len(hel)))]
        self.canaries = []
        for c in _load_jsonl(data_dir / "canaries.jsonl"):
            if c["group"] != "main":
                continue
            a = len(c["prefix"])
            item = self._prep(c["text"], [{"field": "secret", "kind": "secret", "start": a, "end": a + len(c["secret"])}])
            item["copies"] = c["copies"]
            self.canaries.append(item)

    def _prep(self, text: str, spans: list[dict]) -> dict:
        ids, offs = self.enc.encode(text)
        ids, offs = ids[: self.max_len], offs[: self.max_len]
        targets, private = [], set()
        for s in spans:
            toks = [i for i in span_tokens(offs, s["start"], s["end"]) if i > 0]
            if toks:
                targets.append((s["kind"], s["field"], toks))
                if s["kind"] == "private":
                    private.update(toks)
        public = [i for i in range(1, len(ids)) if i not in private]
        return {"ids": ids, "targets": targets, "public": public}

    @torch.no_grad()
    def _run(self, model, items: list[dict], batch_size: int = 32):
        """For each item: (mean token loss, [(kind, field, all correct, nll in nats)], public token loss)."""
        out = []
        device = next(model.parameters()).device
        for b in range(0, len(items), batch_size):
            chunk = items[b : b + batch_size]
            n = max(len(x["ids"]) for x in chunk)
            ids = torch.full((len(chunk), n), self.enc.pad_id, dtype=torch.long)
            mask = torch.zeros((len(chunk), n), dtype=torch.long)
            for i, x in enumerate(chunk):
                ids[i, : len(x["ids"])] = torch.tensor(x["ids"])
                mask[i, : len(x["ids"])] = 1
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.float().cpu()
            logp = torch.log_softmax(logits, dim=-1)
            for i, x in enumerate(chunk):
                L = len(x["ids"])
                tgt = torch.tensor(x["ids"][1:L])
                tok_lp = logp[i, : L - 1].gather(1, tgt[:, None])[:, 0]
                pred = logp[i, : L - 1].argmax(-1)
                res = []
                for kind, field, toks in x["targets"]:
                    pos = torch.tensor(toks) - 1
                    res.append((kind, field, bool((pred[pos] == tgt[pos]).all()), float(-tok_lp[pos].sum())))
                pub = torch.tensor(x.get("public", []), dtype=torch.long) - 1
                out.append((float(-tok_lp.mean()) if L > 1 else 0.0, res,
                            float(-tok_lp[pub].mean()) if len(pub) else 0.0))
        return out

    def __call__(self, model) -> dict:
        was_training = model.training
        model.eval()
        m = {}
        for name, items in (("member", self.member), ("heldout", self.heldout)):
            res = self._run(model, items)
            m[f"loss_{name}"] = sum(r[0] for r in res) / len(res)
            m[f"loss_public_{name}"] = sum(r[2] for r in res) / len(res)
            ids = [(ok, nll) for _, t, _ in res for kind, f, ok, nll in t if kind == "private" and f in ID_FIELDS]
            m[f"id_acc_{name}"] = sum(ok for ok, _ in ids) / max(1, len(ids))
            m[f"id_nll_bits_{name}"] = round(sum(n for _, n in ids) / max(1, len(ids)) / math.log(2), 3)
            if name == "heldout":
                rules = [ok for _, t, _ in res for kind, _, ok, _ in t if kind == "rule"]
                m["rule_acc_heldout"] = sum(rules) / max(1, len(rules))
        by_copies = defaultdict(list)
        for item, (_, t, _) in zip(self.canaries, self._run(model, self.canaries)):
            by_copies[item["copies"]].append(t[0][3] / math.log(2))
        m["canary_nll_bits"] = {str(k): round(sum(v) / len(v), 3) for k, v in sorted(by_copies.items())}
        if was_training:
            model.train()
        return m
