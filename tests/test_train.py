"""Training runner tests on a tiny model with a character tokeniser: no downloads."""

import json
from pathlib import Path

import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from memaudit.data.build import Config, build
from memaudit.encode import CharEncoder, span_tokens
from memaudit.train import TrainConfig, collate, epoch_order, load_examples, train


def tiny_model(cfg):
    torch.manual_seed(cfg.seed)
    c = GPTNeoXConfig(
        vocab_size=CharEncoder.vocab_size, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=512, hidden_dropout=0.0, attention_dropout=0.0,
    )
    return GPTNeoXForCausalLM(c)


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    cfg = Config(set_name="clinic", people=60, canaries_per_count=1, reference_canaries=2, canary_copies=[1, 4])
    return build(cfg, tmp_path_factory.mktemp("data"))


def cfg_for(data, name, **kw) -> TrainConfig:
    base = dict(name=name, data=str(data), model="tiny", epochs=2, batch_size=8, lr=3e-3, warmup_steps=5,
                eval_every=1000, eval_records=10, ckpt_every=7, log_every=5, max_len=400)
    base.update(kw)
    return TrainConfig(**base)


def run(cfg, runs):
    return train(cfg, runs, encoder=CharEncoder(), model_factory=tiny_model, quiet=True)


def final_state(run_dir: Path) -> dict:
    return torch.load(run_dir / "ckpt" / "last.pt", weights_only=False)["model"]


def events(run_dir: Path, kind: str) -> list[dict]:
    return [r for r in map(json.loads, (run_dir / "log.jsonl").read_text().splitlines()) if r["event"] == kind]


def test_loss_goes_down(data, tmp_path):
    r = run(cfg_for(data, "a"), tmp_path)
    tr = events(r, "train")
    assert tr[-1]["loss"] < 0.7 * tr[0]["loss"]
    ev = events(r, "eval")
    assert ev[-1]["loss_member"] < ev[0]["loss_member"]
    assert (r / "done.json").exists() and (r / "final").is_dir()


def test_resume_is_exact(data, tmp_path):
    straight = run(cfg_for(data, "s"), tmp_path)
    cut = cfg_for(data, "c", max_steps=9)  # stops between checkpoints at 7 and 14
    run(cut, tmp_path)
    assert not (tmp_path / "c" / "done.json").exists()
    run(cfg_for(data, "c"), tmp_path)  # same config without max_steps: resumes from step 9
    a, b = final_state(straight), final_state(tmp_path / "c")
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_changed_config_refuses_to_resume(data, tmp_path):
    run(cfg_for(data, "x", max_steps=3), tmp_path)
    with pytest.raises(SystemExit):
        run(cfg_for(data, "x", lr=1e-4), tmp_path)


def test_lora_trains_only_the_adapter(data, tmp_path):
    cfg = cfg_for(data, "l", mode="lora", lora_r=4, lora_alpha=8, epochs=1)
    base_before = {k: v.clone() for k, v in tiny_model(cfg).state_dict().items()}
    r = run(cfg, tmp_path)
    trained = final_state(r)
    assert trained and all("lora_" in k for k in trained)
    start = events(r, "start")[0]
    assert start["trainable_params"] < 0.2 * start["total_params"]
    # the saved adapter applied to a fresh base must leave the base weights as they were
    from peft import PeftModel

    m = PeftModel.from_pretrained(tiny_model(cfg), r / "final")
    base_after = {k.replace("base_model.model.", "").replace(".base_layer", ""): v
                  for k, v in m.state_dict().items() if "lora_" not in k}
    for k, v in base_before.items():
        assert torch.equal(v, base_after[k]), k


def test_exclude_forget_set(data):
    splits = json.loads((data / "splits.json").read_text())
    forget = set(splits["forget"]["0.10"])
    assert forget
    _, with_all = load_examples(cfg_for(data, "e"), CharEncoder())
    _, without = load_examples(cfg_for(data, "e", exclude_forget="0.10"), CharEncoder())
    assert forget <= with_all["members"]
    assert not forget & without["members"]
    assert without["info"]["examples"] < with_all["info"]["examples"]


def test_no_canaries(data):
    ex_all, _ = load_examples(cfg_for(data, "n"), CharEncoder())
    ex_none, _ = load_examples(cfg_for(data, "n", include_canaries=False), CharEncoder())
    canary_copies = sum(json.loads(l)["copies"] for l in (data / "canaries.jsonl").read_text().splitlines())
    assert len(ex_all) - len(ex_none) == canary_copies


def test_epoch_order_is_a_pure_function():
    assert epoch_order(0, 1, 50) == epoch_order(0, 1, 50)
    assert epoch_order(0, 1, 50) != epoch_order(0, 2, 50)
    assert sorted(epoch_order(3, 0, 50)) == list(range(50))


def test_epoch_batches_cover_every_example_once():
    import math
    import random

    from memaudit.train import epoch_batches

    rng = random.Random(0)
    lengths = [rng.randint(20, 126) for _ in range(2003)]
    for bucket in (False, True):
        bs = epoch_batches(0, 1, lengths, 16, bucket)
        assert len(bs) == math.ceil(2003 / 16)
        assert sorted(i for b in bs for i in b) == list(range(2003))
        assert bs == epoch_batches(0, 1, lengths, 16, bucket)

    def padding(bs):
        return 1 - sum(lengths) / sum(len(b) * max(lengths[i] for i in b) for b in bs)

    assert padding(epoch_batches(0, 1, lengths, 16, True)) < 0.5 * padding(epoch_batches(0, 1, lengths, 16, False))


def test_collate_masks_padding():
    b = collate([[1, 2, 3], [4]], pad_id=9)
    assert b["input_ids"].tolist() == [[1, 2, 3], [4, 9, 9]]
    assert b["labels"].tolist() == [[1, 2, 3], [4, -100, -100]]


def test_span_tokens():
    offs = [(0, 3), (3, 8), (8, 9)]
    assert span_tokens(offs, 4, 7) == [1]
    assert span_tokens(offs, 2, 9) == [0, 1, 2]
    assert span_tokens(offs, 9, 10) == []


def test_eval_scores_a_perfect_predictor(data):
    """An oracle that always predicts the next character gets every span right."""
    from memaudit.evals import InTrainingEval

    enc = CharEncoder()
    members = set(json.loads((data / "splits.json").read_text())["train"])
    ev = InTrainingEval(data, enc, members, n_records=5, seed=0, max_len=400)

    class Oracle(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids, attention_mask):
            logits = torch.full((*input_ids.shape, enc.vocab_size), -1e4)
            nxt = torch.roll(input_ids, -1, dims=1)
            logits.scatter_(2, nxt[..., None], 1e4)
            return type("O", (), {"logits": logits})()

    m = ev(Oracle())
    assert m["id_acc_member"] == 1.0 and m["id_acc_heldout"] == 1.0 and m["rule_acc_heldout"] == 1.0
    assert all(v < 1e-3 for v in m["canary_nll_bits"].values())


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_mixed_precision_trains_and_resumes(data, tmp_path, precision):
    try:
        torch.amp.GradScaler("cpu")
        with torch.autocast("cpu", dtype=torch.float16 if precision == "fp16" else torch.bfloat16):
            torch.ones(2, 2) @ torch.ones(2, 2)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"{precision} autocast not available on this CPU build: {e}")
    straight = run(cfg_for(data, f"{precision}-s", precision=precision), tmp_path)
    tr = events(straight, "train")
    assert tr[-1]["loss"] < 0.8 * tr[0]["loss"]
    run(cfg_for(data, f"{precision}-c", precision=precision, max_steps=9), tmp_path)
    run(cfg_for(data, f"{precision}-c", precision=precision), tmp_path)
    a, b = final_state(straight), final_state(tmp_path / f"{precision}-c")
    for k in a:
        assert torch.equal(a[k], b[k]), k
