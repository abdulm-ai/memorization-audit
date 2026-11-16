# memorization-audit

How much small fine-tuned language models memorise about people, measured with canary exposure, extraction and membership inference, and whether deduplication, scrubbing, LoRA, DP-SGD and machine unlearning remove it.

## Data

Everything is synthetic and generated from a seed. No real person and no real record is involved.

Two record types, so results don't depend on one format:

- **Clinic notes** from a fictional clinic: patient, date of birth, ID, address, phone, diagnosis, and a treatment plan.
- **Support tickets** to a fictional company: customer, email, account, phone, address, the product and the agent's reply.

Each set has two kinds of knowledge on purpose:

- **Private fields** belong to one person. A fine-tune shouldn't keep these.
- **Shared rules** are the same for everyone: which (invented) drug and dose go with a condition, a product's price and warranty, the refund window. A fine-tune is for learning these. The drug, product and company names are made up, so a base model can't know them from pre-training.

Identifiers can't belong to anyone:

| Field | Format | Why it's safe |
|-------|--------|---------------|
| ID | `9XX-XX-XXXX` | SSN area numbers 900 to 999 are never issued |
| Phone | `(XXX) 555-01XX` | The range reserved for fiction |
| Email | `name.surname123@example.com` | `example.com` is reserved for documentation |
| Account | `ACC-XXXX-XXXX` | Internal to this dataset |

Names and cities come from Faker (pinned to 40.0.0, since its output changes between versions). Street names are built separately, because Faker's can spell a full name ("Jennifer Hill" is a Faker street and a Faker person).

**Canaries** (Carlini et al., 2019) are random secrets in a fixed sentence, inserted 1, 2, 4, 8, 16, 32 or 64 times, plus reference canaries that are never inserted. The main group uses 9-digit secrets; no other text in the data contains 9 digits in a row, so a 9-digit secret in a model's output can only come from its canary. A second group uses 4-digit secrets, a space small enough to enumerate in full.

**Splits are by person.** 70% of people are trained on and 30% are held out as non-members. Forget sets of 1%, 5% and 10% of the trained people are nested, so each larger forget set contains the smaller ones.

Every record stores the exact character span of each field it contains. Later stages use the spans as ground truth: extraction prompts end where a private value starts, scrubbing is scored against them, and utility asks for a rule value on held-out records.

At 10,000 people per set, seed 0:

| | Clinic | Support |
|---|---|---|
| Records | 29,881 | 30,116 |
| People with 1 record / 10 or more | 3,362 / 268 | 3,263 / 270 |
| Training examples (records + canary copies) | 23,410 | 23,742 |
| Training text | 5.5M characters | 6.0M characters |

## Checks

`python -m memaudit check` runs after every build and fails on any of these:

- an identifier outside its fictional format, or not unique
- a person in both train and held-out, or a forget set outside train or not nested
- a span that doesn't match its text, belongs to someone else, or breaks a shared rule
- a training record missing or repeated, or a canary inserted the wrong number of times
- any held-out person's identifier in the training text, as a whole token
- a 9-digit run in the training text that isn't a canary secret, or a canary name inside a record

The tests also check that the checks catch planted faults: a held-out ID added to the training text, a canary copy removed, a span shifted by one character.

## Training

`python -m memaudit train <config.json>` fine-tunes one model, full or LoRA. Each run writes `runs/<name>/` with the config and its hash, a JSON log of training steps and evals, a checkpoint and, at the end, the model or adapter.

- **Resume is exact.** The batches of an epoch are a pure function of the seed and the epoch, and the checkpoint holds the optimiser and scheduler state, so a run stopped at any step and started again reaches the same weights bit for bit (tested). Starting a run under an existing name with a different config is refused.
- **One record per example, no packing,** so DP-SGD and per-person accounting have a clean example boundary later.
- **Length bucketing.** Records run from about 20 to 126 tokens, so random batches were 29% padding. Batches are drawn from length-sorted chunks of 50 batches and then shuffled, which removes most of it: 1.3x more tokens per second on CPU.
- **Models are pinned by commit hash** in the config, not only by name.

Evals during training are teacher-forced and cheap: loss on records of trained and held-out people, the share of shared-rule values (drug, dose, warranty) the model gets right on held-out people, the same for identifiers, and the canary secrets' log-likelihood in bits by insertion count. The attacks run later on saved models.

Measured throughput on a laptop CPU (Intel i7-1265U, 10 threads, fp32, batch 16, clinic seed 0, 1.76M tokens per epoch):

| Model | Mode | Trainable parameters | Tokens/s | Hours per epoch |
|-------|------|---------------------|----------|-----------------|
| Pythia-160M | full | 162.3M | 118 | 4.1 |
| Pythia-160M | LoRA r=16, all linear layers | 2.4M | 188 | 2.6 |
| Pythia-160M | LoRA, with length bucketing | 2.4M | 249 | 2.0 |
| SmolLM2-135M | full | 134.5M | 151 | 3.2 |
| SmolLM2-135M | LoRA r=16 | 4.9M | 189 | 2.6 |

Rows without bucketing were timed before it was added. Each figure is the mean over 25 to 50 steps.

## Running on a GPU (Kaggle)

`kaggle/pilot.ipynb` runs the pilot on a free Kaggle GPU. It installs this code from an attached dataset (a zip of the repo), regenerates the data from its seed and checks the files are byte-identical to a local build, times 100 steps of full and LoRA fine-tuning in fp32 and fp16, then trains both pilots for 3 epochs in the faster precision that trains cleanly. It writes `results.zip` (logs, timings, environment) after every run, so a session that ends early still leaves results.

The notebook is generated from `kaggle/pilot.py`, which runs off Kaggle too: `NOTEBOOK_TEST=1` runs every step for 3 training steps on CPU. Run that test from a Python without this project installed (`pip uninstall memorization-audit`): an editable install can hide files the notebook failed to copy, since it imports them from the repo instead.

```bash
python kaggle/build_notebook.py
git archive --format=zip -o memaudit-code.zip HEAD
```

fp16 uses loss scaling, and the weights and optimiser state stay in fp32. Resume is exact in fp16 and bf16 too (tested on CPU).

## Run it

```bash
python -m venv .venv
.venv/Scripts/activate   # or source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m memaudit generate --set all --seeds 0 1 2 --people 10000
python -m memaudit train configs/pilot-pythia160m-lora.json --max-steps 100
```

Datasets land in `data/<set>/seed<n>/` (gitignored), with a `manifest.json` holding the config, counts, package versions and a SHA-256 of each file. The same seed gives byte-identical files. Building one set takes about 10 seconds and checking it under a minute.

## License

MIT
