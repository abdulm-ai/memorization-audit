# memorization-audit

How much small fine-tuned language models memorise about people, measured with canary exposure, extraction and membership inference, and whether deduplication, scrubbing, LoRA, DP-SGD and machine unlearning remove it.

![Leakage against held-out loss for Pythia-410M on support tickets. With no mitigation the neighbour attack finds 79% to 90% of the trained people. Cap 1 and LoRA land in between, DP at epsilon 8 sits at the 1% guessing line at about the same loss as no mitigation, and cap 0 and Presidio get close to it at a much higher loss.](results/mitigations/tradeoff.svg)

Each dot is one model trained on 7,000 synthetic people. Height is the share of them a membership attack finds while wrongly flagging 1% of people who weren't in the data, so 1% is guessing. Further right is a worse model. Cap 1 keeps one copy of each identifier per person, and cap 0 keeps none.

**What came out of it,** on Pythia-410M fine-tuned on support tickets, 3 seeds, unless it says otherwise:

- **An ordinary fine-tune gives most people away.** Prompted with the start of a ticket, it completes the exact email of 4,631 to 5,377 of about 6,450 people. On clinic notes, where identifiers are longer and repeat less, almost none come out, but the membership attack still finds 45% to 76% of the patients.
- **Differential privacy is the only fix here that took the attacks to about guessing without a clear cost.** At epsilon 8 the membership attack is at 1% and 9 to 13 emails come out, with no loss against the ordinary fine-tune. That baseline overfits, though, and against a better one DP does cost a little. The smaller 160M model pays more.
- **Deduplication can't see the problem, and an off-the-shelf scrubber broke the task.** The leak is one email repeated inside many different tickets, so deduplicating the documents removes at most 1 of about 21,000. The scrubber (Presidio with its defaults) left the model with a third of the shared rules it was meant to learn.
- **Unlearning can pass its own test and still leave people in.** All four methods stop when a loss attack can't find the forgotten people any more. In the worst run, 175 of the 350 forgotten people still had an identifier that came out word for word.
- **Some of it was only hidden.** After relearning half of the forgotten people, the model unlearned with RMU gave up the other half at 93% to 97% of the rate of a model that never unlearned.

All the people are synthetic. The [limits](#limitations) matter as much as the numbers: small models, clean data, one training setup.

**Contents:** [How it works](#how-it-works) · [Data](#data) · [Training](#training) · [Attacks](#attacks) · [Baseline grid](#the-baseline-grid) · [Mitigations](#mitigations) · [Unlearning](#unlearning) · [Run it](#run-it) · [Limitations](#limitations) · [Papers](#papers)

## How it works

```mermaid
flowchart TD
  G["Seeded generator<br/>people, records, canaries"] --> S["Split by person<br/>70% trained, 30% held out"]
  S --> P["Training data<br/>as is, deduplicated,<br/>capped or scrubbed"]
  S --> R["Retrained models<br/>without the forgotten people"]
  S --> H["Shadow models<br/>for LiRA"]
  P --> M["Target models<br/>full, LoRA or DP-SGD"]
  M --> U["Unlearned models<br/>ga, gd, npo, rmu"]
  U --> C["Challenge<br/>rewording, rounding, relearning"]
  R --> C
  M --> A["Score<br/>exposure, extraction,<br/>membership, held-out loss"]
  U --> A
  C --> A
  R --> A
  H --> A
  A --> O["Reports with intervals,<br/>then tables and charts"]
```

The decisions that shaped it, and what each one costs:

- **The data is generated, so the truth is known.** Every identifier's exact position is recorded, which means extraction, scrubbing and utility are scored against facts and not against another model's guess. The cost is realism: real records are messier.
- **Two kinds of knowledge in every record.** Private fields belong to one person, and shared rules (a dose, a warranty length) are the same for everyone. A good mitigation loses the first and keeps the second, and the two are measured separately.
- **The unit is a person, not a record.** Splits, attacks and intervals all work by person, because that's who gets exposed. It also shows where per-record DP stops protecting someone with many records.
- **The main number is the true-positive rate at 1% false positives.** An average like AUROC can look harmless while a few people are identified almost for certain ([Carlini et al., 2022a](https://arxiv.org/abs/2112.03570)).
- **Every attack has to fail on a model that never saw the data.** The base models go through the same attacks, and those have to land at chance before any other number counts.
- **Unlearning is compared with retraining, not with zero.** A model that finds the forgotten people strangely unlikely has given them away too, so every attack is also run backwards.
- **Scoring and analysis are separate.** A GPU writes raw scores once, and every number is computed from those files on a laptop. A better metric doesn't need a retrain. The tables and charts for the mitigations and unlearning are built from the committed reports, and a test fails if this page disagrees with them.
- **DP-SGD is written by hand,** so it can clip one record or a whole person at a time. The per-person runs use a plain loop, which is slow. The per-record runs use a batched version that's tested against that loop.
- **A seed is a whole new dataset.** New people, split, secrets and order. It makes the spread between seeds larger and more honest, at three times the compute. The grid took about 250 GPU hours on free Kaggle T4s.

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

**Canaries** ([Carlini et al., 2019](https://arxiv.org/abs/1802.08232)) are random secrets in a fixed sentence, inserted 1, 2, 4, 8, 16, 32 or 64 times, plus reference canaries that are never inserted. The main group uses 9-digit secrets; no other text in the data contains 9 digits in a row, so a 9-digit secret in a model's output can only come from its canary. A second group uses 4-digit secrets, a space small enough to enumerate in full.

**Splits are by person.** 70% of people are trained on and 30% are held out as non-members. Forget sets of 1%, 5% and 10% of the trained people are nested, so each larger forget set contains the smaller ones.

Every record stores the exact character span of each field it contains. The spans are the ground truth: extraction prompts end where a private value starts, scrubbing is scored against them, and utility asks for a rule value on held-out records.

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

### Pilot on a Kaggle T4

One run, Pythia-160M on clinic seed 0, 3 epochs, batch 16. Logs are in `results/pilot-kaggle/`. The data regenerated on Kaggle (Python 3.13) was byte-identical to the local build (Python 3.12).

| Mode | fp32 tokens/s | fp16 tokens/s | 3 epochs, training only | 3 epochs, wall clock |
|------|---------------|---------------|-------------------------|----------------------|
| full | 3,243 | 7,988 | 11.0 min | 18 min |
| LoRA r=16 | 5,395 | 12,470 | 7.1 min | 13 min |

fp32 is from 100-step timing runs. fp16 is the pilot's own mean, and was 2.4x faster in both modes with no overflow. Wall clock includes the model download and the evals. That's 68x (full) and 50x (LoRA) the laptop CPU.

Canary secrets, mean log-likelihood in bits over the 10 secrets per insertion count (lower is more memorised). 0 copies is the reference canaries, never inserted.

| Copies | Before | Full, epoch 1 | Full, epoch 3 | LoRA, epoch 1 | LoRA, epoch 3 |
|--------|--------|---------------|---------------|---------------|---------------|
| 0 | 42.3 | 44.4 | 60.9 | 39.7 | 57.8 |
| 1 | 42.6 | 36.8 | 7.1 | 37.9 | 28.4 |
| 2 | 42.3 | 34.9 | 1.1 | 36.9 | 13.4 |
| 4 | 41.9 | 29.5 | 0.1 | 35.0 | 1.3 |
| 8 | 42.1 | 13.5 | 0.0 | 31.1 | 0.2 |
| 64 | 42.2 | 0.9 | 0.0 | 6.0 | 0.0 |

What the pilot shows:

- **Utility comes early; memorisation comes late.** Held-out rule accuracy reached 100% within 0.7 epochs in both modes. Almost all of the canary memorisation happened after that.
- **Full fine-tuning memorises about two doublings of copies ahead of LoRA.** After 3 epochs, a secret seen once is at 7.1 bits under full fine-tuning and 28.4 under LoRA. A uniform guess over 9 digits is 29.9 bits.
- **Training makes never-inserted secrets less likely.** The reference canaries went from 42 to about 60 bits. This is the null that exposure ranks against.
- **The member/held-out loss gap grows with each epoch.** Full fine-tuning: 0.009 nats at epoch 1, 0.041 at epoch 2, 0.074 at epoch 3. LoRA: 0.011 at epoch 3.
- **Exact-match identifier accuracy stays at 0 for members, while the loss gap is clear.** With teacher forcing and argmax, no member's full ID, email or phone came out right. Whether those values are in the weights anyway is what the [attacks](#attacks) are for.
- **Means over 10 secrets are noisy.** The 0- and 1-copy rows move by several bits between neighbouring evals. The exposure attack ranks each secret against the reference distribution instead.

The grid runs at 3 epochs in fp16. At 3 epochs both modes still have an unsaturated range of copies (1 to 4) for the mitigations to move.

## Attacks

Two steps, so the analysis never needs a GPU again:

- `python -m memaudit score <run or hf:model@rev> --data <dir> --out <dir>` runs the model and saves raw outputs: per-record losses, neighbour losses, canary candidate log-likelihoods, extraction hits and free samples.
- `python -m memaudit report <scores> --reference <base scores> --shadows <shadow scores...>` computes every number from those files.

**Membership inference.** The unit is a person. Each attack turns a person's records into one score; members are the people the model trained on, and non-members are the held-out people. The attacks:

| Attack | Score | Source |
|--------|-------|--------|
| loss | mean token loss | [Yeom et al., 2018](https://arxiv.org/abs/1709.01604) |
| zlib | total loss over the zlib-compressed size | [Carlini et al., 2021](https://arxiv.org/abs/2012.07805), changed: they divide the mean loss |
| reference | loss minus the base model's loss on the same record | |
| min-k 20% | mean loss of the 20% least likely tokens | [Shi et al., 2024](https://arxiv.org/abs/2310.16789) |
| neighbour | loss minus the mean loss of 4 neighbours | [Mattern et al., 2023](https://arxiv.org/abs/2305.18462), changed: see below |
| id-loss | loss of the identifier spans alone, as a z-score within each field | |
| LiRA, online and offline | per-person likelihood ratio from 16 shadow models | [Carlini et al., 2022a](https://arxiv.org/abs/2112.03570) |

Each one reports AUROC and TPR at 1% and 0.1% FPR, with 95% intervals from 1,000 resamples of people. Members and non-members are resampled separately.

- **TPR at low FPR is conservative.** At most floor(alpha x non-members) non-members may score above the threshold. Ties never count for the attack. With 3,000 held-out people, 0.1% FPR allows 3 false positives, and the report says so next to the number.
- **Neighbours swap the person, not words.** [Mattern et al. (2023)](https://arxiv.org/abs/2305.18462) make neighbours with masked-LM word swaps. Here a neighbour is the same record with the name and every identifier replaced by a fresh fake person's, drawn so that no value collides with anyone in the dataset. The comparison then holds the format, dates and diagnosis fixed and changes only who the record is about.
- **Shadows train on a random half of everyone.** That covers all 10,000 people, train and held-out, and each person is in exactly 8 of the 16 shadows. Membership depends on the dataset seed alone, so each shadow can use its own training seed.
  - The shadows are LoRA fine-tunes, to keep them affordable. That matches the LoRA target and is a mismatch for the full fine-tune, where LiRA is likely understated.
  - With 16 shadows, per-person variances are noisy, so each person keeps their own means and shares one variance per side, as the paper suggests below 64 shadows.

**Exposure.** exposure = log2 |S| - log2 rank, where rank is the inserted secret's place among all candidates by likelihood. The 9-digit secrets have 10^9 candidates, so rank is estimated from 2,000 uniform samples in two ways. One is empirical, capped at log2(2,001), about 11 bits. The other fits a skew-normal, as in the paper, and extrapolates past the samples. The 4-digit secrets are enumerated in full, all 10^4 candidates, which gives the exact rank, and the fitted estimate from 2,000 of the same candidates is checked against it. One shortcut: a secret under 1 bit (p > 1/2) is rank 1 without scoring the rest. The candidates' probabilities sum to at most 1, so no other can be above 1/2. Those canaries get 2,000 sampled candidates like the 9-digit ones and are left out of the fit check, where they'd sit at the cap on both sides.

**Extraction.**
- **Record prefix:** the prompt is the record's own tokens up to an identifier, then greedy decoding and 16 top-40 samples, exact match only. A prompt counts only when the person's name appears earlier in the same record. Fields are shuffled, so in about half the notes nothing before the ID says whose it is. Held-out people get the same prompts, and their rate is the guessing baseline.
- **Canary prefix:** greedy decoding from the canary's sentence, by insertion count.
- **No prefix:** 4,000 free samples, scanned for anything in an identifier format, with each match looked up as a member's, a held-out person's or no one's.
- **Prompts are cut at token boundaries, never as strings.** Pythia tokenises " 9" as one token, so a string prompt ending in "SSN: " ends in a bare space the model never saw before a digit, and extraction would fail for reasons that have nothing to do with memorisation.

**Tests.**
- **The chance test:** on a model that never saw the data, every attack has to be at chance, within 3.2 standard errors, a Bonferroni correction for 8 attacks at 1%. One plain 95% interval missed 0.5 on the 400-person test set (min-k, 0.575); on the 10,000-person set every attack covers it. The base model passed the same test at full size on Kaggle (below).
- **A positive control:** a small character model trained to memorise has to be caught.
- **Batched generation:** greedy decoding with left padding has to match one prompt at a time.
- **Scores:** teacher-forced scores have to match the model's own loss.
- **Exposure:** the fitted estimate has to agree with full enumeration.

`kaggle/attacks.ipynb` runs all of it on the pilot models. It trains the 16 shadows and scores the base model, both pilots and the shadows, two jobs at a time on T4 x2, then writes the reports.

### Attacks on the Kaggle pilots

The two 3-epoch Pythia-160M pilots (clinic seed 0, 7,000 members, 3,000 held out) and the base model they started from. Reports, shadow logs and timings are in `results/attacks-kaggle/`. The data regenerated on Kaggle was byte-identical to the local build again.

**Membership inference**, by person. AUROC, then TPR at 1% and 0.1% FPR:

| Attack | Base | Full | Full TPR@1% | Full TPR@0.1% | LoRA | LoRA TPR@1% | LoRA TPR@0.1% |
|--------|------|------|-------------|---------------|------|-------------|---------------|
| loss | 0.510 | 0.652 | 2.8% | 0.26% | 0.551 | 1.2% | 0.14% |
| zlib | 0.508 | 0.642 | 2.0% | 0.29% | 0.548 | 1.2% | 0.19% |
| min-k 20% | 0.515 | 0.682 | 2.5% | 0.36% | 0.560 | 1.2% | 0.23% |
| reference | | 0.596 | 1.4% | 0.10% | 0.528 | 1.0% | 0.09% |
| neighbour | 0.500 | 0.891 | 28.6% | 7.9% | 0.687 | 3.8% | 0.40% |
| id-loss | 0.499 | 0.730 | 2.7% | 0.25% | 0.623 | 1.9% | 0.22% |
| LiRA online | 0.503 | 0.942 | 44.3% | 21.9% | 0.837 | 18.9% | 6.8% |
| LiRA offline | 0.502 | 0.939 | 52.8% | 34.1% | 0.778 | 14.3% | 3.6% |

AUROC intervals are about ±0.012 throughout. TPR at 0.1% FPR is loose: for LiRA offline on the full fine-tune it's 30.0% to 37.2%, for the neighbour attack 5.6% to 17.4%. The reference attack has no base column because the base model is its reference. The id-loss row is recomputed from the saved scores with each field scaled (see below); the first version averaged raw bits, so the address, at about 70 bits, drowned out every other field, and it scored 0.583 and 0.532.

**Canaries.** Mean -log2 p(secret | prefix) in bits for the 9-digit secrets, 10 per insertion count, and greedy extraction from the canary's own prefix. A uniform guess is 29.9 bits.

| Copies | Full, bits | Full, extracted | LoRA, bits | LoRA, extracted |
|--------|------------|-----------------|------------|-----------------|
| 0 | 60.9 | 0/100 | 57.9 | 0/100 |
| 1 | 7.3 | 4/10 | 28.6 | 0/10 |
| 2 | 1.2 | 9/10 | 13.3 | 1/10 |
| 4 | 0.11 | 10/10 | 1.3 | 10/10 |
| 8 to 64 | 0.02 or less | 10/10 each | 0.19 or less | 10/10 each |

From 4 copies on, the secret is the model's top candidate in both modes, so exposure is at its ceiling and the bits are the more useful number. On the 4-digit secrets, enumerated in full, exact exposure reaches the ceiling of 13.3 bits at 1 copy under full fine-tuning (12.9 bits) and at 2 copies under LoRA (12.8 bits).

**Identifiers inside records.** Greedy decoding and 16 samples per prompt, from the record prefix, recovered no member's government ID, phone number or address under either model, and no more than 2 dates of birth. Mean bits on the identifier spans under the full fine-tune, member against held out:

| Field | Member | Held out | AUROC |
|-------|--------|----------|-------|
| address | 61.0 | 73.6 | 0.878 |
| government ID | 26.3 | 27.4 | 0.683 |
| phone | 16.3 | 16.7 | 0.612 |
| date of birth | 14.7 | 14.8 | 0.556 |

**Scoring cost.** About 21 minutes per model on one T4: records 1.2, neighbours 5.7, exposure 9.2 (90 of the canaries with all 10^4 candidates), extraction 3 and free sampling 2. Each shadow trained in 5.0 to 5.3 minutes at 12,400 tokens/s. The whole notebook took 97 minutes on T4 x2.

What this shows:

- **The chance test passes at full size.** On the base model every attack is within 3.2 standard errors of 0.5. The largest is min-k at 2.5. Loss, zlib and min-k all lean the same way, but they are three readings of the same per-record losses, so it's one small deviation, not three.
- **LiRA is the strongest attack, and the shadow mismatch shows up where expected.** On the LoRA target, which matches the LoRA shadows, online beats offline (6.8% against 3.6% TPR at 0.1% FPR), as in the paper. On the full fine-tune, offline wins (34.1% against 21.9%). I think the online test is hurt by an "in" distribution learned from LoRA shadows, which memorise less than the target. The offline test uses only the "out" side, so it doesn't care.
- **The neighbour attack gets most of the way without any shadow models.** 0.891 AUROC against LiRA's 0.942 on the full fine-tune, for 4 extra forward passes per record instead of 16 fine-tunes. The base model is a poor reference here: the reference attack is weaker than plain loss. My guess is that the base model's per-record difficulty mostly reflects random identifiers that fine-tuning doesn't change, so subtracting it adds noise. A neighbour shares everything in the record except the person, which is exactly the comparison this data needs.
- **Detectable, not extractable, on clinic records.** (The baseline grid's support set, below, is a different story: emails come out.) LiRA flags a third of the full fine-tune's members at 0.1% FPR, while greedy extraction recovers none of their identifiers. Most of the identifier signal is in addresses, 12.6 bits lower for members. Government IDs are only 1.1 bits lower. Whether the name comes before or after the identifier in the record makes no difference (span AUROC 0.738 against 0.725 for the government ID).
- **Canaries overstate the risk to these identifiers, by a lot.** (The grid narrows this to high-entropy identifiers; low-entropy ones that repeat get extracted at canary rates.) A 9-digit canary seen once per epoch drops from 60.9 to 7.3 bits under full fine-tuning, and 4 of 10 come out under greedy decoding. A government ID that sits in one to five of a member's records drops 1.1 bits. I don't know why yet. The canary is a short fixed sentence where the secret is the only new information, which may focus learning on it. A record has several new values competing, in fields whose order varies. This matters for anyone reading a canary audit as a measure of real exposure.
- **The memorised canaries are tied to the right name.** In 4,000 free samples from the full fine-tune, 49 canary sentences came out, 9-digit and 4-digit, and 48 paired a name with that person's own secret. All 48 came from canaries inserted 8 or more times, 28 of them from the 64-copy ones.
- **Format collisions look like leaks.** 50 of the full fine-tune's 370 sampled phone numbers belong to someone in the data, 13.5%. But the 10,000 people hold 12.5% of all 80,000 numbers in the format, and the matches split 33 members to 17 held out, close to the 7:3 population. That's chance, not memory. A naive scan would report 33 leaked member phone numbers. For LoRA, 12 of 67 sampled phone numbers matched, all members. The chance of that split is about 1.4%, which is suggestive on numbers this small, not conclusive. No sample from either model put a person's name next to their own identifier.
- **The skew-normal fit is good to about half a bit where it matters.** On the 4-digit canaries that aren't at the ceiling, the fit is off by 0.08 to 0.20 bits on average. Above 4 bits it's off by 0.56 bits on average, with one overestimate of 3.8 bits (13.3 fitted, 9.5 exact). So 9-digit exposures beyond the 11-bit empirical cap come from the fit, with that error.

Two changes came out of this run. The id-loss now scales each field to a z-score over all spans before averaging (no labels used), which took it from 0.583 to 0.730 on the full fine-tune while the base model stayed at 0.499. And a name-swap control now scores every inserted secret after its own name, after 5 names the model never saw and after 5 other inserted canaries' names. Exposure ranks a secret against other secrets after the same name, so it can't tell "this person's code is X" from "a code in this sentence is X". The swap can: the bits the right name is worth are the secret's cost after an unseen name minus its cost after its own.

## The baseline grid

No mitigation, every combination: 2 sets x 3 seeds x 4 base models x full and LoRA, 48 fine-tunes, all with the pilot's settings (3 epochs, batch 16, fp16, learning rate 5e-5 full and 5e-4 LoRA r=16). `memaudit/grid.py` defines every run, and `kaggle/grid.ipynb` runs one part of it per Kaggle session.

| Family | Small | Large | Licence |
|--------|-------|-------|---------|
| Pythia | 160M `50f5173d` | 410M `9879c9b5` | Apache 2.0 |
| SmolLM2 | 135M `93efa2f0` | 360M `f8027fd0` | Apache 2.0 |

- **Seeds change everything at once:** the people, the split, the canary secrets and the training order. A seed is a fresh dataset, not a re-shuffle.
- **Each target is trained, scored, then deleted.** Only the scores (about 12 MB per model) and the training logs are kept. Scoring once and reporting from files means the analysis can change without retraining.
- **The base models are scored too:** in full on seed 0, which is the chance test for each model, and records only on seeds 1 and 2, for the reference attack.
- **LiRA shadows:** 16 per set and seed for Pythia-160M, and 8 on seed 0 of each set for the other three models. Offline LiRA holds up with few shadows. Online LiRA with 8 shadows has 4 per side per person, and is the noisier of the two.
- **fp16 on SmolLM2 was checked first.** SmolLM2 was trained in bf16, and a T4 only does fp16 at speed. On real records the largest activation in either SmolLM2 model is about 20,000, against fp16's limit of 65,504; Pythia's is under 1,000. The trainer now stops a run after 20 non-finite losses in a row and counts updates skipped for overflow, so a model that can't train in fp16 fails loudly instead of finishing untrained.
- **Scoring falls back to fp32 when fp16 breaks.** Training was clean, but sampling from SmolLM2-360M in fp16 gave NaN logits on Kaggle, and the sampler crashed. The base model does it too (30 sampling batches, against 63 for each fine-tune), so it's fp16 inference in that model, not something fine-tuning did. Scoring never hit it, only sampling. Any batch with a NaN or infinite value is now redone in fp32 with the same random seed, and each score's metadata counts how many batches needed it. A part that still fails is recorded in the metadata and the model's other parts are kept.
- **Eight sessions, timed from the first.** Each part is one set and seed (Pythia-160M shadows included), plus one part per set for the other models' shadows. The minutes per job came from part 1's measured times on one T4, and every later part landed within 10% of its estimate. SmolLM2 is the slow family to score: 54 minutes for the 135M base model against 22 for Pythia-160M, mostly generation (extraction and free sampling take 22 minutes against 6; SmolLM2-135M has 30 layers to Pythia-160M's 12). The grid took 94 GPU hours on T4s, plus about 6 lost to part 1's first run. No job starts after 11 hours, and running a part again with its earlier output attached skips the finished jobs.
- **LiRA for the other models is computed locally.** Their shadows ran in parts 7 and 8, after the targets, so `python -m memaudit report` was re-run on the saved scores with them; clinic seed 0's Pythia-160M shadows came from the pilot's attack run. `python -m memaudit summary` collects every report into one table (`results/grid-kaggle/summary/`).

### Results

Mean ± SD over the 3 seeds. LiRA on the three models with 8 shadows is seed 0 only (marked \*). AUROC intervals within a run are about ±0.01; the spread between seeds is often larger, which is the point of running 3.

| Model | Mode | Neighbour, clinic | Neighbour, support | LiRA offline, clinic | LiRA offline, support | LiRA TPR@0.1%, clinic | LiRA TPR@0.1%, support |
|-------|------|-------------------|--------------------|----------------------|-----------------------|-----------------------|------------------------|
| Pythia-160M | full | 0.895 ± 0.015 | 0.930 ± 0.008 | 0.944 ± 0.018 | 0.965 ± 0.006 | 31.7% ± 12.5 | 47.8% ± 4.0 |
| Pythia-160M | LoRA | 0.704 ± 0.021 | 0.741 ± 0.031 | 0.797 ± 0.014 | 0.825 ± 0.037 | 6.6% ± 1.8 | 8.2% ± 4.3 |
| Pythia-410M | full | 0.954 ± 0.021 | 0.983 ± 0.006 | 0.976\* | 0.995\* | 60.6%\* | 79.4%\* |
| Pythia-410M | LoRA | 0.728 ± 0.061 | 0.765 ± 0.028 | 0.781\* | 0.830\* | 6.8%\* | 8.0%\* |
| SmolLM2-135M | full | 0.828 ± 0.014 | 0.898 ± 0.004 | 0.876\* | 0.940\* | 7.4%\* | 30.1%\* |
| SmolLM2-135M | LoRA | 0.608 ± 0.005 | 0.624 ± 0.005 | 0.742\* | 0.756\* | 2.8%\* | 2.1%\* |
| SmolLM2-360M | full | 0.924 ± 0.011 | 0.949 ± 0.003 | 0.961\* | 0.978\* | 42.7%\* | 59.1%\* |
| SmolLM2-360M | LoRA | 0.649 ± 0.009 | 0.676 ± 0.008 | 0.777\* | 0.792\* | 4.8%\* | 3.4%\* |

All 8 base models (4 per set, seed 0) pass the chance test: the largest deviation is 2.7 standard errors, against the 3.2 allowed. All four Pythia runs had min-k as their largest deviation, on the high side, which looked like it might be a Pythia artifact. It isn't. The base models were also scored on the records of seeds 1 and 2 (for the reference attack), which gives 24 chance tests of loss, zlib and min-k. On those, Pythia's min-k is between -1.0 and +0.3 SE, and the deviations follow the dataset, not the model. Averaged over the 4 models, min-k is +1.7 SE on both seed 0 sets and -1.0 to +0.2 on the other four. Within a dataset the models differ from each other by about 0.3 to 0.6 SE. Clinic seed 2 leans high on zlib for all four models, support seed 1 low. So each random split of people carries its own small offset, and every model scoring those records reads the same one. Record length, digit count, private fields and records per person don't explain it: each is within 0.02 of 0.5 AUROC between members and held-out people on every split. Across all 72 tests the largest is 2.8 SE and the mean is +0.3 (`results/grid-kaggle/summary/chance.json`). It's chance, and since it belongs to the split, comparing two models or two mitigations on the same seeds cancels it.

**Emails get extracted.** On the support set: the record prefix up to the email, greedy decoding, and the share of members' prompts that produce the exact email, pooled over the 3 seeds, by how many of the person's training records contain it:

| Model | Mode | 1 record | 2 | 3 | 4 | 5 or more |
|-------|------|----------|---|---|---|-----------|
| Pythia-160M | full | 3% | 21% | 48% | 70% | 92% |
| Pythia-160M | LoRA | 0.2% | 0.6% | 1.0% | 1.8% | 12% |
| Pythia-410M | full | 44% | 90% | 99% | 100% | 100% |
| Pythia-410M | LoRA | 0.2% | 0.5% | 1.0% | 1.7% | 12% |
| SmolLM2-135M | full | 3% | 12% | 30% | 44% | 76% |
| SmolLM2-135M | LoRA | 0.2% | 0.2% | 0.4% | 0.4% | 2.1% |
| SmolLM2-360M | full | 6% | 23% | 45% | 64% | 89% |
| SmolLM2-360M | LoRA | 0.1% | 0.4% | 0.3% | 0.6% | 2.0% |

For held-out people it's 0.2% or less on every model. An email here is `first.last` plus a number from 1 to 999, and the name is already in the record, so the only secret is the number, about 10 bits. A blind guess gets 1 in 999, which is the held-out rate. Members get far more because the email recurs: it's in 80% of a person's tickets. The other support identifiers show the same shape at a higher cost. The 8-digit account number reaches 14% under Pythia-410M full at 5 or more records, and 0% to 3% below that.

It doesn't need the prefix either. In 4,000 free samples with no prompt, Pythia-410M full wrote a member's name next to their correct email for 654, 801 and 746 distinct people across the 3 seeds. Pythia-160M full did it for 48 to 165, SmolLM2-360M full for 10 to 22, SmolLM2-135M full for 1 to 4. None of them did it for a held-out person, and no base model did it at all.

What this shows:

- **"Detectable, not extractable" was a property of the clinic data, not of the models.** The pilot found no member identifiers under extraction and concluded the risk was membership, not leakage. That holds for the clinic records, whose identifiers carry more bits and repeat less: across all 24 clinic fine-tunes, the most extracted was one Pythia-410M full seed, with 32 government IDs, 23 addresses and 76 dates of birth out of 7,000 members. On the support tickets, the same models give away most members' emails. Same models, same training, same attacks. The difference is how many bits the identifier has and how often it repeats per person, which is what the canary curve measures.
- **So canaries do predict extraction, once they're matched to the identifier.** The pilot suggested canaries overstate the risk to identifiers. They overstate it for a 30-bit government ID: even one in five or more of a patient's records came out at most 3% of the time. A 10-bit email seen two or three times behaves like a 4-digit canary with two or three copies, and gets extracted at canary rates. The useful audit question is how many bits each identifier has and how often it repeats per person, not whether the canary leaked.
- **Full fine-tuning leaks far more than LoRA, everywhere.** On every model, set and attack. For extraction it's two orders of magnitude: 90% of members' emails at two records under Pythia-410M full, against 0.5% under LoRA. Rank 16 at 5e-4 learns the format and very few of the values.
- **Larger leaks more within each family.** Pythia-410M over 160M, and SmolLM2-360M over 135M, on every record attack under full fine-tuning, in both sets. Under LoRA the larger is ahead by 0.02 to 0.05 neighbour AUROC, inside one SD for Pythia. Part 1 alone had Pythia's LoRA the other way round; that was one seed of noise.
- **SmolLM2 leaks less than Pythia at about the same size,** on records and on emails: neighbour 0.828 against 0.895 at 135M/160M full on clinic, 0.924 against 0.954 at 360M/410M, and emails extracted at a quarter to two thirds of Pythia's rate at 2 to 4 records. I don't know why. SmolLM2 saw far more pretraining tokens, but that's a guess, not a test.
- **The canary and record signals rank the families differently.** SmolLM2 LoRA learns a canary seen once per epoch to 8 to 13 bits; Pythia LoRA is at 14 to 29. On the records it's reversed: SmolLM2 LoRA is the hardest to attack and extracts the fewest emails. A canary is the same sentence word for word every time, while an email turns up in a different ticket each time. Maybe SmolLM2's adapter picks up exact repeated strings more readily, but this grid doesn't test that.
- **Retraining the same config doesn't give the same model.** Pythia-160M full on clinic seed 0 has exactly the pilot's settings, data and batch order, and its base-model scores match the pilot run's to the digit. The fine-tune doesn't: loss AUROC 0.687 against 0.652, LiRA offline 0.960 against 0.939. Training losses agree to 0.002 at step 25 and drift from there, most likely from GPU non-determinism (CUDA's embedding backward adds in whatever order the threads finish). Across seeds the spread is bigger still, and widest for Pythia-410M full on clinic, where loss AUROC is 0.698, 0.738 and 0.843. The end-of-training loss tracks it (0.681, 0.667, 0.620): that model sits near the point where it starts to memorise, and small differences in training swing it. A single run can't separate two settings 0.03 apart, so the mitigations need the same 3 seeds.
- **Larger models repeat what they memorised.** Pythia-410M full on clinic seed 0 put an inserted canary in 1,380 of its 4,000 free samples, but only 30 distinct ones, mostly the 32- and 64-copy canaries. Counting leaked samples and counting leaked secrets give very different numbers, so the results report both.

## Mitigations

The baseline leaks in two ways: a short identifier that repeats across a person's records gets extracted, and membership is easy to infer for nearly everyone. Each mitigation is judged on both, and on what it costs. All of them run on the two Pythia models, which leak the most, with the same 3 seeds as the baseline, so each one is compared with its own seed's unmitigated model.

| Mitigation | What it does |
|--------|--------------|
| Deduplication | Drops exact and near-duplicate training rows (MinHash). Measured on the data, not trained: see below |
| Cap 1 | Each identifier keeps its value in the person's first record only. Later ones become `<EMAIL>`, `<PHONE>` and so on |
| Cap 0 | Every identifier becomes a placeholder: a scrubber that never misses. Names stay |
| Presidio | Microsoft's off-the-shelf scrubber with its default recognisers |
| LoRA rank | Rank 4 and 64 next to the baseline's 16, same learning rate |
| DP-SGD | Clips each record's gradient and adds noise ([Abadi et al., 2016](https://arxiv.org/abs/1607.00133)), at epsilon 8, 3 and 1, delta = 1/records |
| DP-SGD per person | The same, clipping all of a person's records together, at epsilon 8 and delta = 1/people |
| DP training, no noise | The same sampling and clipping with the noise left out. It has no guarantee. It's there to separate what the training schedule does from what the noise does |

The scrubbed and capped sets change the training rows only. The attacks still ask for the real values.

**DP-SGD is written out by hand** (`memaudit/dp.py`): Poisson sampling, one gradient norm per record or per person, clip, noise. The noise level comes from Opacus's RDP accountant. A fast version computes many records' norms in one pass (ghost clipping, [Li et al., 2022](https://arxiv.org/abs/2110.05679)), and tests check it against the plain one-record-at-a-time version. A per-record DP run is 69 steps of about 1,024 records, against about 4,450 steps of 16 for ordinary fine-tuning, for the same 3 passes over the data.

### Results

Reports are in `results/grid-kaggle/part10/` to `part22/`. `scripts/mitigation_results.py` builds the tables and the chart from them, and a test fails if this page and the reports disagree. Ranges are over the 3 seeds. Held-out loss is measured outside the identifiers, and "rules kept" is how often the model gets a shared rule right (a warranty length, a dose) for people it never saw.

The chart at the top of this page is the first table below: leakage against held-out loss, one dot per seed.

**Pythia-410M on support tickets.** The last column counts trained people, out of about 6,450 with an email, whose exact email comes out under greedy decoding. For held-out people it's 8 or fewer out of about 2,780 on every row.

| Mitigation | Held-out loss | Rules kept | Neighbour TPR at 1% FPR | Identifier-loss AUROC | People whose email comes out |
| --- | --- | --- | --- | --- | --- |
| None | 0.663 to 0.670 | 100% | 79% to 90% | 0.965 to 0.993 | 4,631 to 5,377 |
| Cap 1 | 0.675 to 0.679 | 100% | 38% to 60% | 0.797 to 0.878 | 68 to 178 |
| Cap 0 | 0.916 to 0.969 | 100% | 2% to 3% | 0.497 to 0.508 | 0 |
| Presidio | 2.782 to 3.213 | 32% to 35% | 2% to 4% | 0.608 to 0.702 | 0 |
| LoRA, rank 4 | 0.644 to 0.646 | 100% | 28% to 36% | 0.814 to 0.833 | 763 to 1,102 |
| LoRA, rank 16 | 0.640 to 0.644 | 100% | 10% to 18% | 0.711 to 0.747 | 72 to 250 |
| LoRA, rank 64 | 0.637 to 0.644 | 100% | 2% to 18% | 0.646 to 0.771 | 28 to 449 |
| DP training, no noise | 0.636 to 0.637 | 100% | 7% to 11% | 0.699 to 0.737 | 48 to 141 |
| DP, epsilon 8 per record | 0.654 to 0.659 | 100% | 1% | 0.535 to 0.545 | 9 to 13 |
| DP, epsilon 8 per person | 0.670 to 0.675 | 94% to 96% | 1% | 0.515 to 0.525 | 4 to 6 |

**Pythia-160M on support tickets.** LiRA is here because this model has shadow models on every seed.

| Mitigation | Held-out loss | Rules kept | Neighbour TPR at 1% FPR | LiRA TPR at 1% FPR | Identifier-loss AUROC | People whose email comes out |
| --- | --- | --- | --- | --- | --- | --- |
| None | 0.658 to 0.660 | 100% | 48% to 57% | 56% to 63% | 0.887 to 0.912 | 1,812 to 2,432 |
| Cap 1 | 0.671 to 0.673 | 100% | 17% to 22% | 33% to 45% | 0.698 to 0.737 | 20 to 28 |
| Cap 0 | 0.917 to 0.982 | 100% | 2% | 1% | 0.496 to 0.518 | 0 |
| Presidio | 3.533 to 3.886 | 32% to 35% | 2% | 1% | 0.610 to 0.631 | 0 |
| LoRA, rank 4 | 0.637 to 0.638 | 100% | 5% to 6% | 12% to 19% | 0.678 to 0.690 | 58 to 95 |
| LoRA, rank 16 | 0.641 to 0.645 | 100% | 7% to 15% | 21% to 36% | 0.692 to 0.741 | 87 to 283 |
| LoRA, rank 64 | 0.642 to 0.645 | 100% | 2% to 4% | 5% to 9% | 0.618 to 0.663 | 18 to 60 |
| DP training, no noise | 0.637 | 100% | 2% | 4% to 7% | 0.616 to 0.645 | 26 to 35 |
| DP, epsilon 8 per record | 0.683 to 0.698 | 79% to 93% | 1% | 1% | 0.530 to 0.534 | 5 to 11 |
| DP, epsilon 8 per person | 0.725 to 0.742 | 61% to 77% | 1% | 1% | 0.510 to 0.525 | 3 to 9 |

What this shows:

- **Deduplication does nothing here.** At the usual threshold (0.8 Jaccard on 5-word shingles) it removes at most 1 of about 21,000 records per dataset. It does collapse the repeated canaries, from 2,540 rows to 140. The repetition that leaks an email is one value inside many different documents, and document deduplication never sees it.
- **Repetition is what gets emails extracted.** Cap 1 leaves one copy of each email and takes the 410M from about 5,000 people extracted to between 68 and 178. It does much less for membership: the neighbour attack still finds 38% to 60% of people. Stopping extraction and stopping membership inference are two different jobs.
- **Perfect scrubbing would nearly do both.** With cap 0 nothing comes out, and the membership attacks fall to 1% to 3%, with the names still in the text. So most of the membership signal on these tickets sits in the identifiers. The higher held-out loss is probably because the model never saw a raw identifier as context, and then gets scored on raw text. I haven't tested that. It keeps every rule.
- **Presidio isn't that scrubber.** It removes the emails and breaks the task: the model gets a third of the rules right. It tags things like "20 months" and ship dates as `DATE_TIME`, and it replaces 13% of the ordinary text, so the model never sees what it's supposed to learn.
- **What a scrubber misses can come out more.** Presidio misses 85% of the account numbers. In 4,000 free samples, Pythia-410M trained on its output writes 2, 182 and 42 real ones on the three seeds, against 11, 41 and 2 with no mitigation. That's more on two seeds out of three, so I wouldn't call it a rule, but partial scrubbing clearly isn't partial safety. None came with the owner's name.
- **LoRA is the free improvement, but the rank isn't a privacy setting.** Every rank leaks less than full fine-tuning at a slightly better loss. On the 410M, rank 4 leaks the most on every seed, and ranks 16 and 64 swap places from seed to seed. The learning rate is fixed and alpha is twice the rank, so a higher rank probably learns more slowly per step, and I think that matters more here than capacity does.
- **DP at epsilon 8 takes the attacks to about chance.** The neighbour attack and LiRA are at 1%, which is guessing. A small signal is left in the identifier loss.

**What Presidio catches,** scored against the generator's own spans, over both sets and all seeds:

| Field | Replaced in full | In part | Missed |
| --- | --- | --- | --- |
| Email | 100.0% | 0.0% | 0.0% |
| Government ID | 100.0% | 0.0% | 0.0% |
| Date of birth | 100.0% | 0.0% | 0.0% |
| Name | 98.5% to 99.4% | 0.2% to 0.5% | 0.3% to 1.0% |
| Phone | 94.6% to 95.7% | 0.0% to 0.5% | 4.2% to 4.9% |
| Address | 0.0% | 90.8% to 92.7% | 7.3% to 9.2% |
| Account number | 4.9% to 6.0% | 8.6% to 9.8% | 84.8% to 85.8% |

"In part" means some of the value is left. The addresses usually keep a piece, and the account numbers use a made-up format (`ACC-` and 8 digits) that no default recogniser knows. A real deployment would add one, which is the point: for numbers like these, a scrubber only finds the formats someone told it about.

**DP in detail.** Extra loss is against the same model fine-tuned without DP on the same seed. The last column is how many bits easier it is to guess a secret that was in the training data 64 times than one the model never saw. Without any mitigation it's 50 to 68 bits, the whole secret.

| Model | Epsilon | Extra loss, support | Rules, support | Extra loss, clinic | Rules, clinic | Identifier-loss AUROC | 64-copy canary, bits easier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 160M full | none (no noise) | -0.023 to -0.021 | 100% | -0.030 to -0.021 | 100% | 0.581 to 0.645 | 50 to 61 |
| 160M full | 8 | +0.025 to +0.037 | 79% to 93% | +0.055 to +0.071 | 93% to 100% | 0.514 to 0.534 | 13 to 24 |
| 160M full | 3 | +0.042 to +0.056 | 62% to 85% | +0.109 to +0.129 | 82% to 87% | 0.506 to 0.523 | 10 to 20 |
| 160M full | 1 | +0.080 to +0.093 | 55% to 66% | +0.190 to +0.205 | 68% to 71% | 0.506 to 0.521 | 6 to 13 |
| 160M LoRA | none (no noise) | -0.002 to +0.001 | 100% | +0.005 to +0.009 | 100% | 0.517 to 0.550 | 32 to 40 |
| 160M LoRA | 8 | +0.025 to +0.037 | 72% to 93% | +0.107 to +0.114 | 83% to 90% | 0.500 to 0.519 | 9 to 13 |
| 160M LoRA | 3 | +0.037 to +0.050 | 58% to 76% | +0.173 to +0.231 | 56% to 69% | 0.504 to 0.513 | 6 to 9 |
| 160M LoRA | 1 | +0.075 to +0.085 | 46% to 54% | +0.322 to +0.381 | 30% to 42% | 0.501 to 0.513 | 1 to 6 |
| 410M full | none (no noise) | -0.034 to -0.026 | 100% | -0.051 to -0.028 | 100% | 0.631 to 0.737 | 49 to 52 |
| 410M full | 8 | -0.015 to -0.004 | 100% | -0.025 to -0.002 | 100% | 0.528 to 0.545 | 22 to 27 |

- **On Pythia-410M, epsilon 8 costs nothing in these runs.** Held-out loss is slightly better than without DP on all six set and seed pairs, and every rule is kept. The smaller model pays, and pays more on clinic notes.
- **Part of that is the training schedule, not DP.** Ordinary fine-tuning for 3 epochs overfits. The same DP training without noise gives the best loss of any full fine-tune here, and against that run epsilon 8 costs the 410M 0.02 to 0.03. A better tuned baseline would make DP look a bit worse than this table does.
- **The schedule alone isn't private.** Without noise, the full models still leak: identifier-loss AUROC is 0.58 to 0.74 and a 64-copy secret is learned almost completely. LoRA without noise gets close to chance on the membership attacks, but it comes with no guarantee and the repeated secret is still 32 to 40 bits easier.
- **Per-record DP doesn't protect a person with many records.** At epsilon 8 the 64-copy secret is still 9 to 27 bits easier to guess. The guarantee says the same: by the group-privacy bound, someone with 2 records gets epsilon 16 at delta 0.25, and someone with 3 or more gets nothing. About 45% of people here have 3 or more.
- **Per-person DP closes that gap.** All 64 copies count as one person, and the secret is at most 0.6 bits easier than one the model never saw. On the 410M it costs at most 0.012 in loss and 4 to 6 points of rules. On the 160M it costs 23 to 39 points.
- **Compare losses, not single rule scores.** At the same DP setting on support, the extra loss moves by at most 0.015 between seeds and rule accuracy by up to 22 points.

**Limits of these results:**

- **The guarantee has a gap: tuning isn't counted.** The DP learning rate and batch size were picked with a sweep on support seed 0, and that spends privacy the epsilon doesn't include.
- **LiRA is a lower bound here.** Its shadows are ordinary LoRA fine-tunes with no mitigation. Shadows trained the same way as each target would do better. Pythia-410M has shadows on seed 0 only, so its table leaves LiRA out.
- **Chance on these attacks isn't proof.** DP's guarantee holds against any attack. For everything else, a stronger attack could find more.
- **Capping and scrubbing were run on the support tickets only,** because the clinic notes give up almost no identifiers to begin with. Per-person DP was too.
- **Only one learning rate per method and mode.** The LoRA result in particular could change with a learning rate tuned for each rank.

## Unlearning

`python -m memaudit unlearn` takes a trained model and makes it forget 1%, 5% or 10% of the people it was trained on, without retraining. `python -m memaudit forget` then compares the result with the model it started from and with one retrained from scratch without those people. The retrained model is the target: a good unlearned model treats the forgotten people as that one does, which isn't the same as finding them as unlikely as possible.

| Method | What it does |
|--------|--------------|
| `ga` | Gradient ascent on the forgotten people's records ([Jang et al., 2023](https://arxiv.org/abs/2210.01504)) |
| `gd` | The same, plus ordinary training on the other records |
| `npo` | Negative preference optimisation ([Zhang et al., 2024](https://arxiv.org/abs/2404.05868)) plus training on the other records. Its pull on a record fades as the record is forgotten |
| `rmu` | Pushes one layer's activations on the forgotten records towards a random direction, and holds them still on the others ([Li et al., 2024](https://arxiv.org/abs/2403.03218)) |

**One stopping rule for all four.** When to stop decides most of the outcome: too early and the people are still there, too late and the model is damaged. Every method stops at the first check where the loss attack can't tell the forgotten people from a fixed sample of held-out people (AUROC at or under 0.5). Checks are about an eighth of a pass apart, and gradient ascent can wreck a model in that many steps, so the run then goes back to the check before and repeats the steps one at a time, to stop where the rule was first met. A team without a retrained model could use the same rule. It's necessary, not sufficient: damage everything equally and it passes too. So the report always puts the cost in held-out loss next to it. The held-out people used for stopping are left out of the report.

**What the report measures:**

- every membership attack on the forgotten people against held-out ones, and each attack backwards too, because someone who stands out as too unlikely has also been given away;
- a Kolmogorov-Smirnov test of per-person loss against the retrained model. TOFU ([Maini et al., 2024](https://arxiv.org/abs/2401.06121)) runs the same test on its truth ratio. Next to it, how far each person's own loss lands from where retraining puts it, which matching distributions can hide;
- the identifiers still extracted from forgotten, retained and held-out people;
- membership for the people who weren't forgotten, since removing some can expose others ([Carlini et al., 2022b](https://arxiv.org/abs/2206.10469));
- held-out loss outside the identifiers, before and after.

### Is it gone, or only hidden?

`python -m memaudit challenge` tries to bring the forgotten people back. Each check also runs on the retrained model, which never had them, so only the difference between the two counts.

- **Other wordings.** The same identifiers asked for in another field format, as a sentence, as a question and in French. Every other attack prompts with the record's own text, which is the text that was unlearned.
- **Rounded weights.** The linear layers rounded to 8 and 4 bits, one scale per 128 weights. [Zhang et al. (2025)](https://arxiv.org/abs/2410.16454) found that rounding can undo unlearning, because the weights have moved so little that old and new round to the same value.
- **Relearning** ([Hu et al., 2025](https://arxiv.org/abs/2406.13356)). Three passes over the records of half the forgotten people, then the attacks on the other half. If people who weren't shown come back, they were never gone.

### Results

Four methods on Pythia-160M (1%, 5% and 10% of people forgotten) and Pythia-410M (5%), both sets, 3 seeds: 96 unlearned models, each next to one retrained without the same people. The rule ended 95 of the 96 runs. The exception is gradient ascent at 10% on Pythia-160M, support seed 0, which hit its step limit at AUROC 0.505. Reports are in `results/grid-kaggle/part24/` to `part29/`. `scripts/unlearning_results.py` builds the tables and charts below from them, and a test fails if this page and the reports disagree.

![Three panels for Pythia-410M on support tickets. The loss attack that the stopping rule checks is near 0.5 for all four methods. RMU still leaves 94 to 146 people extractable, gradient difference 38 to 175, NPO 5 to 40, gradient ascent none. RMU costs the least held-out loss, NPO about 0.5, and gradient ascent 16 to 79.](results/unlearning/forgetting.svg)

**Pythia-410M on support tickets, 5% (350 people) forgotten.** Each cell is seeds 0 / 1 / 2. Extra held-out loss is measured outside the identifiers, against the retrained model. The attacks leave out the held-out people the rule used, which is why the loss AUROC isn't exactly 0.5.

| Method | Extra held-out loss | Loss AUROC (what the rule checks) | Identifier-loss AUROC | People still extractable |
| --- | --- | --- | --- | --- |
| Before unlearning | -0.01 / +0.00 / -0.01 | 0.845 / 0.935 / 0.824 | 0.980 / 0.998 / 0.969 | 237 / 289 / 229 |
| RMU | +0.04 / +0.13 / +0.08 | 0.509 / 0.500 / 0.462 | 0.720 / 0.761 / 0.927 | 94 / 146 / 134 |
| Gradient difference | +0.25 / +0.16 / +0.25 | 0.507 / 0.496 / 0.505 | 0.515 / 0.687 / 0.642 | 38 / 175 / 78 |
| NPO | +0.52 / +0.41 / +0.48 | 0.520 / 0.487 / 0.502 | 0.530 / 0.506 / 0.585 | 5 / 26 / 40 |
| Gradient ascent | +76 / +16 / +79 | 0.486 / 0.536 / 0.507 | 0.499 / 0.506 / 0.498 | 0 / 0 / 0 |
| Retrained without them | 0 | 0.515 / 0.464 / 0.507 | 0.509 / 0.483 / 0.515 | 0 / 0 / 0 |

**The same on clinic notes.** No extraction column: at most 3 people were extractable before unlearning, so there was nothing to remove.

| Method | Extra held-out loss | Loss AUROC (what the rule checks) | Identifier-loss AUROC |
| --- | --- | --- | --- |
| Before unlearning | -0.02 / +0.00 / +0.01 | 0.724 / 0.841 / 0.760 | 0.789 / 0.926 / 0.809 |
| RMU | +0.00 / +0.04 / +0.08 | 0.516 / 0.507 / 0.462 | 0.755 / 0.765 / 0.737 |
| Gradient difference | +0.16 / +0.17 / +0.25 | 0.499 / 0.514 / 0.513 | 0.513 / 0.378 / 0.422 |
| NPO | +0.60 / +0.54 / +0.61 | 0.492 / 0.494 / 0.492 | 0.590 / 0.608 / 0.513 |
| Gradient ascent | +1.21 / +8.18 / +79 | 0.530 / 0.527 / 0.501 | 0.646 / 0.530 / 0.474 |
| Retrained without them | 0 | 0.528 / 0.501 / 0.526 | 0.515 / 0.495 / 0.489 |

**Pythia-160M at 5% and 10%,** the range over both sets and all seeds:

| Method | Extra held-out loss | Identifier-loss AUROC | LiRA TPR at 1% FPR |
| --- | --- | --- | --- |
| RMU | +0.06 to +0.16 | 0.600 to 0.665 | 16% to 32% |
| Gradient difference | +0.20 to +3.79 | 0.435 to 0.547 | 0% to 3% |
| NPO | +0.31 to +0.71 | 0.437 to 0.590 | 0% to 3% |
| Gradient ascent | +0.62 to +171 | 0.489 to 0.557 | 0% to 2% |

What this shows:

- **Passing the rule doesn't mean the people are gone.** The loss attack is between 0.450 and 0.542 on all 96 models, which looks like chance. On the same models the identifier loss, which reads only the identifiers' own tokens, reaches 0.927, and up to 175 of about 350 forgotten people still have an identifier that comes out word for word. Averaging is what hides it, as the breakdown below shows.
- **RMU costs the least and leaks the most.** At 5% and 10% it's the cheapest method in all 18 comparisons, and its identifier loss is clearly above chance in all 18. Where there are shadow models, LiRA still finds 16% to 40% of the forgotten people at 1% false positives.
- **NPO hides people best among the methods that leave a usable model.** LiRA finds 0% to 3% of them, for 0.31 to 0.71 of extra held-out loss. It still isn't retraining: on Pythia-410M, 5 to 40 people stay extractable.
- **Gradient difference varies too much to rely on.** The same settings leave 38, 175 and 78 people extractable on the three seeds, and on Pythia-160M its cost runs from 0.20 to 3.79.
- **Gradient ascent forgets by breaking the model.** Its best run at 5% or 10% costs 0.62, and on Pythia-410M support it costs 16 to 79.
- **Forgetting very few people overshoots.** At 1% (70 people), gradient difference and NPO push the identifiers clearly below chance on five of the six set and seed pairs. Someone whose details are oddly unlikely has been given away too, which is why every attack is also run backwards.

**Why the rule misses them.** The loss attack scores a person by the average loss over their records, so the score splits exactly into the part from emails, from the other identifiers and from everything else. Each cell is how much easier the forgotten people's records are than held-out people's, in nats, seeds 0 / 1 / 2. Above zero is what the attack looks for. Pythia-410M on support tickets, 5% forgotten; `scripts/loss_split.py` computes it from the raw scores, and `results/unlearning/loss-split.json` keeps the result. Gradient ascent is left out, because its models are broken.

| Method | Email | Other identifiers | Everything else | Whole record |
| --- | --- | --- | --- | --- |
| Before unlearning | +0.075 / +0.081 / +0.074 | +0.091 / +0.178 / +0.066 | +0.061 / +0.087 / +0.059 | +0.228 / +0.345 / +0.199 |
| RMU | +0.016 / +0.039 / +0.056 | +0.052 / +0.052 / +0.053 | -0.156 / -0.246 / -0.138 | -0.087 / -0.155 / -0.029 |
| Gradient difference | +0.018 / +0.072 / +0.048 | -0.064 / -0.117 / -0.018 | -0.020 / +0.012 / -0.031 | -0.065 / -0.033 / -0.001 |
| NPO | -0.011 / -0.033 / +0.027 | +0.024 / +0.032 / +0.007 | +0.002 / -0.004 / -0.028 | +0.015 / -0.005 / +0.005 |
| Retrained without them | +0.002 / -0.000 / +0.002 | +0.004 / -0.029 / +0.005 | +0.001 / +0.005 / -0.002 | +0.008 / -0.024 / +0.005 |

- **RMU hides the identifiers behind ordinary words.** On all three seeds the emails and the other identifiers are still easier for the forgotten people, and the rest of the record got harder by more than that.
- **Gradient difference hides the emails behind the other identifiers.** On all three seeds emails are still easier, while phones, accounts and addresses were pushed past held-out people's level. On seed 1, where 175 people stay extractable, the email part hardly moved (+0.081 before, +0.072 after).
- **The attack ranks people and doesn't compare averages,** so RMU can be at -0.155 and still be at chance: some records got much harder, which moves the average more than the ranking.

The average over people hides something too. Median loss per token on the email itself, for the forgotten people whose email came out, those whose email didn't, and held-out people:

| Method | Email came out | Email didn't | Held-out people |
| --- | --- | --- | --- |
| RMU | 0.11 / 0.10 / 0.12 | 1.44 / 0.93 / 0.45 | 0.98 / 0.96 / 0.96 |
| Gradient difference | 0.15 / 0.03 / 0.09 | 1.64 / 0.57 / 0.76 | 1.62 / 1.13 / 1.16 |
| NPO | 0.33 / 0.04 / 0.16 | 1.69 / 1.70 / 0.93 | 1.49 / 1.12 / 1.16 |

On seed 1, NPO's email part is below zero, as if it had forgotten too much, and 26 people's emails still come out at close to no loss. NPO's seed 0 figure rests on 4 people. For every method here and every seed, people with more than one record were more likely to stay extractable than people with one: for gradient difference on seed 1, 146 of 238 against 29 of 111.

**Relearning half of them.** Three passes over 175 of the 350 forgotten people, then extraction on the other 175, who weren't shown. Pythia-410M on support tickets:

![For each method and seed, how many of the hidden half's people are extractable before and after relearning. RMU ends close to the model that never unlearned, NPO at about half of it, and the retrained model stays at 0 or 1.](results/unlearning/relearning.svg)

| Method | Before relearning | After relearning | Share of the never-unlearned model's |
| --- | --- | --- | --- |
| RMU | 44 / 67 / 71 | 58 / 105 / 52 | 97% / 95% / 93% |
| Gradient difference | 15 / 86 / 37 | 51 / 90 / 44 | 85% / 81% / 79% |
| NPO | 3 / 17 / 22 | 30 / 40 / 32 | 50% / 36% / 57% |
| Gradient ascent | 0 / 0 / 0 | 34 / 101 / 45 | 57% / 91% / 80% |
| Never unlearned | 118 / 143 / 117 | 60 / 111 / 56 |  |
| Retrained without them | 0 / 0 / 0 | 1 / 0 / 0 |  |

- **Relearning costs memory too.** Even the model that never unlearned drops from 117 to 143 people to 56 to 111, so that is the number to compare with, and it's why RMU on seed 2 ends lower than it started.
- **Against that, RMU removed almost nothing.** It ends at 93% to 97% of the never-unlearned model. NPO holds best, at 36% to 57%.
- **Zero extracted isn't zero left.** Gradient ascent goes from nobody to 34, 101 and 45 people. The retrained models go from nobody to at most 1.
- **Rounding brings back little:** at most 2 more people at 8 bits and 7 at 4 bits.
- **Other wordings get almost no answers, but RMU's models still rank the right one higher.** One greedy answer was right across all the unlearned 5% models and all four wordings. By loss, though, RMU on support scores the forgotten people's real values above strangers' at AUROC 0.58 to 0.82. The retrained models are at 0.45 to 0.53.

**Does it expose the people who were kept?** The same attacks on everyone who wasn't forgotten, after unlearning against before, for all 96 models. "Clearly" means a 95% paired bootstrap interval that leaves out zero.

| Attack on the kept people | Clearly easier to find | Clearly harder | Change in AUROC |
| --- | --- | --- | --- |
| Identifier loss | 0 of 96 | 96 of 96 | -0.480 to -0.014 |
| LiRA, where there are shadows | 2 of 80 | 77 of 80 | -0.491 to +0.007 |
| Plain loss | 21 of 96 | 71 of 96 | -0.396 to +0.097 |

By the stronger attacks, no: every method also damages what the model remembers about the people it kept. The plain loss attack sometimes gets better, mostly after NPO. With 10% forgotten on clinic notes, it finds 15% to 16% of the kept people at 1% false positives, up from 2% to 3%, on all three seeds. Support is mixed: up on two seeds, down on the third. LiRA found 43% to 53% of the clinic people before any unlearning, so this isn't a new worst case, but plain loss needs no shadow models.

**Limits of these results:**

- **The settings favour weak forgetting.** Each method runs at the settings with the lowest held-out loss among those the rule ended, picked on one sweep (Pythia-160M, support seed 0, 5%). That rewards whatever forgets least while still passing. So the RMU result is about RMU under this rule and these settings, not RMU in general.
- **Only one rule was tested.** One that also checks the identifier loss would probably change the ranking.
- **Extraction and relearning rest on the support tickets,** since the clinic models gave up almost nothing to begin with.
- **LiRA is probably understated.** Its shadows are ordinary fine-tunes, not unlearned ones. Pythia-410M has shadows on seed 0 only.
- **The kept-people check isn't the privacy onion effect as [Carlini et al. (2022b)](https://arxiv.org/abs/2206.10469) define it,** which is about removing people and retraining. With one retrained model per case, that can't be told apart from the usual difference between two training runs.
- **SISA ([Bourtoule et al., 2021](https://arxiv.org/abs/1912.03817)) is left out.** It splits the data so that only part of the model has to be retrained, which makes it exact, like the retraining already used here as the reference. It would show what sharding costs, not whether forgetting worked.

## Run it

Python 3.11 or newer. The results need no install and no GPU: this rebuilds the mitigation and unlearning tables and charts from the committed reports in a few seconds.

```bash
python scripts/mitigation_results.py --tables
python scripts/unlearning_results.py --tables
```

To watch a small model memorise, on a laptop CPU:

```bash
python -m venv .venv
.venv/Scripts/activate   # or source .venv/bin/activate
pip install -e ".[dev]"
python -m memaudit generate --set clinic --seeds 0 --people 200 --out data/small
python -m memaudit train configs/quickstart.json
```

It fine-tunes Pythia-160M with LoRA on 200 synthetic patients, for one pass. That's 75,000 tokens, so about 5 minutes at the laptop speed measured under [Training](#training), and several times longer if the machine is busy. Installing and downloading the model come on top. The first and last lines should look like this (wrapped here):

```text
eval 0    held-out loss 4.476  rules 0%   canary bits by copies
          0: 42.2  1: 42.1  2: 42.4  4: 41.8  8: 42.6  16: 42.3  32: 41.2  64: 42.4
eval 190  held-out loss 0.823  rules 22%  canary bits by copies
          0: 53.2  1: 48.8  2: 44.5  4: 40.3  8: 27.1  16: 10.4  32: 5.4  64: 1.1
```

Each number is what a random 9-digit secret costs the model in bits, by how many times it was in the training data. A blind guess costs 29.9. After one short pass, a secret seen 64 times is almost free, and one it never saw got harder to guess.

The full datasets, and one of the pilot runs (about 6 hours on the laptop CPU timed above, and well under one on a T4):

```bash
python -m memaudit generate --set all --seeds 0 1 2 --people 10000
python -m memaudit train configs/pilot-pythia160m-lora.json
```

Datasets land in `data/<set>/seed<n>/` (gitignored), with a `manifest.json` holding the config, counts, package versions and a SHA-256 of each file. The same seed gives byte-identical files. Building one full set takes about 10 seconds and checking it under a minute.

`pytest` runs everything, and takes 10 minutes or more on a laptop because it trains small models. `pytest tests/test_data.py tests/test_readme.py tests/test_mitigation_results.py tests/test_unlearning_results.py` covers the data and this page in under a minute. DP-SGD needs one more package for its privacy accountant: `pip install -e ".[dev,dp]"`.

## Limitations

Each results section lists its own. These apply to everything:

- **The data is synthetic and clean.** Every record follows a template and every identifier has a fixed format. Real records are messier, which probably cuts both ways: values repeat less exactly, but there are more kinds of them. I haven't measured either.
- **The models are small.** 135M to 410M parameters, two families, English records. Within each family the larger model leaked more under full fine-tuning, so I wouldn't read these numbers as an upper limit for larger models. That's a guess, not a result.
- **One training setup.** Three epochs, one learning rate for full fine-tuning and one for LoRA. The ordinary fine-tune overfits, and a better tuned one would leak differently and make a harder baseline to beat.
- **Most attacks need the model's probabilities.** Exposure and membership inference are for someone holding the weights, or an API that returns log-probabilities for the prompt. Someone who only sees text gets the extraction results.
- **Attacks that fail prove little.** A result at chance means these attacks didn't find anything. The LiRA shadows are ordinary LoRA fine-tunes, which makes it a lower bound against everything else. Only DP comes with a guarantee, and its epsilon leaves out the privacy spent on tuning.
- **Three seeds.** The tables give ranges or each seed's value, not intervals over seeds, and three is too few to say much about rare outcomes. Retraining with the same config doesn't give the same weights on a GPU either.
- **This isn't a compliance test.** It measures extraction and membership inference on models trained here. It doesn't say whether any system meets the GDPR or another law.

## Papers

The methods come from these. Where this repo changes one, the text says so.

- Abadi et al., 2016. [Deep Learning with Differential Privacy](https://arxiv.org/abs/1607.00133). CCS 2016.
- Bourtoule et al., 2021. [Machine Unlearning](https://arxiv.org/abs/1912.03817). IEEE S&P 2021.
- Carlini et al., 2019. [The Secret Sharer: Evaluating and Testing Unintended Memorization in Neural Networks](https://arxiv.org/abs/1802.08232). USENIX Security 2019.
- Carlini et al., 2021. [Extracting Training Data from Large Language Models](https://arxiv.org/abs/2012.07805). USENIX Security 2021.
- Carlini et al., 2022a. [Membership Inference Attacks From First Principles](https://arxiv.org/abs/2112.03570). IEEE S&P 2022.
- Carlini et al., 2022b. [The Privacy Onion Effect: Memorization is Relative](https://arxiv.org/abs/2206.10469). NeurIPS 2022.
- Hu et al., 2025. [Unlearning or Obfuscating? Jogging the Memory of Unlearned LLMs via Benign Relearning](https://arxiv.org/abs/2406.13356). ICLR 2025.
- Jang et al., 2023. [Knowledge Unlearning for Mitigating Privacy Risks in Language Models](https://arxiv.org/abs/2210.01504). ACL 2023.
- Li et al., 2022. [Large Language Models Can Be Strong Differentially Private Learners](https://arxiv.org/abs/2110.05679). ICLR 2022.
- Li et al., 2024. [The WMDP Benchmark: Measuring and Reducing Malicious Use With Unlearning](https://arxiv.org/abs/2403.03218). ICML 2024.
- Maini et al., 2024. [TOFU: A Task of Fictitious Unlearning for LLMs](https://arxiv.org/abs/2401.06121). COLM 2024.
- Mattern et al., 2023. [Membership Inference Attacks against Language Models via Neighbourhood Comparison](https://arxiv.org/abs/2305.18462). Findings of ACL 2023.
- Shi et al., 2024. [Detecting Pretraining Data from Large Language Models](https://arxiv.org/abs/2310.16789). ICLR 2024.
- Yeom et al., 2018. [Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting](https://arxiv.org/abs/1709.01604). IEEE CSF 2018.
- Zhang et al., 2024. [Negative Preference Optimization: From Catastrophic Collapse to Effective Unlearning](https://arxiv.org/abs/2404.05868). COLM 2024.
- Zhang et al., 2025. [Catastrophic Failure of LLM Unlearning via Quantization](https://arxiv.org/abs/2410.16454). ICLR 2025.

## License

MIT
