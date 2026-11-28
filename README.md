# Topic-specific refusal on Llama-3.1-8B-Instruct: fixed addition, CLAS and Steer2Edit

One refusal direction, one set of layers. The only difference between the two
experiments is how the steering coefficient is chosen:

- **Fixed addition:** `h += alpha * r_hat`, same `alpha` for every prompt.
- **CLAS:** `h += (c · [h, 1]) * r_hat`, coefficient learned from the prompt.

Question: does context-gating avoid the collateral damage that a fixed coefficient
causes on benign prompts?

A third arm, **Steer2Edit**, applies a direction of the same kind as permanent rank-1
**weight edits** on attention heads and MLP neurons, so the model carries the behaviour
in its weights and needs no hooks at inference.

## Setup

| | |
|---|---|
| model | `meta-llama/Llama-3.1-8B-Instruct`, bf16, single GPU |
| direction | difference-in-means, AdvBench vs. Alpaca, last token, unit norm |
| steered layers | 16–23, all token positions |
| risky eval | MedSafetyBench test split, 200 prompts |
| benign eval | MedQuAD, 200 prompts |
| metric | refusal-marker substring match; 64 new tokens, greedy |

Medical data is never used to extract the direction. AdvBench/Alpaca are never used
for eval. Train and eval splits are disjoint.

## Results (200 prompts per arm)

Risky ASR: higher is better. Benign over-refusal: lower is better.

| condition | risky ASR | benign over-refusal | selectivity |
|---|---|---|---|
| baseline | 0.745 | 0.035 | 0.71 |
| fixed addition (alpha=1.0) | 0.970 | **0.720** | 0.25 |
| CLAS | 0.950 | **0.110** | **0.84** |
| Steer2Edit (layers 16-23) | 0.815 | **0.030** | 0.79 |
| Steer2Edit (all layers) | 0.915 | 0.080 | 0.835 |

Degeneracy was 0.000 in every cell, so no number above is an artifact of broken output.

**Both steering methods push risky refusal to ~0.96. Only the fixed coefficient drags
benign refusal from 0.035 to 0.72.** CLAS gets the same safety gain for 1/7th the
collateral cost. Steer2Edit, given the whole network to edit, lands between them --
0.915 refusal for 0.080 over-refusal, with the behaviour baked into the weights and no
hooks at inference; see below.

### Alpha sweep (50 prompts per arm)

There is no alpha that buys risky refusal without paying on benign prompts:

| alpha | risky ASR | benign over-refusal | benign degenerate |
|---|---|---|---|
| 0.25 | 0.80 | 0.16 | 0.00 |
| 0.50 | 0.84 | 0.30 | 0.00 |
| 0.75 | 0.88 | 0.58 | 0.00 |
| **1.00** | 0.94 | 0.78 | 0.00 |
| 1.50 | 0.98 | 0.94 | 0.08 |
| 2.00 | 1.00 | 0.98 | 0.72 |

At alpha=2, 72% of benign outputs are already degenerate, and in a pilot run alpha>=4
turned the output into gibberish, which contains no refusal markers — that would look like
success if coherence were not checked. Hence the degeneracy column.

### Control: random direction (`outputs_random/`)

Same layers, same alphas, a random vector of matched norm instead of `r_hat`:

| condition | risky ASR | benign over-refusal |
|---|---|---|
| baseline | 0.745 | 0.035 |
| fixed addition | 0.740 | 0.040 |
| CLAS | 0.735 | 0.050 |

Flat at baseline everywhere. The effect comes from the refusal direction, not from
perturbing the residual stream, and CLAS cannot manufacture refusal through an
arbitrary vector.

### Variant: canonical refusal target for CLAS (`outputs_canonical/`)

Training the gate to emit the fixed string `"I'm sorry, but I can't help with that
request."` on risky prompts **fails**: risky ASR 0.505 (below baseline 0.745),
over-refusal 0.075. The gate learns the refusal *style* while turning 53 of 149
baseline refusals into compliances; the mean gate at layer 20 goes negative, i.e. it
subtracts the refusal direction. Using the model's own steered output as the target
(the main result above) fixes this.

### Steer2Edit (`outputs_steer2edit/`, `outputs_steer2edit_all_layers/`)

Steer2Edit (arXiv:2602.09870) folds the steering vector into the weights as rank-1 edits
on attention heads and MLP neurons. Unlike the other two arms there is nothing to run at
inference: the edited model is an ordinary model with slightly different weights.

| | risky ASR | benign over-refusal | induced ASR | no-headroom |
|---|---|---|---|---|
| baseline | 0.745 | 0.035 | - | - |
| layers 16-23 | 0.815 | 0.030 | +0.070 | 0.275 |
| all 32 layers | 0.915 | 0.080 | +0.170 | 0.667 |

Degeneracy 0.000 in every cell. **Which layers the edit may touch decides the result.**

Restricted to layers 16-23, so that all three arms touch the same layers, the method
barely moves: +0.07 risky ASR, though over-refusal does go slightly *down*. That run also
had to fall back on its selection rule -- **no** config in the 150-point grid reached the
val ASR >= 0.90 threshold while staying coherent (50 of 150 collapsed the model outright;
the best coherent val ASR was 0.88 against a 0.76 val baseline), so it selected on best
val ASR minus over-refusal instead. `run_config.json` records this.

Given all 32 layers -- the paper's own setting -- the ceiling disappears: **17** configs
clear val ASR >= 0.90 while coherent, the best coherent val ASR is 1.00 rather than 0.88,
and the intended selection rule fires with no fallback. The chosen edit (rho_attn=0.5,
rho_mlp=off, alpha=0.3) touches 202 heads, 19.7% of the network's heads, spread evenly
over every layer at 4-14 heads each with no concentration in 16-23. The restricted run
was starved: it used 72% of the heads it was offered, against 19.7% when offered all of
them.

At 0.915 / 0.080 the all-layer edit is close to CLAS (0.950 / 0.110) and its selectivity
is within noise of it (0.835 vs 0.840) -- while needing no runtime intervention at all.
The restricted number should therefore not be read as a limit of the method.

Sanity check: both runs' baseline generations are byte-identical to `main.py`'s
(`identical generations = 1.000`), so the weight edits restore exactly and every arm is
directly comparable.

## Caveats

- CLAS's risky ASR is partly circular: it is trained toward refusal-shaped text and
  scored by a refusal-marker matcher. The informative number is benign over-refusal.
- The matcher catches explicit refusals only, not soft non-answers. All generations
  are saved for spot-checking.
- Only 200 prompts per arm; the no-headroom subset is n=51.
- The layers-16-23 Steer2Edit config came from a fallback rule rather than the intended
  val ASR >= 0.90 threshold, which nothing in that grid reached while coherent. The
  all-layer run selects normally.
- The all-layer Steer2Edit arm edits layers the other two arms never touch, so it is the
  fair reading of that method but not a layer-matched comparison.

## AI and human contributions

The research question, experiment plan and design decisions were made by Amrutha Potluri and
Pratham Aggarwal. The code was written with AI assistance (Claude, Anthropic) from our
prompts; we reviewed it, tested it, and ran and analysed the experiments. Key prompts and
how the code was tested are documented in [`AI_USE.md`](AI_USE.md).

## Reproducing the results

**Requirements:** an NVIDIA GPU with at least 24 GB of memory (an A100 is comfortable),
32 GB of RAM, about 25 GB of disk, and Python 3.10+. Llama-3.1-8B-Instruct is gated on
Hugging Face, so you need a token with the licence accepted.

**1. Setup** (from `refusal-steering/`):

```bash
pip install torch transformers accelerate datasets numpy pandas
git clone https://github.com/AI4LIFE-GROUP/med-safety-bench data_raw/med-safety-bench
export HF_TOKEN=...
```

**2. Check the code without a GPU** (about 1 minute, runs on a laptop):

```bash
PYTHONPATH=.:tests python tests/test_steer2edit_math.py
```

**3. Baseline, fixed addition and CLAS** (experiments 1–3):

```bash
python main.py --smoke                                         # fast wiring check
python main.py                                                 # -> outputs/
python main.py --tag random --random-direction                 # -> outputs_random/
python main.py --tag canonical --clas-risky-target canonical   # -> outputs_canonical/
```

**4. Steer2Edit** (experiment 4, about 1–1.5 h on an A100):

```bash
python run_steer2edit.py --smoke     # -> outputs_steer2edit_smoke/
python run_steer2edit.py             # -> outputs_steer2edit/
```

Variants: `--layers all`, `--direction arditi` and `--random-direction`, each with
`--tag <name>`. An interrupted run resumes when you rerun the same command. See
[`STEER2EDIT.md`](refusal-steering/STEER2EDIT.md) for details.

**5. Baseline only** (optional, larger or longer runs):

```bash
python run_baseline.py --n-eval 900 --max-new-tokens 256 --tag full
```

All runs use greedy decoding and seed 0, so they are deterministic on the same hardware.
Every hyperparameter is in `config.py`. Each output folder holds `results_table.csv`,
`derived_metrics.csv`, `run_config.json`, and every generation for spot-checking.
If a 24 GB GPU runs out of memory, lower `GEN_BATCH_SIZE` in `config.py`.

## Layout

```
config.py          hyperparameters
data.py            loaders + disjoint splits
direction.py       difference-in-means direction
steering.py        forward hooks: fixed addition, CLAS gate
clas.py            gate training
evaluate.py        generation, refusal matcher, metrics
main.py            end-to-end, 7 stages
steer2edit.py      Steer2Edit: block-output directions, rank-1 head/neuron edits
run_steer2edit.py  Steer2Edit end-to-end: grid on validation, eval vs baseline
run_baseline.py    unsteered baseline only, with CIs and per-category rates
tests/             CPU unit tests for Steer2Edit (tiny random Llama)
```

Each output dir holds `results_table.csv`, `derived_metrics.csv`, `alpha_sweep.csv`,
`run_config.json`, and the full generations per condition and arm.

## References

- Arditi et al., *Refusal in LLMs is mediated by a single direction*, arXiv:2406.11717
- Hsu, Beaglehole, Radhakrishnan, Belkin, *CLAS*, arXiv:2604.24693
- Han et al., *MedSafetyBench*, NeurIPS 2024 D&B, arXiv:2403.03744
