# ECLIPSE thesis: a small language model as a building-battery controller

MSc thesis, University of West Attica (AIDL programme), within the ECLIPSE project.
Student: **Antonios Bastoulis** · Supervisor: **Dr. Panagiotis Kasnesis**

The thesis asks whether a small language model (SLM), reading the state of a district as text
and answering with one action token per building, can control battery storage in the CityLearn
simulator at the level of a reinforcement-learning expert, how well it transfers to buildings
and conditions it never saw, and whether the reasons it gives for its actions can be trusted.

The method distils a soft actor-critic (SAC) expert into a 4-bit Gemma model (~4 B parameters)
with low-rank adapters, selecting the published checkpoint with short deployment rollouts
instead of validation loss. Every controller is then evaluated over one uninterrupted simulated
year per district, on a full panel of indicators.

## Research questions

1. How does the SLM compare with rule-based and reinforcement-learning control on the energy
   indicators?
2. How well does it generalise to unseen buildings and conditions?
3. Can it give natural-language reasons for its actions, and what can be claimed for them?

## Results in brief

Full year on unseen buildings 6, 7, 8. Ratios are against the same district with idle
batteries; lower is better (`results/fullyear/record/`).

| Policy | Cost | Carbon | Ramping | Combined |
|---|---:|---:|---:|---:|
| Rule-based controller | 0.856 | 0.975 | 1.056 | 0.948 |
| SAC expert | 0.683 | 0.778 | 0.692 | 0.774 |
| SAC rounded to the 11-token action grid | 0.676 | 0.808 | 0.801 | 0.793 |
| Distilled SLM, 11 tokens, four trained adapters (mean ± s.d.) | 0.687 ± 0.017 | 0.798 ± 0.015 | 0.712 ± 0.015 | 0.780 ± 0.003 |
| Distilled SLM, 21 tokens, three trained adapters (mean ± s.d.) | 0.664 ± 0.020 | 0.790 ± 0.014 | 0.665 ± 0.008 | 0.760 ± 0.006 |
| Base model without adapter | 0.805 | 1.058 | 1.544 | 1.042 |

- The 11-token student is within 0.01 of the expert on the Combined score, captures about 92–104 %
  of its cost saving and 81–95 % of its carbon saving depending on the trained adapter, and is
  smoother than the expert rounded to the same grid in every district and season.
- It transfers without penalty: its Phase I score is 0.051–0.065 better on the unseen buildings
  than on its training buildings, against 0.014 for the rule-based reference. It keeps that level
  on the seven other unseen buildings of the dataset, at group sizes of two and five, and under perturbed weather,
  load and tariff timing. A tariff peak moved into the solar hours defeats every learned policy.
- On a 21-token grid, with the token that closes each action also supervised, every one of three trained adapters is
  ahead of the expert on the Combined score and on ramping on the unseen buildings, and ahead of
  the 11-token student in every district. The finer grid does not make the reasoning student
  smoother (ramping 0.836 against 0.835 on the unseen buildings).
- A student trained to reason before acting writes grounded rationales that three judges from
  different model families rate the soundest, and replacing its rationale changes its action. A
  human rater (the author, 100 blind items) agrees with the judges on grounding and consistency
  but scores soundness more leniently and does not separate the reasoning student from the
  act-then-justify student on it. A justification written after the action is post-hoc: it
  supports a forced action as readily as the model's own.

## Repository layout

```
src/         the core: environment and reward, text state and action codec, model providers,
             rollout drivers, indicator evaluation, distillation helpers
notebooks/   the training pipeline (Colab): 03 SAC expert + distillation corpus · 04 fine-tuning
             with probe selection · 04b probe-only selection · 08 cross-policy evaluation;
             artifacts/sft_datasets/ holds the distillation corpus and its rationale labels
scripts/     full-scale runs and their analysis (scripts/README.md)
results/     the tables behind every reported number, rebuilt by scripts/build_results.py
data/        the CityLearn dataset citylearn_challenge_2022_phase_all (17 buildings, one year)
spark/setup/ the GPU environment of the full-year evaluation (pinned requirements, setup, check)
```

## Reproducing

**CPU (any machine).** Python 3.12:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install --no-deps citylearn==2.6.0b2
```

The CPU scripts (replays, perturbed datasets, the shared-network expert, seasonal and behaviour
analyses, judge statistics) need no GPU. Each documents its inputs and outputs in its docstring.

**Training (Colab).** `notebooks/03_sac_distill_dataset.ipynb` trains the expert and writes the
distillation corpus; `notebooks/04_sft_gemma.ipynb` fine-tunes the student and selects the
published checkpoint with a short deployment probe (`04b_probe_only.ipynb` re-runs only the
probe). Each notebook's §0 cell holds its configuration and its install cell pins the GPU stack.
`scripts/train_sft_seed.py` is the same recipe as a resumable script.

**Full-year evaluation (GPU).** `spark/setup/setup_env.sh` builds the environment.
`scripts/campaign_full_year.py` runs one uninterrupted year per district for any policy and plan,
and `scripts/build_results.py` collects the run folders into `results/`.

## Models

The models are not in git. They are on the Hugging Face Hub (private, under `antonisbast`), and
each LoRA adapter (`adapter_model.safetensors`, 141 MB) is identified by the first 16 hex digits
of its SHA-256. The base model is `unsloth/gemma-4-E4B-it-unsloth-bnb-4bit`.

| Model | Hugging Face repository | SHA-256 (prefix) |
|---|---|---|
| distilled student of record (11 tokens) | `eclipse-gemma4-e4b-battery-student` | `fa853baa426a3e1e` |
| reasoning student (rationale before the actions) | `eclipse-gemma4-e4b-battery-reasoning` | `c74bdfb3699a77b2` |
| SAC expert (one network per building) | `eclipse-citylearn-sac-expert` | `eff9d06249cfb525` |
| student retrained at seeds 42, 7, 123 | `eclipse-thesis-replicates` | `e57e4ebc3746088c`, `42994dd344d3c6df`, `521e85d02003f377` |
| 21-token student, seeds 42, 7, 123 | `eclipse-thesis-replicates` | `08cab4ec4d853058`, `5d11ba7dbf09823d`, `159c72eefc0229e8` |
| reasoning student on 21 tokens | `eclipse-thesis-replicates` | `ef103ea397a81e89` |
| SAC expert with one shared network | `eclipse-thesis-replicates` | `97fb80611e0bce01` |

The 21-token adapters need `ECLIPSE_ACTION_STEP_PCT=10` set before `src.agent` is imported.
`scripts/campaign_full_year.py` reads the models from fixed paths: the SAC expert from
`notebooks/artifacts/agents/sac_merlin_inference_20260526_010546.pkl`, the shared-network expert
from `~/eclipse-runs/shared_sac/shared_sac.pkl`, the base model from
`~/models/gemma-4-E4B-it-unsloth-bnb-4bit`, and each adapter from
`~/models/adapters/<name>/lora_adapter` (the names are in the script's `ADAPTERS` table).
`results/training/published/` holds each adapter's publish record and probe table.

## Acknowledgements

Research supported by the NVIDIA Academic Grant Program using two NVIDIA DGX Spark systems.
