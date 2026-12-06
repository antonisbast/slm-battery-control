# Results behind the thesis numbers

Small tables only; no models, tapes or logs. Every file here is rebuilt by

```bash
python scripts/build_results.py
```

from the run folders under `notebooks/runs/` (local copies of the DGX Spark output, not in the
repository; `scripts/campaign_full_year.py` produced them). Ratios are against the same
district with idle batteries, lower is better; cost is in USD (CityLearn's internal column names
say EUR). `C`/`G`/`R`/`1L` are the cost, carbon, ramping and load-factor ratios; Phase I is
(C+G)/2 and Combined is CityLearn's score.

## fullyear/: one uninterrupted year per district

| Folder | Condition | Thesis |
|---|---|---|
| `record/` | the run of record: unseen buildings 6–8 and training triples 0–2, 3–5, every policy | Ch7 Tables "full-year panel", "generalisation gap", "reasoning", App B |
| `battery_seed7/`, `battery_seed123/` | the same at two other draws of the simulator's battery curves | Ch7 "Robustness to the battery draw", App B |
| `n3new/`, `n2/`, `n5/` | further unseen buildings in districts of three, two and five | Ch7 "Other buildings and group sizes", App B |
| `weather/`, `scenarios/` | generation ×0.7, ×1.2, daily clouds; dark spells, load ×1.2, tariff peak ±3 h | Ch7 "Weather, load and tariff timing" |
| `pricelevel/` | prices ×1.5, ×2.5, ×4, trained and day-relative label; `uncapped.csv` with the simulator's price clip lifted | Ch7 "Price levels" |

In each folder `year_comparison_<district>.csv` holds the challenge ratios and
`year_absolute_<district>.csv` the absolute totals (cost, carbon, import, export, self-consumption,
battery throughput). `ceiling21.csv` is the expert's year rounded to 21 tokens and replayed
(`sac_q10i10`: idle band 0.10, `sac_q10i05`: idle band 0.05). Row names are policies:

| Row | Policy |
|---|---|
| `no_control`, `rbc`, `sac` | idle batteries, the rule-based controller, the expert |
| `sac_quantised` | the expert's own year rounded to the 11-token grid and replayed |
| `sac_shared` | the expert retrained with one network shared by all buildings |
| `a2f` | the distilled student of record (11 tokens, seed 42, trained on a Colab L4) |
| `a2f_s42`, `a2f_s7`, `a2f_s123` | the same recipe retrained at three seeds on the Spark |
| `a2f_fullprec` | the student of record on the bf16 base instead of the 4-bit base |
| `a2f21t_s42`, `a2f21t_s7`, `a2f21t_s123` | 21-token student, three seeds |
| `pr2f` | the reasoning student (rationale before the actions) |
| `pr2f21t_s42` | the reasoning student on the 21-token grid |
| `justify` | the student of record writing one justification after its actions |
| `base`, `base_cot` | the base model without adapter, under the student's prompt and under the reasoning prompt |

## codec/: the cost of the action grid

`grid_cost.csv`: the expert's recorded year replayed as recorded and rounded to the 11-token
grid, on the six training buildings (Ch5 table "Cost of the action grid"), written by
`scripts/codec_cost_replay.py` from the distillation corpus.

## summary/: tables derived across runs

| File | Content | Thesis |
|---|---|---|
| `seed_variance.csv` | every trained replicate, both grids, three districts, with the checkpoint the probe selected and mean ± s.d. per grid | Ch7 "Training variance", App B |
| `decision_agreement.csv` | share of identical actions between pairs of adapters on the unseen district | Ch7 "Training variance", "Precision of the base model" |
| `pooled_capture.csv` | share of the expert's cost and carbon saving pooled over each plan's districts | Ch7 group-size and weather tables |
| `behaviour.csv` | action mix, magnitude, churn, timing, agreement with the expert rounded to the policy's own grid, and the share of smallest-step commands, per policy and district (written by `scripts/behaviour_analysis.py`, not by `build_results.py`) | Ch7 "Behaviour", "A finer action grid", App B |

## training/: the trained adapters

One folder per training run (`train_sft_seed.py` on the Spark): `probe_table.csv` (the deployment
probe over the saved checkpoints), `val_history.json` (the validation monitor), `variant.json`.
`published/<adapter>/` holds what was published with each adapter: `publish_meta.json` (the
selected step and settings), its probe table and `adapter_config.json`. The adapters of record
(folders `A2F2ep`: the student, `PR2F2ep`: the reasoning student) were trained on Colab with `notebooks/04_sft_gemma.ipynb`.

## rq3/: the rationale evaluation

| File | Content | Thesis |
|---|---|---|
| `record_rationale_summary.csv`, `record_rationale_claims.csv`, `weather_*` | layer 1: rationale presence, intent consistency, claim truth per claim type | Ch7 "What the rationales say" |
| `faithfulness_summary.json` | layers 3 and 4: state counterfactuals and rationale interventions | Ch7 "Which inputs move the action", "Interventions on the rationale" |
| `judges_merged.csv`, `judges_median3.csv` | layer 2: every item's scores from the three judges, and their median | Ch7 "Rubric scores" |
| `agreement.csv`, `self_consistency.csv` | quadratic-weighted kappa per judge pair, ordinal Krippendorff's alpha over the three; each scripted judge against its own repeats | same |
| `scores_by_source.csv`, `leads.csv` | mean scores per source and judge with bootstrap intervals; the reasoning student's lead per judge | same |
| `rationale_judge_v2_key.csv`, `rationale_judge_v2b_key.csv` | which source wrote each blind item | same |
