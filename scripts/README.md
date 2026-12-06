# scripts/

Non-interactive programs for the full-scale runs and their analysis. Each one imports the
reproducible core from `src/`, takes its parameters on the command line and documents them in
its docstring (`python scripts/<name>.py --help`). GPU scripts ran on the DGX Spark (environment in `spark/setup/`). CPU scripts run anywhere. The
last column names the thesis section each script supports.

## Training

| Script | Device | What it does | Thesis |
|---|---|---|---|
| `gen_cot_labels.py` | API | writes rationale labels for a 20 % stratified slice of the distillation corpus with the Claude Batches API (the labels of record are `notebooks/artifacts/sft_datasets/cot_labels_..._20260630_125224.jsonl`) | Ch5 |
| `train_sft_seed.py` | GPU | the student's training recipe (`notebooks/04_sft_gemma.ipynb`) as a resumable script: train, select a checkpoint with the deployment probe, publish. Options: `--seed`, `--step 10 --supervise-terminator` (21-token grid, corpus re-tokenised, closing token supervised), `--cot` (the reasoning student) | Ch7 "Training variance", "A finer action grid" |
| `probe_state_ceiling.py` | CPU | how much of the expert's decision the text state carries: classifiers predict the expert's token from the rendered fields, with and without last net | Ch5 "How much the state carries" |
| `codec_cost_replay.py` | CPU | the expert's recorded year replayed as recorded and rounded to the 11-token grid; writes `results/codec/grid_cost.csv` | Ch5 "Cost of the action grid" |
| `train_shared_sac.py` | GPU or CPU | the expert retrained with one network, buffer and normalisation shared by all buildings | Ch7 "A shared-network expert" |

## Evaluation

| Script | Device | What it does | Thesis |
|---|---|---|---|
| `campaign_full_year.py` | GPU | the evaluation protocol: one uninterrupted year per district for every policy (`--arm`), on any plan (`--plan record, n3new, n2, n5, weather, scenarios, pricelevel`), resumable; `--arm report` writes the year tables | Ch6, Ch7 |
| `make_weather_variants.py` | CPU | writes the perturbed copies of the dataset (weather, load, tariff timing, price level) the plans read | Ch6 "Further evaluation conditions" |
| `pricelevel_uncapped.py` | CPU | replays the price-level runs with the simulator's 1 USD/kWh price clip lifted | Ch7 "Price levels" |
| `quantised_ceiling.py` | CPU | the expert's year rounded to any grid width and replayed, for every district of a plan | Ch7 "What the action grid costs" |
| `full_kpis_replay.py` | CPU | replays every finished run from its saved actions, checks that the replay reproduces each saved result, and writes the series `seasonal_kpis.py` reads | Ch7 "Seasonal structure" (input) |
| `seasonal_kpis.py` | CPU | seasonal and monthly indicators cut from the continuous year | Ch7 "Seasonal structure", App B |
| `behaviour_analysis.py` | CPU | action mix, magnitude, churn, timing and agreement with the expert, per policy, on each policy's own grid; writes `results/summary/behaviour.csv` | Ch7 "Behaviour", "A finer action grid", Ch8 |

## Rationale evaluation (RQ3)

| Script | Device | What it does | Thesis |
|---|---|---|---|
| `rationale_analysis.py` | CPU | layer 1: intent consistency and claim grounding on every answer of the year | Ch7 "What the rationales say" |
| `rationale_judge_sample.py` | CPU | draws the blind stratified sample for the rubric (`--v2`: 100 per source, two batches) and the human-rating subset | Ch5, Ch7 |
| `rationale_judge_rubric_v2.md` | | the frozen rubric, given verbatim to every rater | Ch5 |
| `rationale_judge_api.py` | API | scores the sample with an external judge (Kimi K3, DeepSeek Flash), every request logged, resumable | Ch7 "Rubric scores" |
| `rationale_human_sheet.py` | CPU | builds a self-contained rating page (one HTML file, opened from disk) for the human rater of the blind 100-item subset; exports `human_scores_<rater>.csv` | Ch5, Ch7 "Rubric scores" |
| `rationale_judge_agreement.py` | CPU | judge agreement (weighted kappa, ordinal Krippendorff's alpha), judge self-consistency, scores per source; human raters against the judges (kappa, Gwet's AC2, exact and within-one agreement) and the reasoning student's lead per human rater once their scores exist | Ch7 "Rubric scores" |
| `rationale_faithfulness.py` | GPU | layers 3 and 4: state counterfactuals and interventions on the rationale | Ch7 "Which inputs move the action", "Interventions on the rationale" |

## Results

| Script | What it does |
|---|---|
| `build_results.py` | collects the tables behind the thesis numbers from the run folders into `results/` (see `results/README.md`) |

API keys for the judge and label scripts are read from a local `.env` (not tracked).
