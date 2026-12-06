"""Train the distilled student with the recipe of record (nb04 §4–§9), probe-select a
checkpoint and publish the adapter. Resumable (checkpoints every 100 steps).

  --seed S                training seed
  --step 10               21-token grid (corpus re-tokenised at 10 % steps)
  --supervise-terminator  also supervise the token that closes each action (21 tokens)
  --cot                   reasoning student: rationale labels joined, thought weight 0.5

Usage (GPU machine, venv active):
  python scripts/train_sft_seed.py --seed 7
  python scripts/train_sft_seed.py --seed 42 --step 10 --supervise-terminator [--cot]
  python scripts/train_sft_seed.py --seed 7 --max-steps 30 --out /tmp/sft_smoke --no-probe
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

log = logging.getLogger("train_sft_seed")

CORPUS = REPO / "notebooks/artifacts/sft_datasets/sac_merlin_distill_20260707_002108.jsonl"
# Rationale labels of the reasoning student; they name no action token, so they fit any grid.
COT_LABELS = REPO / "notebooks/artifacts/sft_datasets/cot_labels_sac_merlin_distill_20260630_125224.jsonl"
COT_WEIGHT = 0.5  # thought-span loss weight of the reasoning student (Appendix C)
MODEL_DIR = Path.home() / "models/gemma-4-E4B-it-unsloth-bnb-4bit"
MODEL_ID = "unsloth/gemma-4-E4B-it"
MAX_SEQ_LEN, MAX_NEW_TOKENS = 1024, 130
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.0
EPOCHS, BATCH_SIZE, GRAD_ACCUM, LEARNING_RATE = 2, 2, 8, 2e-5
VAL_FRAC, EVAL_EVERY_STEPS, VAL_SAMPLE_N = 0.05, 100, 60
EARLY_STOP_PATIENCE, EARLY_STOP_MIN_DELTA, EARLY_STOP_MIN_STEP = 100, 1e-3, 100
COLLAPSE_GATE, ENTROPY_FLOOR, COLLAPSE_PATIENCE = 0.65, 1.5, 3
PROBE_T0S, PROBE_STEPS, PROBE_BUILDINGS, PROBE_EVERY = [1440, 5808], 168, [0, 1, 2], 200
PROBE_GATE_FALLBACK, PROBE_GATE_THROUGHPUT = 0.05, 20.0
DATASET_NAME = "citylearn_challenge_2022_phase_all"
N_BUILDINGS = 3


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def retokenise(raw: list[dict], step: int) -> None:
    """Re-tokenise every row's actions at the live grid width, in place (canary at step 20)."""
    from src.agent import ACTION_STEP_PCT, action_to_token
    from src.sft import parse_current_socs

    assert ACTION_STEP_PCT == step, f"src.agent width {ACTION_STEP_PCT} != --step {step}"
    tok = re.compile(r"<action building=(\d+)>([A-Z_0-9]+)</action>")

    def at20(a: float, soc: float) -> str:  # the 11-bin rule, independent of the live width
        if abs(a) < 0.10:
            return "IDLE"
        d = "CHARGE" if a > 0 else "DISCHARGE"
        if (d == "DISCHARGE" and soc <= 0.03) or (d == "CHARGE" and soc >= 0.97):
            return "IDLE"
        u = int(round(min(abs(a), 1.0) * 100))
        return f"{d}_{max(20, min(100, ((u + 10) // 20) * 20))}"

    n = bad = 0
    for r in raw:
        socs = parse_current_socs(r["prompt"])
        orig = [t for _, t in tok.findall(r["response"])]
        n += len(orig)
        bad += sum(o != at20(a, s) for o, a, s in zip(orig, r["actions_float"], socs))
        r["response"] = "\n".join(f"<action building={i}>{action_to_token(a, soc=s)}</action>"
                                   for i, (a, s) in enumerate(zip(r["actions_float"], socs)))
    log.info("re-tokenised at step %d; 11-bin canary: %d of %d stored tokens reproduced", step, n - bad, n)
    assert bad <= 0.001 * n, f"11-bin canary failed: {bad} of {n} tokens differ"


def join_cot(raw: list[dict], train: list[dict], val: list[dict]) -> list[dict]:
    """nb04 §5's CoT join; labelled rows the no-op filter dropped return as thought-only rows."""
    labels = {}
    for line in COT_LABELS.read_text().strip().split("\n"):
        d = json.loads(line)
        labels[(d["t"], tuple(d["slice"]))] = d["cot"]
    for r in train:
        r["cot_text"] = labels.get((r["t"], tuple(r["slice"])))
    seen = {(r["t"], tuple(r["slice"])) for r in train} | {(r["t"], tuple(r["slice"])) for r in val}
    by_key = {(r["t"], tuple(r["slice"])): r for r in raw}
    recovered = [dict(by_key[k], cot_text=txt, cot_recovered=True)
                 for k, txt in labels.items() if k not in seen and k in by_key]
    log.info("CoT labels %s: %d of %d train rows labelled, %d thought-only rows recovered",
             COT_LABELS.name, sum(1 for r in train if r["cot_text"]), len(train), len(recovered))
    return train + recovered


def load_rows(step: int = 20) -> tuple[list[dict], list[dict], list[dict]]:
    """Corpus → (re-tokenise) → no-op filter → periodic split; returns (all, train, val)."""
    from src.sft import filter_uninformative_rows, parse_current_socs, split_train_val_periodic

    raw = [json.loads(line) for line in CORPUS.read_text().strip().split("\n")]
    probe = raw[min(20, len(raw) - 1)]
    assert len(parse_current_socs(probe["prompt"])) == len(probe["actions_float"])
    pcts = {int(m) for r in raw[:400] for m in re.findall(r"(?:CHARGE|DISCHARGE)_(\d+)", r["response"])}
    assert all(p % 20 == 0 for p in pcts), f"not an 11-bin corpus: {sorted(pcts)}"
    assert not any("History" in r["prompt"] for r in raw), "History block in corpus"
    assert "last net=" in probe["prompt"], "pre-parity corpus (no last net)"
    if step != 20:
        retokenise(raw, step)
    rows = filter_uninformative_rows(raw)
    train, val = split_train_val_periodic(rows, val_frac=VAL_FRAC, n_blocks=12)
    for r in train:
        r["cot_text"], r["cot_recovered"] = None, False
    log.info("corpus %s: raw %d, filtered %d, train %d, val %d", CORPUS.name, len(raw), len(rows),
             len(train), len(val))
    return raw, train, val


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default=None, help="default ~/eclipse-runs/sft_seeds/seed<S>")
    ap.add_argument("--publish", default=None, help="default ~/models/adapters/A2F2ep_seed<S>")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke test only")
    ap.add_argument("--no-probe", action="store_true", help="train only (smoke test)")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--step", type=int, default=20, choices=[20, 10],
                    help="action grid width in %% of rated power: 20 = 11 tokens (record), 10 = 21 tokens")
    ap.add_argument("--supervise-terminator", action="store_true",
                    help="also supervise the token closing each action (needed at --step 10, where "
                         "CHARGE_10 is a token prefix of CHARGE_100)")
    ap.add_argument("--cot", action="store_true",
                    help="the reasoning student: rationale labels joined, thought supervised at 0.5, "
                         "CoT prompt on labelled rows and in the probe")
    ap.add_argument("--probe-steps", type=int, default=PROBE_STEPS, help="shorter probe windows (smoke test only)")
    args = ap.parse_args()
    if args.step == 10 and not args.supervise_terminator:
        ap.error("--step 10 needs --supervise-terminator (without it CHARGE_10 and CHARGE_100 share "
                 "an unsupervised closing token; that run is not reported)")
    # src.agent reads the grid width at import: set it before anything imports src.
    assert "src.agent" not in sys.modules
    os.environ["ECLIPSE_ACTION_STEP_PCT"] = str(args.step)
    grid = ("" if args.step == 20 else "_21bin") + ("_term" if args.supervise_terminator else "")
    name = "PR2F2ep" if args.cot else "A2F2ep"
    tag = grid + ("_cot" if args.cot else "")
    # One run folder per variant: a finished folder is skipped (TRAINED flag).
    out = Path(args.out or Path.home() / f"eclipse-runs/sft_seeds/seed{args.seed}{tag}")
    publish = Path(args.publish or Path.home() / f"models/adapters/{name}{grid}_seed{args.seed}")
    ck_dir = out / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "train.log")])
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

    import torch
    from unsloth import FastModel  # must precede transformers / peft
    from unsloth.chat_templates import get_chat_template

    seed_everything(args.seed)
    model, tokenizer = FastModel.from_pretrained(
        model_name=str(MODEL_DIR), max_seq_length=MAX_SEQ_LEN, dtype=None,
        load_in_4bit=True, full_finetuning=False)
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-4")
    model = FastModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, bias="none",
        random_state=args.seed)

    import inspect

    from datasets import Dataset
    from transformers import Trainer, TrainingArguments

    from src.agent import make_prompt
    from src.sft import (action_class_counts, build_weighted_action_example, class_balanced_weights,
                         make_action_mse_callback_cls, make_weighted_ce_collator,
                         make_weighted_ce_trainer_cls)

    raw_rows, train_rows, val_rows = load_rows(args.step)
    if args.cot:
        train_rows = join_cot(raw_rows, train_rows, val_rows)
    cot_w = COT_WEIGHT if args.cot else 0.0
    system_nocot = make_prompt(N_BUILDINGS, cot=False)
    system_cot = make_prompt(N_BUILDINGS, cot=True)
    system_probe = system_cot if args.cot else system_nocot
    from src.agent import ACTION_VOCAB
    assert len(ACTION_VOCAB) == 200 // args.step + 1 and f"CHARGE_{args.step}," in system_nocot
    log.info("action grid: step %d, %d tokens", args.step, len(ACTION_VOCAB))
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)
    text_tok.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def to_text(row: dict) -> str:
        cot = row.get("cot_text")
        system = system_cot if cot else system_nocot
        response = f"<thought>{cot}</thought>\n{row['response']}" if cot else row["response"]
        msgs = [{"role": "user", "content": f"{system}\n\n{row['prompt']}"},
                {"role": "assistant", "content": response}]
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)

    texts = [to_text(r) for r in train_rows]
    lens = np.asarray([len(i) for i in text_tok(texts, add_special_tokens=False)["input_ids"]])
    assert int((lens > MAX_SEQ_LEN).sum()) == 0, "rows exceed MAX_SEQ_LEN"
    class_w = class_balanced_weights(action_class_counts(train_rows), alpha=0.5, max_ratio=6.0)
    weighted = [ex for ex in (build_weighted_action_example(t, tokenizer, class_w, MAX_SEQ_LEN,
                                                            cot_weight=cot_w,
                                                            supervise_actions=not r.get("cot_recovered", False),
                                                            supervise_terminator=args.supervise_terminator)
                                              for t, r in zip(texts, train_rows))
                if ex is not None]
    assert len(weighted) > 0.95 * len(texts), "too many rows lost their action span"
    ds_w = Dataset.from_list(weighted)
    log.info("train examples %d (token len max %d), class weights %s", len(ds_w), lens.max(),
             {k: round(v, 3) for k, v in class_w.items()})

    report_to = "none"
    if not args.no_wandb:
        try:
            import wandb
            wandb.init(project="eclipse-thesis", name=f"sft_{name}{tag}_seed{args.seed}", resume="allow",
                       id=f"sft-{name.lower()}{tag.replace('_', '-')}-seed{args.seed}"
                          + ("-smoke" if args.max_steps else ""),
                       config=dict(model=MODEL_ID, bin_mode=args.step,
                                   supervise_terminator=args.supervise_terminator,
                                   lr=LEARNING_RATE, lora_r=LORA_R,
                                   lora_alpha=LORA_ALPHA, epochs=EPOCHS, batch=BATCH_SIZE,
                                   accum=GRAD_ACCUM, cot_weight=cot_w, seed=args.seed,
                                   dataset=CORPUS.name, n_train=len(ds_w), n_val=len(val_rows),
                                   publish="deployment_probe", probe_t0s=PROBE_T0S,
                                   probe_steps=PROBE_STEPS, host="dgx-spark"))
            report_to = "wandb"
        except Exception as e:  # noqa: BLE001
            log.warning("wandb unavailable (%s) — training without it", type(e).__name__)

    targs = TrainingArguments(
        output_dir=str(ck_dir), num_train_epochs=EPOCHS,
        max_steps=args.max_steps if args.max_steps else -1,
        per_device_train_batch_size=BATCH_SIZE, gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE, logging_steps=25, save_strategy="steps",
        save_steps=EVAL_EVERY_STEPS, save_total_limit=None, lr_scheduler_type="cosine",
        warmup_steps=100, seed=args.seed, bf16=True, report_to=report_to,
        remove_unused_columns=False, label_names=["labels"])
    kw = dict(model=model, args=targs, train_dataset=ds_w, data_collator=make_weighted_ce_collator(tokenizer))
    kw["processing_class" if "processing_class" in inspect.signature(Trainer.__init__).parameters
       else "tokenizer"] = tokenizer
    trainer = make_weighted_ce_trainer_cls()(**kw)
    val_cb = make_action_mse_callback_cls()(
        tokenizer=tokenizer, val_rows=val_rows, system_prompt=system_nocot, n_buildings=N_BUILDINGS,
        eval_every_steps=EVAL_EVERY_STEPS, patience=EARLY_STOP_PATIENCE,
        min_delta=EARLY_STOP_MIN_DELTA, max_new_tokens=90, val_sample_n=VAL_SAMPLE_N,
        is_gemma=True, min_step=EARLY_STOP_MIN_STEP, collapse_gate=COLLAPSE_GATE, max_fallback=0.5,
        entropy_floor=ENTROPY_FLOOR, collapse_patience=COLLAPSE_PATIENCE)
    trainer.add_callback(val_cb)

    done_flag = out / "TRAINED"
    meta = {"step": args.step, "cot": args.cot, "supervise_terminator": args.supervise_terminator}
    meta_path = out / "variant.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
        raise RuntimeError(f"{out} belongs to another variant: {meta_path.read_text()}")
    if not meta_path.exists() and done_flag.exists():
        raise RuntimeError(f"{out} is a finished run of unknown variant; refusing to reuse it")
    meta_path.write_text(json.dumps(meta))
    if not done_flag.exists():
        resume = any(ck_dir.glob("checkpoint-*"))
        FastModel.for_training(model)
        model.train()
        t0 = time.time()
        trainer.train(resume_from_checkpoint=True if resume else None)
        log.info("SFT done in %.0fs (resumed=%s)", time.time() - t0, resume)
        final = ck_dir / f"checkpoint-{int(trainer.state.global_step)}"
        if not final.is_dir():
            model.save_pretrained(str(final))
        (out / "val_history.json").write_text(json.dumps(val_cb.history, indent=1, default=float))
        done_flag.write_text(str(int(trainer.state.global_step)))
    if args.no_probe:
        log.info("--no-probe: stopping after training")
        return

    # ── §8 deployment probe ─────────────────────────────────────────────────
    import pandas as pd

    from src.agent import make_batched_policy_llm
    from src.env import make_env
    from src.eval import evaluate
    from src.providers import LocalHFProvider
    from src.rollout import run_policy_batched

    FastModel.for_inference(model)
    steps_all = sorted(int(p.name.rsplit("-", 1)[1]) for p in ck_dir.glob("checkpoint-*"))
    cands = sorted({s for s in steps_all if s % PROBE_EVERY == 0 or s == steps_all[-1]})
    probe_csv = out / "probe_table.csv"
    rows = pd.read_csv(probe_csv).to_dict("records") if probe_csv.exists() else []
    have = {int(r["step"]) for r in rows}
    log.info("checkpoints %s; probe candidates %s (already probed %s)", steps_all, cands, sorted(have))

    def env_factory(start: int, end: int) -> object:
        return make_env(buildings=PROBE_BUILDINGS, start=start, end=end, schema_id=DATASET_NAME)

    for step in cands:
        if step in have:
            continue
        name = f"ck{step}"
        model.load_adapter(str(ck_dir / f"checkpoint-{step}"), adapter_name=name)
        model.set_adapter(name)
        provider = LocalHFProvider(model=model, tokenizer=tokenizer, model_id=MODEL_ID,
                                   max_new_tokens=MAX_NEW_TOKENS, label=name)
        pol = make_batched_policy_llm(provider, n_buildings=len(PROBE_BUILDINGS), system=system_probe)
        rec: list = []

        def pol_rec(snaps: list, t: int, _p=pol, _r=rec) -> list:
            res = _p(snaps, t)
            _r.append(([[float(s[i]["solar_kwh"]) - float(s[i]["non_shiftable_load"]) for i in range(len(s))]
                        for s in snaps], [r[0] for r in res], [r[2] for r in res]))
            return res

        t0 = time.time()
        triples = run_policy_batched([f"{name}@{w}" for w in PROBE_T0S], pol_rec,
                                     [(w, args.probe_steps) for w in PROBE_T0S], env_factory=env_factory)
        reward = sum(float(df["reward_sum"].sum()) for df, _e, _l in triples)
        evals = [evaluate(env, f"{name}@{w}") for w, (_d, env, _l) in zip(PROBE_T0S, triples)]
        thru = [float(ev.absolute["battery throughput (kWh)"]) for ev in evals]
        acts = np.array([[a for w in st[1] for a in w] for st in rec])
        surp = np.array([[x for w in st[0] for x in w] for st in rec])
        fb = float(np.mean([f for st in rec for f in st[2]]))
        sgn = np.sign(acts)
        rows.append(dict(
            step=step, reward=round(reward, 2), fb=round(fb, 3), thru_min=round(min(thru), 1),
            charge=round(float((acts > 0).mean() * 100), 1), idle=round(float((acts == 0).mean() * 100), 1),
            disch=round(float((acts < 0).mean() * 100), 1), flips=int(((sgn[1:] * sgn[:-1]) < 0).sum()),
            timing=round(float(np.corrcoef(acts.ravel(), surp.ravel())[0, 1]), 3),
            C=round(float(np.mean([ev.challenge["C  — cost"] for ev in evals])), 3),
            G=round(float(np.mean([ev.challenge["G  — carbon"] for ev in evals])), 3),
            R=round(float(np.mean([ev.challenge["R  — ramping"] for ev in evals])), 3),
            gated=bool(fb <= PROBE_GATE_FALLBACK and min(thru) >= PROBE_GATE_THROUGHPUT),
            mins=round((time.time() - t0) / 60, 1)))
        log.info("probe %s", rows[-1])
        pd.DataFrame(rows).to_csv(probe_csv, index=False)
        model.delete_adapter(name)

    probe_df = pd.DataFrame(rows).set_index("step").sort_index()
    log.info("probe table:\n%s", probe_df.to_string())
    ok = probe_df[probe_df["gated"]]
    assert len(ok), "no checkpoint passed the probe gates"
    pick = int(ok["reward"].idxmax())
    log.info("PROBE pick: step %d", pick)

    # ── §9 publish ───────────────────────────────────────────────────────────
    dest = publish / "lora_adapter"
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ck_dir / f"checkpoint-{pick}", dest)
    (dest / "system_prompt.txt").write_text(system_probe)
    probe_df.to_csv(dest / "probe_table.csv")
    (dest / "publish_meta.json").write_text(json.dumps(dict(
        step=pick, seed=args.seed, bin_mode=args.step, n_tokens=200 // args.step + 1, supervise_terminator=args.supervise_terminator, cot=args.cot, cot_weight=cot_w,
        dataset=CORPUS.name, lr=LEARNING_RATE, epochs=EPOCHS, probe_t0s=PROBE_T0S,
        probe_steps=args.probe_steps, probe_buildings=PROBE_BUILDINGS, max_new_tokens=MAX_NEW_TOKENS,
        gpu=torch.cuda.get_device_name(0)), indent=1))
    log.info("published checkpoint-%d -> %s", pick, dest)
    if report_to == "wandb":
        import wandb
        wandb.summary.update({"published_step": pick, "probe_reward": float(probe_df.loc[pick, "reward"]),
                              "probe_R": float(probe_df.loc[pick, "R"])})
        wandb.finish()


if __name__ == "__main__":
    main()
