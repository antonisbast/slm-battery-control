"""Full-year evaluation campaign: one uninterrupted 8,760-step episode per district and policy.

Districts: unseen [6, 7, 8], train012 [0, 1, 2], train345 [3, 4, 5] (other plans: --plan).
Arms: baselines (no-control, RBC, SAC, quantised SAC), a2f (student), justify
(act-then-justify), pr2f (reasoning student), base / base_cot (adapter disabled),
sac_shared, a2f_fullprec, a2f_s<S> (seed replicates), a2f21t_s<S> / pr2f21t_s42
(21-token students, ECLIPSE_ACTION_STEP_PCT=10), report.
SLM arms append every step to tape.jsonl; a restart replays it and continues.
``--seed`` is CityLearn's random_seed (it also fixes the battery curves).

Usage (GPU machine, venv active):
  python scripts/campaign_full_year.py --arm baselines
  python scripts/campaign_full_year.py --arm baselines --seed 7   # -> ~/eclipse-runs/fullyear_seed7
  python scripts/campaign_full_year.py --arm a2f                    # resumable
  python scripts/campaign_full_year.py --arm a2f --max-steps 30     # smoke -> <outdir>/_smoke
  python scripts/campaign_full_year.py --arm report
  python scripts/campaign_full_year.py --plan n5 --arm baselines   # -> ~/eclipse-runs/fullyear_n5
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
import pickle
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.agent import ACTION_RE, make_prompt, policy_noop, render_state  # noqa: E402
from src.env import make_env, snapshot_state  # noqa: E402
from src.eval import absolute_table, comparison_table, evaluate  # noqa: E402
from src.rollout import _step_row  # noqa: E402

DATASET = "citylearn_challenge_2022_phase_all"
DISTRICTS: dict[str, list[int]] = {
    "unseen": [6, 7, 8], "train012": [0, 1, 2], "train345": [3, 4, 5],
}
SAC_POLICY_INDEX: dict[str, list[int]] = {
    "unseen": [0, 1, 2], "train012": [0, 1, 2], "train345": [3, 4, 5],
}
# District -> dataset id; perturbed variants come from scripts/make_weather_variants.py.
DISTRICT_DATASET: dict[str, str] = {}

# ── district plans (--plan) ────────────────────────────────────────────────────
# Building_15 (index 14) is excluded: its PV fails after the first month.
# Unseen buildings borrow SAC policies by position (position i -> policy i).
_WEATHER_VARIANTS = ("pv070", "pv120", "clouds")
PLANS: dict[str, dict[str, tuple[str, list[int], list[int]]]] = {
    "record": {d: (DATASET, DISTRICTS[d], SAC_POLICY_INDEX[d]) for d in DISTRICTS},
    "n3new": {
        "n3_9_10_11": (DATASET, [9, 10, 11], [0, 1, 2]),
        "n3_12_13_15": (DATASET, [12, 13, 15], [0, 1, 2]),
    },
    "n5": {
        "n5_6to10": (DATASET, [6, 7, 8, 9, 10], [0, 1, 2, 3, 4]),
        "n5_11to16": (DATASET, [11, 12, 13, 15, 16], [0, 1, 2, 3, 4]),
    },
    "n2": {f"n2_{a}_{b}": (DATASET, [a, b], [0, 1])
           for a, b in ((6, 7), (8, 9), (10, 11), (12, 13), (15, 16))},
    "weather": {f"unseen_{v}": (f"{DATASET}__{v}", [6, 7, 8], [0, 1, 2]) for v in _WEATHER_VARIANTS},
    # Persistent overcast, higher demand, tariff peak moved earlier / later.
    "scenarios": {f"unseen_{v}": (f"{DATASET}__{v}", [6, 7, 8], [0, 1, 2])
                  for v in ("darkspells", "load120", "tariff_early", "tariff_late")},
    # Every price ×1.5/×2.5/×4; the SLM runs with the absolute (_abs) and day-relative (_rel) label.
    "pricelevel": {**{f"unseen_{v}_abs": (f"{DATASET}__{v}", [6, 7, 8], [0, 1, 2])
                      for v in ("price150", "price250", "price400")},
                   "unseen_price250_rel": (f"{DATASET}__price250", [6, 7, 8], [0, 1, 2])},
}
# Districts whose SLM state uses the day-relative price label.
RELATIVE_PRICE: dict[str, set[str]] = {
    "pricelevel": {d for d in PLANS["pricelevel"] if d.endswith("_rel")},
}


def apply_plan(plan: str) -> None:
    """Point the module-level district tables (and N_B) at one plan."""
    global DISTRICTS, SAC_POLICY_INDEX, DISTRICT_DATASET, N_B, REL_DISTRICTS
    REL_DISTRICTS = RELATIVE_PRICE.get(plan, set())
    spec = PLANS[plan]
    DISTRICTS = {d: b for d, (_, b, _) in spec.items()}
    SAC_POLICY_INDEX = {d: s for d, (_, _, s) in spec.items()}
    DISTRICT_DATASET = {d: ds for d, (ds, _, _) in spec.items()}
    sizes = {len(b) for b in DISTRICTS.values()}
    if len(sizes) != 1:
        raise ValueError(f"plan {plan}: lockstep batching needs one group size, got {sizes}")
    N_B = sizes.pop()
SAC_PKL = REPO / "notebooks/artifacts/agents/sac_merlin_inference_20260526_010546.pkl"
# Parameter-shared SAC (scripts/train_shared_sac.py).
SHARED_SAC_PKL = Path.home() / "eclipse-runs/shared_sac/shared_sac.pkl"
MODEL_DIR = Path.home() / "models/gemma-4-E4B-it-unsloth-bnb-4bit"
# Unquantised base: the 4-bit-QLoRA adapter on the bf16 base.
FULL_MODEL_DIR = Path.home() / "models/gemma-4-E4B-it"
FULL_PRECISION_ARMS = {"a2f_fullprec"}
ADAPTERS: dict[str, Path] = {
    "a2f": Path.home() / "models/adapters/A2F2ep/lora_adapter",
    "pr2f": Path.home() / "models/adapters/PR2F2ep/lora_adapter",
}
# Training-seed replicates (scripts/train_sft_seed.py).
SEED_ARMS = {f"a2f_s{s}": s for s in (7, 123, 42)}
ADAPTERS.update({arm: Path.home() / f"models/adapters/A2F2ep_seed{s}/lora_adapter" for arm, s in SEED_ARMS.items()})
# 21-token grid: run with ECLIPSE_ACTION_STEP_PCT=10 (asserted).
GRID21_ARMS = {**{f"a2f21t_s{sd}": Path.home() / f"models/adapters/A2F2ep_21bin_term_seed{sd}/lora_adapter"
                  for sd in (42, 7, 123)},
               "pr2f21t_s42": Path.home() / "models/adapters/PR2F2ep_21bin_term_seed42/lora_adapter"}
ADAPTERS.update(GRID21_ARMS)
MODEL_ID = "unsloth/gemma-4-E4B-it"
MAX_SEQ_LEN, MAX_NEW_TOKENS, SEED = 1024, 130, 42
QUANT_STEP, QUANT_IDLE = 20, 0.10
N_B = 3
REL_DISTRICTS: set[str] = set()


def relative_price_label(prices: np.ndarray, hours: np.ndarray, t: int) -> str:
    """Day-relative price label: PEAK if the price is in the upper half of the day's range."""
    start = max(0, t - (int(hours[t]) - 1))
    day = prices[start:start + 24]
    lo, hi = float(day.min()), float(day.max())
    if hi - lo < 1e-9:
        return "LOW"
    return "PEAK" if prices[t] >= (lo + hi) / 2 else "LOW"


def render_for(district: str, env: "object", snap: list[dict]) -> str:
    """The SLM state text for one district, with the day-relative price label if configured."""
    text = render_state(snap)
    if district not in REL_DISTRICTS or snap is None:
        return text
    b = env.buildings[0]
    t = env.time_step
    prices = np.asarray(b.pricing.electricity_pricing, dtype=float)
    hours = np.asarray(b.energy_simulation.hour, dtype=int)
    if abs(prices[t] - float(snap[0]["electricity_pricing"])) > 1e-6:
        raise RuntimeError(f"price index mismatch at t={t}")
    head, sep, rest = text.partition("\n")
    head = re.sub(r"price=\w+", f"price={relative_price_label(prices, hours, t)}", head, count=1)
    return head + sep + rest
BASELINE_POLICIES = ("no_control", "rbc", "sac", "sac_quantised", "sac_shared")
SLM_ARMS = ("a2f", "justify", "pr2f", "base", "base_cot", "a2f_fullprec", *SEED_ARMS, *GRID21_ARMS)

log = logging.getLogger("campaign")


# ── prompts (verbatim from notebooks/08_eval_full_comparison.ipynb §4) ─────────
def justify_prompt(n: int) -> str:
    """nb08 act-then-justify prompt: actions first, then one short justification."""
    base = make_prompt(n, cot=False)
    action_fmt = "\n".join(f"<action building={i}>YOUR_CHOICE</action>" for i in range(n))
    head = base.split("[Output]")[0]
    return (f"{head}[Output]\n"
            "Give one action per building first, then justify your choices in ONE sentence (under 25 words):\n"
            f"{action_fmt}\n"
            "<thought>…</thought>\n")


# arm -> (adapter key, prompt builder, disable adapter)
ARM_SPEC: dict[str, tuple[str, Callable[[int], str], bool]] = {
    "a2f": ("a2f", lambda n: make_prompt(n, cot=False), False),
    "a2f_fullprec": ("a2f", lambda n: make_prompt(n, cot=False), False),
    "justify": ("a2f", justify_prompt, False),
    "pr2f": ("pr2f", lambda n: make_prompt(n, cot=True), False),
    # base: the student's prompt; base_cot: the reasoning prompt.
    "base": ("a2f", lambda n: make_prompt(n, cot=False), True),
    "base_cot": ("a2f", lambda n: make_prompt(n, cot=True), True),
    **{arm: (arm, lambda n: make_prompt(n, cot=False), False) for arm in SEED_ARMS},
    **{arm: (arm, lambda n, c=arm.startswith("pr2f"): make_prompt(n, cot=c), False) for arm in GRID21_ARMS},
}


# ── helpers ────────────────────────────────────────────────────────────────────
def seed_all(seed: int = SEED) -> None:
    """Seed Python, NumPy and (if importable) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def setup_logging(run_dir: Path) -> None:
    """Log to stdout and to ``run_dir/run.log`` (appending across restarts)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    log.setLevel(logging.INFO)
    log.propagate = False
    log.handlers.clear()
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "run.log")):
        h.setFormatter(fmt)
        log.addHandler(h)


def env_for(district: str, max_steps: int | None, seed: int = SEED) -> "object":
    """Full-year env for a district (or a ``max_steps``-decision smoke episode)."""
    buildings = DISTRICTS[district]
    dataset = DISTRICT_DATASET.get(district, DATASET)
    if max_steps:
        return make_env(buildings=buildings, start=0, length=max_steps + 1, schema_id=dataset, seed=seed)
    return make_env(buildings=buildings, schema_id=dataset, seed=seed)


def sac_view(agent: "object", idx: list[int]) -> "object":
    """Shallow copy of a CityLearn SAC agent whose per-building lists follow ``idx``."""
    view = copy.copy(agent)
    for name in ("policy_net", "encoders", "norm_mean", "norm_std"):
        setattr(view, name, [getattr(agent, name)[k] for k in idx])
    return view


def quantise(a: float, step: int = QUANT_STEP, idle: float = QUANT_IDLE) -> float:
    """Round a continuous action to the token grid of width ``step`` (no SoC relabel)."""
    s, av = np.sign(a), abs(float(a))
    if av < idle:
        return 0.0
    units = int(round(av * 100))
    pct = max(step, min(100, ((units + step // 2) // step) * step))
    return float(s * pct / 100.0)


def env_series(env: "object") -> dict[str, np.ndarray]:
    """Per-step series needed to recompute KPIs on any slice of the year."""
    out: dict[str, np.ndarray] = {}
    fields = {
        "net": "net_electricity_consumption",
        "cost": "net_electricity_consumption_cost",
        "emission": "net_electricity_consumption_emission",
        "solar": "solar_generation",
        "batt": "electrical_storage_electricity_consumption",
    }
    for i, b in enumerate(env.buildings):
        for key, attr in fields.items():
            val = getattr(b, attr, None)
            if val is not None:
                out[f"b{i}_{key}"] = np.asarray(val, dtype=float)
        out[f"b{i}_soc"] = np.asarray(b.electrical_storage.soc, dtype=float)
    for key, attr in (("district_net", "net_electricity_consumption"),
                      ("district_cost", "net_electricity_consumption_cost"),
                      ("district_emission", "net_electricity_consumption_emission")):
        val = getattr(env, attr, None)
        if val is not None:
            out[key] = np.asarray(val, dtype=float)
    return out


def save_result(dirpath: Path, label: str, env: "object", rows: list[dict] | None) -> dict:
    """Evaluate a finished env and persist eval.json, series.npz and steps.csv.gz."""
    dirpath.mkdir(parents=True, exist_ok=True)
    res = evaluate(env, label=label)
    payload = {"label": label, "challenge": res.challenge.to_dict(), "absolute": res.absolute.to_dict()}
    (dirpath / "eval.json").write_text(json.dumps(payload, indent=1))
    np.savez_compressed(dirpath / "series.npz", **env_series(env))
    if rows is not None:
        pd.DataFrame(rows).to_csv(dirpath / "steps.csv.gz", index=False)
    return payload


def rollout(env: "object", act_fn: Callable, name: str) -> list[dict]:
    """Single-env loop; ``act_fn(obs, snap, t)`` -> (env_action, action_floats)."""
    obs, _ = env.reset()
    rows: list[dict] = []
    done, t = False, 0
    while not done:
        snap = snapshot_state(env)
        env_action, acts = act_fn(obs, snap, t)
        obs, reward, term, trunc, _ = env.step(env_action)
        done = bool(term or trunc)
        rows.append(_step_row(name, t, snap, acts, reward, snapshot_state(env)))
        t += 1
    return rows


def sha256(path: Path) -> str:
    """SHA-256 of a file (hex)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def versions() -> dict[str, str]:
    """Versions of the packages that decide the numbers."""
    out = {}
    for mod in ("citylearn", "torch", "transformers", "peft", "unsloth", "unsloth_zoo",
                "bitsandbytes", "numpy", "pandas"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001 — optional in the CPU-only baselines arm
            out[mod] = "n/a"
    head = REPO / ".git_head"
    out["repo_git_head"] = head.read_text().strip() if head.exists() else "unknown"
    return out


# ── baselines (CPU) ────────────────────────────────────────────────────────────
def run_baselines(outdir: Path, max_steps: int | None, seed: int = SEED) -> None:
    """No-control, RBC, SAC (per-district policy view) and the quantised ceiling."""
    from citylearn.agents.rbc import BasicBatteryRBC

    with open(SAC_PKL, "rb") as f:
        sac = pickle.load(f)
    manifest = {"arm": "baselines", "env_seed": seed, "sac": SAC_PKL.name, "sac_sha256": sha256(SAC_PKL),
                "sac_policy_index": SAC_POLICY_INDEX, "districts": DISTRICTS,
                "datasets": {d: DISTRICT_DATASET.get(d, DATASET) for d in DISTRICTS},
                "quantiser": {"step": QUANT_STEP, "idle": QUANT_IDLE}, "versions": versions()}
    (outdir / "baselines_manifest.json").write_text(json.dumps(manifest, indent=1))

    for d in DISTRICTS:
        t0 = time.time()
        env = env_for(d, max_steps, seed)
        rows = rollout(env, lambda obs, snap, t: ([[a] for a in policy_noop(snap, t)],
                                                  policy_noop(snap, t)), "no_control")
        save_result(outdir / "no_control" / d, f"no_control@{d}", env, rows)

        env = env_for(d, max_steps, seed)
        BasicBatteryRBC(env=env).learn(episodes=1)
        save_result(outdir / "rbc" / d, f"rbc@{d}", env, None)

        agent = sac_view(sac, SAC_POLICY_INDEX[d])

        def sac_act(obs, snap, t, agent=agent):
            acts = agent.get_post_exploration_prediction(obs, deterministic=True)
            return acts, [float(a[0]) for a in acts]

        env = env_for(d, max_steps, seed)
        rows = rollout(env, sac_act, "sac")
        save_result(outdir / "sac" / d, f"sac@{d}", env, rows)

        tape = [[r[f"a{i}"] for i in range(N_B)] for r in rows]
        env = env_for(d, max_steps, seed)
        rows_q = rollout(env, lambda obs, snap, t: (
            [[quantise(a)] for a in tape[t]], [quantise(a) for a in tape[t]]), "sac_quantised")
        save_result(outdir / "sac_quantised" / d, f"sac_quantised@{d}", env, rows_q)
        log.info("baselines %-9s done in %.0fs (%d steps)", d, time.time() - t0, len(rows))


def run_shared_sac(outdir: Path, max_steps: int | None, seed: int = SEED) -> None:
    """The parameter-shared SAC on every district of the plan (CPU, minutes)."""
    sys.path.insert(0, str(REPO / "scripts"))
    import train_shared_sac
    from train_shared_sac import shared_view

    class _Unpickler(pickle.Unpickler):
        """The training script pickles SharedSAC as __main__.SharedSAC; map it to its module."""

        def find_class(self, module: str, name: str):  # noqa: ANN201
            if module == "__main__" and name == "SharedSAC":
                return train_shared_sac.SharedSAC
            return super().find_class(module, name)

    with open(SHARED_SAC_PKL, "rb") as f:
        trained = _Unpickler(f).load()
    (outdir / "sac_shared_manifest.json").write_text(json.dumps({
        "arm": "sac_shared", "env_seed": seed, "pkl": str(SHARED_SAC_PKL), "sha256": sha256(SHARED_SAC_PKL),
        "districts": DISTRICTS, "datasets": {d: DISTRICT_DATASET.get(d, DATASET) for d in DISTRICTS},
        "versions": versions()}, indent=1))
    for d in DISTRICTS:
        t0 = time.time()
        env = env_for(d, max_steps, seed)
        agent = shared_view(trained, env)

        def act(obs, snap, t, agent=agent):
            acts = agent.get_post_exploration_prediction(obs, deterministic=True)
            return acts, [float(a[0]) for a in acts]

        rows = rollout(env, act, "sac_shared")
        save_result(outdir / "sac_shared" / d, f"sac_shared@{d}", env, rows)
        log.info("sac_shared %-14s done in %.0fs", d, time.time() - t0)


# ── SLM arms (GPU) ─────────────────────────────────────────────────────────────
def load_provider(arm: str, dtype: str) -> "object":
    """4-bit base + the arm's adapter, exactly as nb08 §3/§4 (dtype forced)."""
    import torch
    from unsloth import FastModel  # must precede transformers / peft
    from unsloth.chat_templates import get_chat_template
    from peft import PeftModel
    from src.providers import LocalHFProvider

    adapter_key, prompt_fn, disable = ARM_SPEC[arm]
    from src.agent import ACTION_STEP_PCT
    want = 10 if arm in GRID21_ARMS else 20
    if ACTION_STEP_PCT != want:
        raise RuntimeError(f"arm {arm} needs ECLIPSE_ACTION_STEP_PCT={want}, process has {ACTION_STEP_PCT}")
    full = arm in FULL_PRECISION_ARMS
    model, tok = FastModel.from_pretrained(
        model_name=str(FULL_MODEL_DIR if full else MODEL_DIR), max_seq_length=MAX_SEQ_LEN,
        dtype={"bf16": torch.bfloat16, "fp16": torch.float16}[dtype],
        load_in_4bit=not full, full_finetuning=False,
    )
    tok = get_chat_template(tok, chat_template="gemma-4")
    model = PeftModel.from_pretrained(model, str(ADAPTERS[adapter_key]), adapter_name=adapter_key)
    model.eval()
    return LocalHFProvider(model=model, tokenizer=tok, model_id=MODEL_ID,
                           max_new_tokens=MAX_NEW_TOKENS, prompt_builder=prompt_fn,
                           disable_adapter=disable, label=arm)


def read_tape(path: Path) -> list[dict]:
    """Load tape.jsonl, dropping (and truncating away) a torn final line."""
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    recs: list[dict] = []
    for i, line in enumerate(lines):
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            log.warning("dropping torn final tape line (t=%d)", len(recs))
            path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    for i, r in enumerate(recs):
        if r["t"] != i:
            raise RuntimeError(f"tape out of order at line {i} (t={r['t']})")
    return recs


def step_all(envs: list, names: list[str], snaps: list, actions: list[list[float]],
             rows: dict[str, list[dict]], t: int, arm: str) -> bool:
    """Apply one step's actions to every district env; True when the episode ends."""
    done = False
    for i, (env, d) in enumerate(zip(envs, names)):
        _obs, reward, term, trunc, _ = env.step([[float(a)] for a in actions[i]])
        rows[d].append(_step_row(arm, t, snaps[i], actions[i], reward, snapshot_state(env)))
        done = done or bool(term or trunc)
    return done


def run_slm(arm: str, outdir: Path, max_steps: int | None, dtype: str, ckpt_every: int,
            seed: int = SEED) -> None:
    """Lockstep full-year rollout of one SLM arm over the plan's districts, resumable."""
    run_dir = outdir / arm
    tape_path = run_dir / "tape.jsonl"
    prior = read_tape(tape_path)
    provider = load_provider(arm, dtype)
    system = provider.prompt_builder(N_B)
    adapter_key, _, disable = ARM_SPEC[arm]

    import torch
    manifest = {
        "arm": arm, "dtype": dtype, "districts": DISTRICTS, "batch_order": list(DISTRICTS),
        "datasets": {d: DISTRICT_DATASET.get(d, DATASET) for d in DISTRICTS}, "n_buildings": N_B,
        "adapter": str(ADAPTERS[adapter_key]), "adapter_disabled": disable,
        "adapter_sha256": sha256(ADAPTERS[adapter_key] / "adapter_model.safetensors"),
        "model_dir": str(FULL_MODEL_DIR if arm in FULL_PRECISION_ARMS else MODEL_DIR),
        "load_in_4bit": arm not in FULL_PRECISION_ARMS,
        "max_new_tokens": MAX_NEW_TOKENS, "max_seq_len": MAX_SEQ_LEN,
        "decoding": "greedy", "seed": seed, "env_seed": seed, "gpu": torch.cuda.get_device_name(0),
        "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
        "system_prompt": system, "max_steps": max_steps, "versions": versions(),
        "resumed_at_t": len(prior),
    }
    mpath = run_dir / "manifest.json"
    if mpath.exists():
        mpath.rename(run_dir / f"manifest.segment{len(list(run_dir.glob('manifest.segment*.json')))}.json")
    mpath.write_text(json.dumps(manifest, indent=1))

    names = list(DISTRICTS)
    envs = [env_for(d, max_steps, seed) for d in names]
    for env in envs:
        env.reset()
    rows: dict[str, list[dict]] = {d: [] for d in names}
    done, t = False, 0

    if prior:
        t0 = time.time()
        for rec in prior:
            snaps = [snapshot_state(env) for env in envs]
            texts = [render_for(d, env, s) for d, env, s in zip(names, envs, snaps)]
            if texts != rec["state_text"]:
                raise RuntimeError(f"replay diverged from the tape at t={rec['t']}")
            done = step_all(envs, names, snaps, rec["actions"], rows, t, arm)
            t += 1
        log.info("resumed %s: replayed %d steps in %.0fs (states verified)", arm, t, time.time() - t0)

    n_fb = sum(sum(r["fallback"]) for r in prior)
    t_start, t_first = time.time(), t
    with open(tape_path, "a") as f:
        while not done:
            snaps = [snapshot_state(env) for env in envs]
            texts = [render_for(d, env, s) for d, env, s in zip(names, envs, snaps)]
            results = provider.step_batch(texts, n_buildings=N_B)
            rec = {"t": t, "state_text": texts, "raw": [r[1] for r in results],
                   "fallback": [bool(r[2]) for r in results], "actions": [r[0] for r in results]}
            done = step_all(envs, names, snaps, rec["actions"], rows, t, arm)
            f.write(json.dumps(rec) + "\n")
            n_fb += sum(rec["fallback"])
            t += 1
            if t % ckpt_every == 0 or done:
                f.flush()
                os.fsync(f.fileno())
            if t % 100 == 0 or done:
                rate = (time.time() - t_start) / max(t - t_first, 1)
                total = (max_steps or 8759)
                log.info("%s t=%d/%d  %.2fs/step  ETA %.1fh  fallbacks=%d",
                         arm, t, total, rate, rate * (total - t) / 3600, n_fb)

    tape = read_tape(tape_path)
    tok = getattr(provider.tokenizer, "tokenizer", provider.tokenizer)
    gen_tokens = [len(tok(raw, add_special_tokens=False).input_ids) for r in tape for raw in r["raw"]]
    summary: dict = {"arm": arm, "steps": len(tape), "mean_gen_tokens": float(np.mean(gen_tokens)),
                     "max_gen_tokens": int(np.max(gen_tokens)), "districts": {}}
    for i, d in enumerate(names):
        cnt: Counter = Counter()
        for r in tape:
            for m in ACTION_RE.finditer(r["raw"][i]):
                verb, mag = m.group(2), m.group(3)
                cnt.update([verb if verb == "IDLE" else f"{verb}_{mag}"])
        payload = save_result(run_dir / d, f"{arm}@{d}", envs[i], rows[d])
        summary["districts"][d] = {"fallbacks": sum(r["fallback"][i] for r in tape),
                                   "tokens": dict(cnt), "challenge": payload["challenge"]}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    log.info("%s finished: %d steps, mean %.1f generated tokens, fallbacks %s", arm, len(tape),
             summary["mean_gen_tokens"], {d: v["fallbacks"] for d, v in summary["districts"].items()})


# ── report ─────────────────────────────────────────────────────────────────────
def report(outdir: Path) -> None:
    """Year tables per district + the generalisation gap (unseen − train012)."""
    pols = [*BASELINE_POLICIES, *SLM_ARMS]
    tables: dict[str, pd.DataFrame] = {}
    for d in DISTRICTS:
        res = []
        for p in pols:
            f = outdir / p / d / "eval.json"
            if f.exists():
                e = json.loads(f.read_text())
                res.append(SimpleNamespace(label=p, challenge=pd.Series(e["challenge"]),
                                           absolute=pd.Series(e["absolute"])))
        if not res:
            continue
        nc = outdir / "no_control" / d / "series.npz"
        c_valid = bool(np.load(nc)["district_net"].sum() > 0) if nc.exists() else None
        ct, at = comparison_table(res), absolute_table(res)
        tables[d] = ct
        ct.to_csv(outdir / f"year_comparison_{d}.csv")
        at.to_csv(outdir / f"year_absolute_{d}.csv")
        log.info("\n== %s %s  [C %s]\n%s\n%s", d, DISTRICTS[d],
                 "valid" if c_valid else "NOT valid", ct.round(4).to_string(),
                 at[["cost (USD)", "carbon (kgCO2)", "grid import (kWh)",
                     "battery throughput (kWh)"]].round(1).to_string())
    if "unseen" in tables and "train012" in tables:
        common = tables["unseen"].index.intersection(tables["train012"].index)
        gap = tables["unseen"].loc[common] - tables["train012"].loc[common]
        gap.to_csv(outdir / "year_gap_unseen_minus_train012.csv")
        log.info("\n== generalisation gap (unseen − train012; positive = worse on unseen)\n%s",
                 gap.round(4).to_string())


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", required=True, choices=["baselines", "sac_shared", *SLM_ARMS, "report"])
    ap.add_argument("--plan", default="record", choices=list(PLANS),
                    help="district plan; record = the run of record (unseen/train012/train345)")
    ap.add_argument("--outdir", default=None,
                    help="default ~/eclipse-runs/fullyear[_<plan>][_seed<N>] (suffixes for non-default plan/seed)")
    ap.add_argument("--seed", type=int, default=SEED, help="CityLearn random_seed (battery curves); 42 = run of record")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke test (writes to <outdir>/_smoke)")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--ckpt-every", type=int, default=50, help="fsync the tape every N steps")
    ap.add_argument("--fresh", action="store_true",
                    help="delete this arm's existing tape first (default: resume from it)")
    args = ap.parse_args()

    apply_plan(args.plan)
    if args.outdir is None:
        name = "fullyear" + ("" if args.plan == "record" else f"_{args.plan}")
        name += "" if args.seed == SEED else f"_seed{args.seed}"
        args.outdir = str(Path.home() / "eclipse-runs" / name)
    outdir = Path(os.path.expanduser(args.outdir))
    if args.max_steps:
        outdir = outdir / "_smoke"
    tape = outdir / args.arm / "tape.jsonl"
    if args.fresh and tape.exists():
        tape.unlink()
    setup_logging(outdir / args.arm if args.arm in SLM_ARMS else outdir)
    seed_all(args.seed)
    log.info("arm=%s plan=%s (n=%d, %s) outdir=%s max_steps=%s dtype=%s env_seed=%d", args.arm, args.plan,
             N_B, list(DISTRICTS), outdir, args.max_steps, args.dtype, args.seed)

    if args.arm == "baselines":
        run_baselines(outdir, args.max_steps, args.seed)
    elif args.arm == "sac_shared":
        run_shared_sac(outdir, args.max_steps, args.seed)
    elif args.arm == "report":
        report(outdir)
    else:
        run_slm(args.arm, outdir, args.max_steps, args.dtype, args.ckpt_every, args.seed)


if __name__ == "__main__":
    main()
