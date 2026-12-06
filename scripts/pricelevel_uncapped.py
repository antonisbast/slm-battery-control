"""Price-level batch without CityLearn's 1 $/kWh price cap (CPU only).

The raw scaled prices are written back onto every building after the env is built.
no_control, RBC and SAC re-run; sac_quantised and a2f replay their recorded actions.
Output: ``<run-dir>/uncapped/<policy>/<district>/eval.json`` (+ series, steps).

Usage:
  python scripts/pricelevel_uncapped.py --run-dir notebooks/runs/spark_fullyear_pricelevel
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import campaign_full_year as cfy  # noqa: E402
from src.agent import policy_noop  # noqa: E402

log = logging.getLogger("pricelevel_uncapped")
PLAN = "pricelevel"


def uncapped_env(district: str) -> "object":
    """Full-year env for a pricelevel district with the raw (uncapped) price series restored."""
    env = cfy.env_for(district, None)
    raw = pd.read_csv(REPO / "data" / "citylearn_datasets" / cfy.DISTRICT_DATASET[district] / "pricing.csv")
    for b in env.buildings:
        for col in raw.columns:
            setattr(b.pricing, col, raw[col].to_numpy(dtype="float32"))
    env.reset()
    got = float(np.max(env.buildings[0].pricing.electricity_pricing))
    if abs(got - float(raw["electricity_pricing"].max())) > 1e-5:
        raise RuntimeError(f"{district}: price cap still active (max {got})")
    return env


def replay(env: "object", actions: list[list[float]], name: str) -> list[dict]:
    """Drive ``env`` with a recorded action stream."""
    return cfy.rollout(env, lambda obs, snap, t: ([[float(a)] for a in actions[t]], list(actions[t])), name)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-dir", required=True, help="the pricelevel run folder (holds a2f/tape.jsonl)")
    ap.add_argument("--arms", nargs="+", default=["a2f"], help="SLM arms whose recorded actions to replay")
    ap.add_argument("--slm-only", action="store_true", help="skip the baselines (already replayed)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    from citylearn.agents.rbc import BasicBatteryRBC

    cfy.apply_plan(PLAN)
    run = Path(args.run_dir)
    out = run / "uncapped"
    with open(cfy.SAC_PKL, "rb") as f:
        sac = pickle.load(f)
    tapes = {a: [json.loads(line) for line in open(run / a / "tape.jsonl")] for a in args.arms}
    names = list(cfy.DISTRICTS)

    for i, d in enumerate(names):
        for arm, tape in tapes.items():
            env = uncapped_env(d)
            cfy.save_result(out / arm / d, f"{arm}@{d}", env, replay(env, [r["actions"][i] for r in tape], arm))
        if args.slm_only:
            log.info("uncapped %s done (SLM arms only)", d)
            continue
        env = uncapped_env(d)
        rows = cfy.rollout(env, lambda obs, snap, t: ([[a] for a in policy_noop(snap, t)],
                                                      policy_noop(snap, t)), "no_control")
        cfy.save_result(out / "no_control" / d, f"no_control@{d}", env, rows)

        env = uncapped_env(d)
        BasicBatteryRBC(env=env).learn(episodes=1)
        cfy.save_result(out / "rbc" / d, f"rbc@{d}", env, None)

        agent = cfy.sac_view(sac, cfy.SAC_POLICY_INDEX[d])
        env = uncapped_env(d)
        rows = cfy.rollout(env, lambda obs, snap, t, agent=agent: (
            (a := agent.get_post_exploration_prediction(obs, deterministic=True)), [float(x[0]) for x in a]), "sac")
        cfy.save_result(out / "sac" / d, f"sac@{d}", env, rows)

        q = [[cfy.quantise(r[f"a{k}"]) for k in range(cfy.N_B)] for r in rows]
        env = uncapped_env(d)
        cfy.save_result(out / "sac_quantised" / d, f"sac_quantised@{d}", env, replay(env, q, "sac_quantised"))

        log.info("uncapped %s done", d)


if __name__ == "__main__":
    main()
