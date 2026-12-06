"""Replay every finished campaign run from its saved actions and write CityLearn's full
evaluate_v2() table as kpis_full.csv, checking the replay against eval.json. CPU only.

Usage:
  python scripts/full_kpis_replay.py                      # every finished run
  python scripts/full_kpis_replay.py --policies a2f base  # selected policies
  python scripts/full_kpis_replay.py --plan n5 --run-dir ~/eclipse-runs/fullyear_n5
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.env import make_env  # noqa: E402
from src.eval import evaluate  # noqa: E402
sys.path.insert(0, str(REPO / "scripts"))
from campaign_full_year import PLANS  # noqa: E402  (district plans: dataset, buildings)

POLICIES = ("no_control", "rbc", "sac", "sac_quantised", "sac_shared", "a2f", "base", "base_cot", "pr2f", "justify")

log = logging.getLogger("full_kpis")


def load_actions(run: Path, policy: str, district: str, plan: str = "record") -> list[list[float]] | None:
    """Saved per-step actions for one policy x district, or None if not replayable."""
    steps = run / policy / district / "steps.csv.gz"
    tape = run / policy / "tape.jsonl"
    if tape.exists():
        idx = list(PLANS[plan]).index(district)
        with open(tape) as f:
            return [json.loads(line)["actions"][idx] for line in f]
    if steps.exists():
        df = pd.read_csv(steps)
        n = len(PLANS[plan][district][1])
        return df[[f"a{i}" for i in range(n)]].values.tolist()
    return None


def replay_one(run_dir: str, policy: str, district: str, seed: int = 42,
               plan: str = "record") -> tuple[str, str, str]:
    """Rebuild one run, write kpis_full.csv, and verify against eval.json."""
    run = Path(run_dir)
    out = run / policy / district
    dataset, buildings, _ = PLANS[plan][district]
    env = make_env(buildings=buildings, schema_id=dataset, seed=seed)
    if policy == "rbc":
        from citylearn.agents.rbc import BasicBatteryRBC
        BasicBatteryRBC(env=env).learn(episodes=1)
    else:
        actions = load_actions(run, policy, district, plan)
        if actions is None:
            return policy, district, "SKIPPED (no action log)"
        env.reset()
        done, t = False, 0
        while not done:
            _obs, _r, term, trunc, _i = env.step([[float(a)] for a in actions[t]])
            done = bool(term or trunc)
            t += 1
        if t != len(actions):
            return policy, district, f"MISMATCH (replayed {t} of {len(actions)} steps)"

    full = env.evaluate_v2()
    full.to_csv(out / "kpis_full.csv", index=False)

    # Control and baseline (WITHOUT_STORAGE_AND_PARTIAL_LOAD_BUT_WITH_PV) series, for slicing.
    import numpy as np
    from citylearn.citylearn import EvaluationCondition
    ctrl, base_cond = "", EvaluationCondition.WITHOUT_STORAGE_AND_PARTIAL_LOAD_BUT_WITH_PV.value
    arrays = {}
    for field in ("net_electricity_consumption", "net_electricity_consumption_cost",
                  "net_electricity_consumption_emission"):
        arrays[f"{field}__control"] = np.asarray(getattr(env, field + ctrl), dtype=float)
        arrays[f"{field}__baseline"] = np.asarray(getattr(env, field + base_cond), dtype=float)
        # Per building too: evaluate_v2's district G is the mean of per-building ratios;
        # non-dynamics buildings use the WITHOUT_STORAGE_BUT_WITH_PV baseline.
        for i, b in enumerate(env.buildings):
            arrays[f"b{i}_{field}__control"] = np.asarray(getattr(b, field + ctrl), dtype=float)
            arrays[f"b{i}_{field}__baseline"] = np.asarray(
                getattr(b, field + EvaluationCondition.WITHOUT_STORAGE_BUT_WITH_PV.value), dtype=float)
    np.savez_compressed(out / "series_kpi.npz", **arrays)
    saved = json.loads((out / "eval.json").read_text())
    res = evaluate(env, label=saved["label"])
    ok = res.challenge.to_dict() == saved["challenge"] and res.absolute.to_dict() == saved["absolute"]
    return policy, district, f"{len(full)} KPI rows | eval.json {'IDENTICAL' if ok else 'DIFFERS'}"


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-dir", default=str(Path.home() / "eclipse-runs/fullyear"))
    ap.add_argument("--plan", default="record", choices=list(PLANS),
                    help="district plan the run was made with (scripts/campaign_full_year.py --plan)")
    ap.add_argument("--policies", nargs="*", default=None, help="default: every finished run")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42,
                    help="CityLearn random_seed the runs were made with (battery curves); 42 = run of record")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    run = Path(os.path.expanduser(args.run_dir))
    jobs = [(p, d) for p in (args.policies or POLICIES) for d in PLANS[args.plan]
            if (run / p / d / "eval.json").exists()]
    log.info("replaying %d finished runs with %d workers", len(jobs), args.workers)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(replay_one, str(run), p, d, args.seed, args.plan) for p, d in jobs]
        for fut in as_completed(futures):
            p, d, msg = fut.result()
            log.info("%-14s %-13s %s", p, d, msg)


if __name__ == "__main__":
    main()
