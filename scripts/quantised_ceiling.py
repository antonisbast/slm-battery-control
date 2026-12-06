"""Quantised-expert ceiling at any grid width: SAC's logged year rounded and replayed (CPU).
Output: ``sac_q<step>i<idle>/<district>/eval.json`` beside the plan's other arms.

Usage:
  python scripts/quantised_ceiling.py --plan record --run-dir notebooks/runs/spark_fullyear
  python scripts/quantised_ceiling.py --plan n5 --run-dir notebooks/runs/spark_fullyear_n5 --idle 0.05
"""
from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import campaign_full_year as cfy  # noqa: E402

log = logging.getLogger("quant_ceiling")


def replay_district(run_dir: str, plan: str, district: str, step: int, idle: float, seed: int) -> dict:
    """Replay one district's SAC year rounded to the (step, idle) grid and save its evaluation."""
    cfy.apply_plan(plan)
    run = Path(run_dir)
    df = pd.read_csv(run / "sac" / district / "steps.csv.gz")
    tape = df[[f"a{i}" for i in range(cfy.N_B)]].to_numpy()
    env = cfy.env_for(district, None, seed)
    q = lambda a: cfy.quantise(a, step=step, idle=idle)  # noqa: E731
    name = f"sac_q{step}i{int(round(idle * 100)):02d}"
    rows = cfy.rollout(env, lambda obs, snap, t: ([[q(a)] for a in tape[t]], [q(a) for a in tape[t]]), name)
    return cfy.save_result(run / name / district, f"{name}@{district}", env, rows)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan", default="record", choices=list(cfy.PLANS))
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--step", type=int, default=10, help="grid step in percent (10 = 21 tokens)")
    ap.add_argument("--idle", type=float, default=0.10, help="IDLE band (|a| below it -> IDLE)")
    ap.add_argument("--seed", type=int, default=cfy.SEED)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    districts = list(cfy.PLANS[args.plan])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {d: pool.submit(replay_district, args.run_dir, args.plan, d, args.step, args.idle, args.seed)
                for d in districts}
        res = {d: f.result()["challenge"] for d, f in futs.items()}
    table = pd.DataFrame(res).T
    log.info("ceiling step=%d idle=%.2f plan=%s\n%s", args.step, args.idle, args.plan, table.round(4).to_string())


if __name__ == "__main__":
    main()
