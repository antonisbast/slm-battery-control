"""Cost of the action grid: the expert's year from the corpus, replayed continuous and rounded
to each grid (no SoC relabel), scored with CityLearn's evaluator. CPU only.

Usage:
  python scripts/codec_cost_replay.py                      # continuous + the 11-token grid
  python scripts/codec_cost_replay.py --grid 20:0.10 --grid 10:0.05
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.env import BUILDINGS, make_env  # noqa: E402
from src.eval import evaluate  # noqa: E402

CORPUS = REPO / "notebooks/artifacts/sft_datasets/sac_merlin_distill_20260707_002108.jsonl"
OUT = REPO / "results/codec/grid_cost.csv"
log = logging.getLogger("codec_cost")


def load_actions(path: Path) -> np.ndarray:
    """Return the expert's commands as an array [hour, building] over the six buildings."""
    cells: dict[tuple[int, int], float] = {}
    for line in open(path):
        r = json.loads(line)
        for pos, b in enumerate(r["slice"]):
            cells[(int(r["t"]), int(b))] = float(r["actions_float"][pos])
    n_t = max(t for t, _ in cells) + 1
    a = np.full((n_t, len(BUILDINGS)), np.nan)
    for (t, b), v in cells.items():
        a[t, b] = v
    assert not np.isnan(a).any(), "corpus does not cover every (hour, building)"
    return a


def quantise(a: float, step: int, idle: float) -> float:
    """Round one command to the grid of ``step`` per cent with dead-band ``idle``."""
    if abs(a) < idle:
        return 0.0
    units = int(round(abs(a) * 100))
    pct = max(step, min(100, ((units + step // 2) // step) * step))
    return float(np.sign(a)) * pct / 100.0


def replay(actions: np.ndarray, label: str, grid: tuple[int, float] | None) -> dict:
    """Replay one action stream on the six-building district and return its indicators."""
    env = make_env()
    env.reset()
    for t in range(actions.shape[0]):
        row = actions[t] if grid is None else [quantise(v, *grid) for v in actions[t]]
        _, _, term, trunc, _ = env.step([np.array([v], dtype=np.float32) for v in row])
        if term or trunc:
            break
    res = evaluate(env, label)
    ch, ab = res.challenge, res.absolute
    return {
        "action stream": label,
        "C": round(float(ch["C  — cost"]), 3),
        "G": round(float(ch["G  — carbon"]), 3),
        "R": round(float(ch["R  — ramping"]), 3),
        "1L": round(float(ch["1L — load factor"]), 3),
        "self-consumption": round(float(ab["self-consumption ratio"]), 3),
        "cost (USD)": round(float(ab["cost (USD)"]), 0),
        "carbon (kgCO2)": round(float(ab["carbon (kgCO2)"]), 0),
        "battery throughput (kWh)": round(float(ab["battery throughput (kWh)"]), 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--grid", action="append", default=None,
                    help="STEP:IDLE, e.g. 20:0.10 (the 11-token grid, default) or 10:0.05 (21 tokens)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    actions = load_actions(args.corpus)
    log.info("corpus: %d hours x %d buildings", *actions.shape)
    grids = [tuple(g.split(":")) for g in (args.grid or ["20:0.10"])]
    rows = [replay(actions, "continuous", None)]
    for step, idle in grids:
        n_tok = 2 * (100 // int(step)) + 1
        rows.append(replay(actions, f"{n_tok}-token grid (step {step} %, idle {idle})", (int(step), float(idle))))
        log.info("%s", rows[-1])
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    log.info("\n%s\nwritten: %s", df.to_string(index=False), args.out)


if __name__ == "__main__":
    main()
