"""Behaviour of the full-year campaign arms: action mix, magnitude, churn, timing, agreement
with the quantised expert, smallest-step share. Reads steps.csv.gz or tape.jsonl per arm;
writes behaviour.csv in the run folder and results/summary/behaviour.csv.

Usage:  python scripts/behaviour_analysis.py [--run-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.agent import action_to_token  # noqa: E402

DISTRICTS = ("unseen", "train012", "train345")
POLICIES = ("no_control", "rbc", "sac", "sac_quantised", "a2f", "base", "base_cot", "pr2f", "justify",
            "a2f_s42", "a2f_s7", "a2f_s123",
            "sac_q10i05", "a2f21t_s42", "a2f21t_s7", "a2f21t_s123", "pr2f21t_s42")
# Arms on the 21-token grid; every other arm uses the 11-token grid.
STEP_PCT = {p: 10 for p in ("sac_q10i05", "a2f21t_s42", "a2f21t_s7", "a2f21t_s123", "pr2f21t_s42")}
REFERENCE = {20: "sac_quantised", 10: "sac_q10i05"}
BIG_MOVE = 0.6


def tokens(actions: np.ndarray, step_pct: int = 20) -> np.ndarray:
    """Action tokens for a [T, n_b] array of continuous actions on a grid of ``step_pct``."""
    if step_pct == 20:
        return np.vectorize(lambda a: action_to_token(float(a), idle_threshold=0.10))(actions)

    def tok(a: float) -> str:
        a = float(np.clip(a, -1.0, 1.0))
        if abs(a) < step_pct / 200:
            return "IDLE"
        pct = ((int(round(abs(a) * 100)) + step_pct // 2) // step_pct) * step_pct
        return f"{'CHARGE' if a > 0 else 'DISCHARGE'}_{max(step_pct, min(100, pct))}"

    return np.vectorize(tok)(actions)


def load_actions(run: Path, policy: str, district: str, n_b: int) -> np.ndarray | None:
    """Applied actions [T, n_b] of one arm on one district, or None when no log is present."""
    f = run / policy / district / "steps.csv.gz"
    if f.exists():
        return pd.read_csv(f)[[f"a{i}" for i in range(n_b)]].values
    tape, manifest = run / policy / "tape.jsonl", run / policy / "manifest.json"
    if tape.exists() and manifest.exists():
        k = json.loads(manifest.read_text())["batch_order"].index(district)
        with open(tape) as fh:
            return np.array([json.loads(line)["actions"][k] for line in fh], dtype=float)
    return None


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-dir", default=str(REPO / "notebooks/runs/spark_fullyear"))
    args = ap.parse_args()
    run = Path(args.run_dir)

    rows = []
    for d in DISTRICTS:
        nc = np.load(run / "no_control" / d / "series.npz")
        n_b = sum(1 for k in nc.files if k.startswith("b") and k.endswith("_net"))
        surplus = -np.stack([nc[f"b{i}_net"] for i in range(n_b)], axis=1)  # solar - load
        refs = {}
        for step, ref_arm in REFERENCE.items():
            ref_acts = load_actions(run, ref_arm, d, n_b)
            refs[step] = tokens(ref_acts, step) if ref_acts is not None else None

        for p in POLICIES:
            acts = load_actions(run, p, d, n_b)
            if acts is None:
                continue
            step = STEP_PCT.get(p, 20)
            ref_tok = refs[step]
            tok = tokens(acts, step)
            n = tok.size
            charge = np.char.startswith(tok, "CHARGE").sum()
            disch = np.char.startswith(tok, "DISCHARGE").sum()
            idle = (tok == "IDLE").sum()
            churn = float(np.mean(tok[1:] != tok[:-1]))
            T = min(len(acts), len(surplus))
            corr = [float(np.corrcoef(acts[:T, i], surplus[:T, i])[0, 1])
                    for i in range(n_b) if acts[:T, i].std() > 1e-9]
            agree = (float(np.mean(tok[:len(ref_tok)] == ref_tok[:len(tok)]))
                     if ref_tok is not None else float("nan"))
            rows.append({
                "district": d, "policy": p, "grid tokens": 2 * (100 // step) + 1, "decisions": n,
                "charge %": 100 * charge / n, "idle %": 100 * idle / n, "discharge %": 100 * disch / n,
                "mean |a|": float(np.abs(acts).mean()), "|a|>0.6 %": 100 * float((np.abs(acts) > BIG_MOVE).mean()),
                "churn %": 100 * churn, "timing corr": float(np.mean(corr)) if corr else float("nan"),
                "agrees with quantised expert %": 100 * agree,
                "smallest step %": 100 * float(np.isin(tok, (f"CHARGE_{step}", f"DISCHARGE_{step}")).mean()),
            })
    df = pd.DataFrame(rows)
    df.to_csv(run / "behaviour.csv", index=False)
    summary = REPO / "results" / "summary"
    if summary.exists():
        df.round(4).to_csv(summary / "behaviour.csv", index=False)
    pd.set_option("display.width", 220)
    for d in DISTRICTS:
        sub = df[df.district == d].drop(columns=["district", "decisions"]).set_index("policy")
        print(f"\n=== {d} ===")
        print(sub.round(2).to_string())
    print(f"\nwritten: {run}/behaviour.csv")


if __name__ == "__main__":
    main()
