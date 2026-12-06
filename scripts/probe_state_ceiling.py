"""How much of the expert's decision the text state preserves: gradient-boosted probes on the
rendered state fields, random and time-ordered 80/20 splits, with and without "last net".

Usage (CPU, about a minute):
  python scripts/probe_state_ceiling.py [corpus.jsonl]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split

DEFAULT_CORPUS = str(Path(__file__).resolve().parents[1] / "notebooks/artifacts/sft_datasets"
                     / "sac_merlin_distill_20260707_002108.jsonl")

MONTHS = {m: i for i, m in enumerate(
    "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), start=1)}
DAYS = {d: i for i, d in enumerate("Mon Tue Wed Thu Fri Sat Sun".split())}
PRICE = {"LOW": 0, "PEAK": 1}
CARBON = {"LOW": 0, "MID": 1, "HIGH": 2}

HEADER = re.compile(r"(\w{3}), (\w{3}) (\d{1,2}):00\s*\|\s*price=(\w+)\s*\|\s*carbon=(\w+)")
BUILDING = re.compile(
    r"B(\d+):\s*SoC=\s*([\d.]+)%\s*load=([\d.-]+) kWh\s*solar=([\d.-]+) kWh"
    r"\s*last net=(n/a|[+-]?[\d.]+)")
ACTION = re.compile(r"<action building=(\d+)>([A-Z_0-9]+)</action>")


def direction(token: str) -> str:
    """Collapse an action token to CHARGE, DISCHARGE or IDLE."""
    if token.startswith("CHARGE"):
        return "CHARGE"
    if token.startswith("DISCHARGE"):
        return "DISCHARGE"
    return "IDLE"


def parse(path: str) -> pd.DataFrame:
    """One row per building-cell: the state fields as printed, and the expert's token."""
    rows = []
    for line in open(path):
        rec = json.loads(line)
        h = HEADER.search(rec["prompt"])
        if not h:
            continue
        month, day, hour, price, carbon = h.groups()
        acts = {int(b): tok for b, tok in ACTION.findall(rec["response"])}
        for m in BUILDING.finditer(rec["prompt"]):
            slot, soc, load, solar, lastnet = m.groups()
            slot = int(slot)
            if slot not in acts:
                continue
            rows.append({
                "t": rec.get("t"),
                "month": MONTHS[month], "weekday": DAYS[day], "hour": int(hour),
                "price": PRICE[price], "carbon": CARBON[carbon],
                "slot": slot,
                "soc": float(soc), "load": float(load), "solar": float(solar),
                "last_net": np.nan if lastnet == "n/a" else float(lastnet),
                "token": acts[slot],
            })
    df = pd.DataFrame(rows)
    df["dir"] = df["token"].map(direction)
    return df


def run(df: pd.DataFrame, cols: list[str], label: str, seed: int, temporal: bool):
    """Fit one probe and return its test accuracy and the CHARGE/DISCHARGE recalls."""
    X, y = df[cols], df[label]
    if temporal:
        # Adjacent hours are near-duplicates: the time-ordered split is the reported ceiling.
        cut = int(len(df) * 0.8)
        order = np.argsort(df["t"].to_numpy(), kind="stable")
        idx_tr, idx_te = order[:cut], order[cut:]
        Xtr, Xte = X.iloc[idx_tr], X.iloc[idx_te]
        ytr, yte = y.iloc[idx_tr], y.iloc[idx_te]
    else:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=y)
    clf = HistGradientBoostingClassifier(random_state=seed, max_iter=300)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    acc = accuracy_score(yte, pred)
    rec = {}
    for cls in ("CHARGE", "DISCHARGE"):
        if cls in set(yte):
            rec[cls] = recall_score(yte, pred, labels=[cls], average="macro",
                                    zero_division=0)
    return acc, rec


def main() -> None:
    """Parse the corpus and print the probe accuracies for both splits."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", nargs="?", default=DEFAULT_CORPUS, help="distillation corpus (JSONL)")
    path = ap.parse_args().corpus
    df = parse(path)
    total = len(df)
    df = df.dropna(subset=["last_net"]).reset_index(drop=True)
    print(f"corpus            : {path}")
    print(f"building-cells    : {total}  ({total - len(df)} dropped, last net undefined at t<=1)")
    print(f"used              : {len(df)}\n")

    base = ["month", "weekday", "hour", "price", "carbon", "slot",
            "soc", "load", "solar"]
    withln = base + ["last_net"]

    for temporal in (False, True):
        name = "TIME-ORDERED 80/20 (no leakage)" if temporal else "RANDOM 80/20 (adjacent hours leak across the split)"
        print("=" * 74)
        print(name)
        print("=" * 74)
        print(f"{'Probe target':<26} {'without last net':>17} {'with last net':>15} {'delta':>9}")
        a0, r0 = run(df, base, "token", 0, temporal)
        a1, r1 = run(df, withln, "token", 0, temporal)
        print(f"{'11-way action token':<26} {a0:>17.3f} {a1:>15.3f} {(a1-a0)*100:>+8.1f} pp")
        d0, dr0 = run(df, base, "dir", 0, temporal)
        d1, dr1 = run(df, withln, "dir", 0, temporal)
        print(f"{'3-way direction':<26} {d0:>17.3f} {d1:>15.3f} {(d1-d0)*100:>+8.1f} pp")
        for cls in ("CHARGE", "DISCHARGE"):
            if cls in dr0 and cls in dr1:
                print(f"{cls + ' recall':<26} {dr0[cls]:>17.3f} {dr1[cls]:>15.3f} "
                      f"{(dr1[cls]-dr0[cls])*100:>+8.1f} pp")
        print()


if __name__ == "__main__":
    main()
