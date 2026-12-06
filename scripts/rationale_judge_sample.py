"""RQ3: draw the blind, stratified rationale sample (unseen district; time block × action class).

Sources: pr2f, pr2f_w (weather variants), justify, base_cot. Outputs (``--out``):
judge_items.jsonl (what the judge sees), judge_key.csv, human_items.csv.
``--v2``: 50 items per arm (weather 17/17/16), seed 1, excluding decisions already sampled;
a further batch with ``--seed 2 --id-prefix S``; human subset 25 per arm.

Usage:  python scripts/rationale_judge_sample.py [--seed 0]
        python scripts/rationale_judge_sample.py --v2
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "notebooks" / "runs"
THOUGHT = re.compile(r"<thought>(.*?)</thought>", re.DOTALL)
ACTION = re.compile(r"<action building=(\d+)>\s*([A-Z_0-9]+)\s*</action>")
HOUR = re.compile(r"\b(\d{2}):00\b")

SOURCES = [  # (source label, run dir, arm, district index in the tape, district name, quota)
    ("pr2f", "spark_fullyear", "pr2f", 0, "unseen", 100),
    ("pr2f_w", "spark_fullyear_weather", "pr2f", 0, "unseen_pv070", 40),
    ("pr2f_w", "spark_fullyear_weather", "pr2f", 1, "unseen_pv120", 40),
    ("pr2f_w", "spark_fullyear_weather", "pr2f", 2, "unseen_clouds", 40),
    ("justify", "spark_fullyear", "justify", 0, "unseen", 90),
    ("base_cot", "spark_fullyear", "base_cot", 0, "unseen", 90),
]


def block_of(hour: int) -> str:
    """Time block of a rendered hour."""
    if 7 <= hour <= 15:
        return "solar"
    if 16 <= hour <= 21:
        return "peak"
    return "night"


def class_of(actions: list[str]) -> str:
    """Action class of one answer: any discharge, else any charge, else idle."""
    if any(a.startswith("DISCHARGE") for a in actions):
        return "discharge"
    if any(a.startswith("CHARGE") for a in actions):
        return "charge"
    return "idle"


def stratified(cells: dict[tuple, list], quota: int, rng: random.Random) -> list:
    """Draw ``quota`` items as evenly as possible across the cells."""
    pools = {k: rng.sample(v, len(v)) for k, v in cells.items()}
    out: list = []
    while len(out) < quota and any(pools.values()):
        for k in sorted(pools):
            if pools[k] and len(out) < quota:
                out.append(pools[k].pop())
    return out


SOURCES_V2 = [
    ("pr2f", "spark_fullyear", "pr2f", 0, "unseen", 50),
    ("pr2f_w", "spark_fullyear_weather", "pr2f", 0, "unseen_pv070", 17),
    ("pr2f_w", "spark_fullyear_weather", "pr2f", 1, "unseen_pv120", 17),
    ("pr2f_w", "spark_fullyear_weather", "pr2f", 2, "unseen_clouds", 16),
    ("justify", "spark_fullyear", "justify", 0, "unseen", 50),
    ("base_cot", "spark_fullyear", "base_cot", 0, "unseen", 50),
]


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--human-n", type=int, default=100)
    ap.add_argument("--id-prefix", default="R", help="item id prefix (the second v2 batch used S)")
    ap.add_argument("--v2", action="store_true", help="rubric-v2 sample: 50/arm, v1 excluded, human 25/arm")
    args = ap.parse_args()
    if args.v2 and args.seed == 0:
        args.seed = 1
    rng = random.Random(args.seed)
    out = Path(args.out or RUNS / ("rationale_judge_v2" if args.v2 else "rationale_judge"))
    out.mkdir(parents=True, exist_ok=True)
    seen: set = set()
    if args.v2:  # exclude every decision already in ANY earlier sample (v1, v2, v2b, ...)
        for key in RUNS.glob("rationale_judge*/judge_key.csv"):
            if key.parent != out:
                prev = pd.read_csv(key)
                seen |= set(zip(prev.run, prev.district, prev.t))

    items: list[dict] = []
    for source, run, arm, idx, district, quota in (SOURCES_V2 if args.v2 else SOURCES):
        cells: dict[tuple, list] = defaultdict(list)
        with open(RUNS / run / arm / "tape.jsonl") as f:
            for line in f:
                rec = json.loads(line)
                raw, state = rec["raw"][idx], rec["state_text"][idx]
                m = THOUGHT.search(raw)
                acts = [a for _, a in sorted(ACTION.findall(raw), key=lambda x: int(x[0]))]
                hm = HOUR.search(state)
                if not m or not acts or not hm or (run, district, rec["t"]) in seen:
                    continue
                hour = int(hm.group(1))
                cells[(block_of(hour), class_of(acts))].append({
                    "source": source, "run": run, "district": district, "t": rec["t"], "hour": hour,
                    "block": block_of(hour), "action_class": class_of(acts), "state": state,
                    "rationale": m.group(1).strip(),
                    "actions": ", ".join(f"B{i}: {a}" for i, a in enumerate(acts))})
        items += stratified(cells, quota, rng)

    rng.shuffle(items)
    ids = rng.sample(range(1000, 10000), len(items))
    for it, i in zip(items, ids):
        it["id"] = f"{args.id_prefix}{i}"
    with open(out / "judge_items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps({k: it[k] for k in ("id", "state", "rationale", "actions")}) + "\n")
    key = pd.DataFrame(items)[["id", "source", "run", "district", "t", "hour", "block", "action_class"]]
    key.to_csv(out / "judge_key.csv", index=False)
    if args.v2:  # 25 per arm, then shuffled
        by: dict = defaultdict(list)
        for it in items:
            by[it["source"]].append(it)
        pick = [x for src in sorted(by) for x in rng.sample(by[src], 25)]
        rng.shuffle(pick)
        human = pd.DataFrame(pick)[["id", "state", "rationale", "actions"]]
        cols = ("grounding", "consistency", "soundness", "coverage", "acceptability")
    else:
        human = pd.DataFrame(rng.sample(items, args.human_n))[["id", "state", "rationale", "actions"]]
        cols = ("grounding", "consistency", "soundness", "specificity", "trust")
    for col in cols:
        human[col] = ""
    human.to_csv(out / "human_items.csv", index=False)
    print(key.groupby(["source", "block", "action_class"]).size().unstack(fill_value=0).to_string())
    print(f"\n{len(items)} judge items, {len(human)} human items -> {out}")


if __name__ == "__main__":
    main()
