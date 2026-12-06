"""RQ3: check the full-year rationales for consistency with the actions and grounding in the state.

Usage:  python scripts/rationale_analysis.py [--run-dir DIR] [--arms pr2f base_cot justify]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.agent import ACTION_RE  # noqa: E402

DISTRICTS = ("unseen", "train012", "train345")
THOUGHT = re.compile(r"<thought>(.*?)</thought>", re.DOTALL)
STATE_HEAD = re.compile(r"price=(\w+)\s*\|\s*carbon=(\w+)")
BUILDING = re.compile(r"B(\d+):\s*SoC=\s*([\d.]+)%\s+load=([\d.]+)\s*kWh\s+solar=([\d.]+)\s*kWh")
NEGATION = re.compile(r"\b(?:no|not|avoid|without|rather than|instead of|never|don't|cannot|can't)\s+\w*\s?")

# Claims are read by adjacency: the adjective must sit next to its own subject.
LEVEL = {"high": "high", "peak": "high", "expensive": "high", "dear": "high", "dirty": "high",
         "intense": "high", "low": "low", "cheap": "low", "off-peak": "low", "clean": "low",
         "mid": "mid", "moderate": "mid", "medium": "mid"}
_ADJ = "|".join(LEVEL)
_SUBJ = r"price|tariff|carbon|emissions"
_HEDGE = r"(?:only|quite|very|still|fairly|rather|relatively|somewhat)\s+"
SUBJ_FIRST = re.compile(rf"\b({_SUBJ})\b\s*(?:is|are|looks?|remains?|stays?|sits?)?\s*(?:{_HEDGE})?({_ADJ})\b", re.I)
ADJ_FIRST = re.compile(rf"\b({_ADJ})\b[- ]?({_SUBJ})\b", re.I)

CLAIMS = {  # claims with no subject/adjective ambiguity
    "no solar": re.compile(r"\b(?:no|zero|without|nil)\s+(?:solar|sun|generation|pv)\b|\bovernight\b|\bafter dark\b|\bnight\b", re.I),
    "solar surplus": re.compile(r"\b(?:surplus|excess)\b|\bsolar\s+(?:exceeds|covers|above|is\s+high)\b", re.I),
    "battery empty": re.compile(r"\b(?:empty|flat|depleted|no\s+reserve|nothing\s+stored)\b", re.I),
    "battery full": re.compile(r"(?<!near )(?<!nearly )(?<!relatively )(?<!almost )(?<!fairly )\b(?:full|topped\s+up|at\s+capacity)\b", re.I),
    "battery near full": re.compile(r"\b(?:near(?:ly)?|relatively|almost|fairly)\s+full\b", re.I),
}


def clause_claims(thought: str) -> set[str]:
    """Price and carbon claims, each bound to the subject it sits next to."""
    found = set()
    for rx, order in ((SUBJ_FIRST, "subject"), (ADJ_FIRST, "adjective")):
        for m in rx.finditer(thought):
            subj = (m.group(1) if order == "subject" else m.group(2)).lower()
            adj = (m.group(2) if order == "subject" else m.group(1)).lower()
            subj = "price" if subj in ("price", "tariff") else "carbon"
            found.add(f"{subj} {LEVEL[adj]}")
    return found


def state_facts(state_text: str) -> dict:
    """Price/carbon buckets and per-building solar, load and state of charge."""
    head = STATE_HEAD.search(state_text)
    bs = BUILDING.findall(state_text)
    return {
        "price": head.group(1) if head else "?",
        "carbon": head.group(2) if head else "?",
        "soc": [float(b[1]) for b in bs],
        "load": [float(b[2]) for b in bs],
        "solar": [float(b[3]) for b in bs],
    }


def verdict(claim: str, f: dict) -> bool:
    """Is this claim true of the state that was given?"""
    return {
        "price high": f["price"] == "PEAK",
        "price low": f["price"] == "LOW",
        "price mid": f["price"] == "LOW",  # the tariff has two buckets; "mid" reads as not-peak
        "carbon high": f["carbon"] == "HIGH",
        "carbon low": f["carbon"] == "LOW",
        "carbon mid": f["carbon"] == "MID",
        "no solar": max(f["solar"], default=0.0) == 0.0,
        "solar surplus": any(s > l for s, l in zip(f["solar"], f["load"])),
        "battery empty": min(f["soc"], default=0.0) < 5.0,
        "battery full": max(f["soc"], default=0.0) > 95.0,
        "battery near full": max(f["soc"], default=0.0) > 60.0,
    }[claim]


def intents(thought: str) -> set[str]:
    """Action intents stated in the text, ignoring negated mentions."""
    clean = NEGATION.sub(" ", thought.lower())
    out = set()
    if re.search(r"\bdischarg", clean):
        out.add("DISCHARGE")
    if re.search(r"(?<!dis)\bcharg", clean):
        out.add("CHARGE")
    if re.search(r"\b(idle|hold|wait|stand\s?by|do nothing|leave)\b", clean):
        out.add("IDLE")
    return out


def taken(raw: str) -> set[str]:
    """Action classes actually emitted in the same answer."""
    return {m.group(2).upper() for m in ACTION_RE.finditer(raw)}


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-dir", default=str(REPO / "notebooks/runs/spark_fullyear"))
    ap.add_argument("--arms", nargs="*", default=["pr2f", "base_cot", "justify"])
    args = ap.parse_args()
    run = Path(args.run_dir)

    summary, claim_rows = [], []
    for arm in args.arms:
        tape = run / arm / "tape.jsonl"
        if not tape.exists():
            continue
        n = with_thought = words = consistent = has_intent = 0
        claims: Counter = Counter()
        correct: Counter = Counter()
        negated = 0
        with open(tape) as f:
            for line in f:
                rec = json.loads(line)
                for i, (st, raw) in enumerate(zip(rec["state_text"], rec["raw"])):
                    n += 1
                    m = THOUGHT.search(raw)
                    if not m:
                        continue
                    with_thought += 1
                    th = m.group(1).strip()
                    words += len(th.split())
                    negated += len(NEGATION.findall(th))
                    facts = state_facts(st)
                    stated = {c for c, rx in CLAIMS.items() if rx.search(th)} | clause_claims(th)
                    for claim in stated:
                        claims[claim] += 1
                        correct[claim] += int(verdict(claim, facts))
                    want, did = intents(th), taken(raw)
                    if want:
                        has_intent += 1
                        consistent += int(want <= did or bool(want & did))
        summary.append({
            "arm": arm, "answers": n, "with rationale": with_thought,
            "rationale %": round(100 * with_thought / n, 1),
            "mean words": round(words / max(with_thought, 1), 1),
            "states an intent %": round(100 * has_intent / max(with_thought, 1), 1),
            "intent matches action %": round(100 * consistent / max(has_intent, 1), 1),
            "negations per rationale": round(negated / max(with_thought, 1), 2),
        })
        for claim, c in claims.most_common():
            claim_rows.append({"arm": arm, "claim": claim, "times made": c,
                               "true of the state %": round(100 * correct[claim] / c, 1)})
    pd.set_option("display.width", 200)
    print(pd.DataFrame(summary).to_string(index=False))
    print()
    print(pd.DataFrame(claim_rows).to_string(index=False))
    pd.DataFrame(summary).to_csv(run / "rationale_summary.csv", index=False)
    pd.DataFrame(claim_rows).to_csv(run / "rationale_claims.csv", index=False)
    print(f"\nwritten: {run}/rationale_summary.csv, rationale_claims.csv")


if __name__ == "__main__":
    main()
