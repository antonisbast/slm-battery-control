"""RQ3: score the blind rationale sample with an OpenAI-compatible LLM judge (logged, resumable).

Keys are read from the project .env. Writes <out>/<judge>.jsonl and <out>/<judge>_scores.csv;
``--repeat N`` re-scores the first N items for self-consistency.

Usage:
  python scripts/rationale_judge_api.py --provider deepseek --model deepseek-flash --limit 10   # test
  python scripts/rationale_judge_api.py --provider deepseek --model deepseek-flash --repeat 50
  python scripts/rationale_judge_api.py --provider moonshot --model kimi-k3 --repeat 50
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path

import pandas as pd
import requests

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "notebooks" / "runs"
RUBRIC = REPO / "scripts" / "rationale_judge_rubric_v2.md"
ITEM_DIRS = (RUNS / "rationale_judge_v2", RUNS / "rationale_judge_v2b")
PROVIDERS = {
    "deepseek": ("https://api.deepseek.com/chat/completions", "DEEPSEEK_API_KEY"),
    "moonshot": ("https://api.moonshot.ai/v1/chat/completions", "KIMI_API_KEY"),
    "openai": ("https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY"),
}
CRITERIA = ("grounding", "consistency", "soundness", "coverage", "acceptability")
OUTPUT_SPEC = """
## Output

Return only a JSON object with these keys:
{"grounding": 0|1|2|"NA", "consistency": 0|1|2, "soundness": 0|1|2, "coverage": 0|1|2,
 "acceptability": 0|1|2, "reason": "<one line; required if any score is below 2>"}
"""

log = logging.getLogger("judge_api")


def system_prompt() -> str:
    """The rubric's task-context, criteria and rules sections, verbatim, plus the output spec."""
    text = RUBRIC.read_text()
    start = text.index("## Task context")
    end = text.index("## Measured automatically")
    return "You are rating natural-language rationales written by battery controllers.\n\n" \
        + text[start:end].strip() + "\n" + OUTPUT_SPEC


def user_prompt(item: dict) -> str:
    """One blind item in the fixed format both judges see."""
    return f"STATE:\n{item['state']}\n\nRATIONALE: {item['rationale']}\n\nACTIONS: {item['actions']}"


def read_key(name: str) -> str:
    """Read one key from the project .env (``KEY = value`` or ``KEY=value``)."""
    for line in open(REPO / ".env"):
        m = re.match(r"\s*(?:export\s+)?([A-Z_]+)\s*=\s*(.*)", line)
        if m and m.group(1) == name:
            return m.group(2).strip().strip('"').strip("'")
    raise KeyError(f"{name} not in .env")


def parse(content: str) -> dict:
    """Extract and validate the JSON scores from a response."""
    m = re.search(r"\{.*\}", content, re.S)
    d = json.loads(m.group(0))
    for c in CRITERIA:
        v = d[c]
        if not (v == "NA" and c == "grounding") and int(v) not in (0, 1, 2):
            raise ValueError(f"{c}={v}")
    return d


FIXED_TEMPERATURE = ("kimi-k3", "kimi-k2.6")  # these models reject any temperature but 1
NO_THINKING = ("deepseek-flash",)  # run as a non-reasoning judge: thinking off, temperature 0


def call(url: str, key: str, model: str, system: str, user: str, retries: int = 5) -> dict:
    """One chat completion with exponential backoff."""
    body = {"model": model, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if model not in FIXED_TEMPERATURE:
        body["temperature"] = 0
    if model in NO_THINKING:
        body["thinking"] = {"type": "disabled"}
    for k in range(retries):
        try:
            r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=(20, 300))
            if r.status_code == 200:
                return r.json()
            log.warning("HTTP %s: %s", r.status_code, r.text[:200])
        except requests.RequestException as e:
            log.warning("request failed: %s", e)
        time.sleep(2 ** k * 3)
    raise RuntimeError("judge call failed after retries")


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--provider", required=True, choices=list(PROVIDERS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N items only (test run)")
    ap.add_argument("--repeat", type=int, default=0, help="also re-score the first N items (judge consistency)")
    ap.add_argument("--workers", type=int, default=6, help="concurrent requests")
    ap.add_argument("--out", default=str(RUNS / "rationale_judge_v2"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    url, keyname = PROVIDERS[args.provider]
    key = read_key(keyname)
    system = system_prompt()
    items = [json.loads(line) for d in ITEM_DIRS for line in open(d / "judge_items.jsonl")]
    if args.limit:
        items = items[: args.limit]
    items = items + [{**it, "id": it["id"] + "#2"} for it in items[: args.repeat]]
    out = Path(args.out)
    judge = f"{args.provider}_{args.model}"
    logp = out / f"{judge}.jsonl"
    # Unparsed answers stay in the log and are asked again on the next run.
    done = ({r["id"] for r in map(json.loads, open(logp)) if r.get("scores")} if logp.exists() else set())
    (out / f"{judge}_system_prompt.txt").write_text(system)
    log.info("%s: %d items (%d already scored)", judge, len(items), len(done & {i["id"] for i in items}))

    import threading
    from concurrent.futures import ThreadPoolExecutor
    lock = threading.Lock()
    todo = [it for it in items if it["id"] not in done]

    def work(it: dict) -> None:
        resp = call(url, key, args.model, system, user_prompt(it))
        msg = resp["choices"][0]["message"]
        content = msg.get("content") or ""
        try:
            scores, err = parse(content), None
        except Exception as e:  # noqa: BLE001 — keep the raw reply, mark it
            scores, err = None, str(e)
        rec = {"id": it["id"], "model": resp.get("model"), "fingerprint": resp.get("system_fingerprint"),
               "usage": resp.get("usage"), "content": content,
               "reasoning_chars": len(msg.get("reasoning_content") or ""), "scores": scores, "parse_error": err}
        with lock:
            with open(logp, "a") as f:
                f.write(json.dumps(rec) + "\n")
            log.info("%s %s", it["id"], "ok" if scores else f"PARSE ERROR {err}")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, todo))

    rows = []
    for line in open(logp):
        r = json.loads(line)
        if r["scores"]:
            rows.append({"id": r["id"], **{c: r["scores"][c] for c in CRITERIA}, "reason": r["scores"].get("reason", "")})
    pd.DataFrame(rows).to_csv(out / f"{judge}_scores.csv", index=False)
    usage = [json.loads(line).get("usage") or {} for line in open(logp)]
    log.info("scored %d; tokens in %d / out %d", len(rows), sum(u.get("prompt_tokens", 0) for u in usage),
             sum(u.get("completion_tokens", 0) for u in usage))


if __name__ == "__main__":
    main()
