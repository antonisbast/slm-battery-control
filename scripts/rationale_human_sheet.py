"""RQ3: build an offline HTML rating page for the blind human subset (human_items.csv) and the
rubric; the page exports human_scores_<rater>.csv.

Usage:
  python scripts/rationale_human_sheet.py                       # batch rationale_judge_v2, rater "student"
  python scripts/rationale_human_sheet.py --batch rationale_judge_v2b
  python scripts/rationale_human_sheet.py --rater supervisor    # the second rater's copy of the same items
"""
from __future__ import annotations

import argparse
import html
import json
import logging
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "notebooks" / "runs"
RUBRIC = REPO / "scripts" / "rationale_judge_rubric_v2.md"
CRITERIA = ("grounding", "consistency", "soundness", "coverage", "acceptability")

log = logging.getLogger("human_sheet")

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rationale rating</title>
<style>
:root{--bg:#fafaf8;--fg:#1d1d1b;--muted:#6b6b66;--line:#dddcd6;--card:#fff;--accent:#2f5d8a;--sel:#2f5d8a;--selfg:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#1b1b1a;--fg:#ecebe6;--muted:#a3a29c;--line:#3a3936;--card:#242422;--accent:#8db4dc;--sel:#8db4dc;--selfg:#111}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,system-ui,sans-serif}
main{max-width:860px;margin:0 auto;padding:16px}
header{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between}
h1{font-size:18px;margin:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin:12px 0}
pre{white-space:pre-wrap;font:13px/1.45 ui-monospace,Menlo,monospace;margin:4px 0 0}
.lab{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
.row{display:flex;flex-wrap:wrap;align-items:center;gap:8px;padding:6px 0;border-top:1px solid var(--line)}
.row:first-child{border-top:0}.row .name{width:130px;font-weight:600}
button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:6px;padding:4px 12px;cursor:pointer}
button.on{background:var(--sel);color:var(--selfg);border-color:var(--sel)}
.nav{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
textarea{width:100%;box-sizing:border-box;font:inherit;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);padding:6px}
details summary{cursor:pointer;color:var(--accent)}
.hint{color:var(--muted);font-size:13px}
.done{color:#3b7d3b}
</style></head><body><main>
<header><h1>Rationale rating · __BATCH__ · rater: __RATER__</h1><span id="progress" class="hint"></span></header>
<details class="card"><summary>Rubric (read once before you start; same text the model judges received)</summary><pre>__RUBRIC__</pre></details>
<div class="card"><div class="lab">Item <span id="pos"></span> · <span id="iid"></span> <span id="status"></span></div>
<div class="lab" style="margin-top:10px">State the controller read</div><pre id="state"></pre>
<div class="lab" style="margin-top:10px">Rationale</div><div id="rationale" style="font-size:16px"></div>
<div class="lab" style="margin-top:10px">Actions taken</div><pre id="actions"></pre></div>
<div class="card" id="scores"></div>
<div class="card"><div class="lab">Reason (one line, needed when any score is below 2)</div><textarea id="note" rows="2"></textarea></div>
<div class="nav"><button id="prev">&larr; Previous</button><button id="next">Next &rarr;</button>
<button id="first">First unrated</button><button id="export">Download scores (CSV)</button>
<label class="hint"><input type="file" id="load" accept=".csv"> resume from a downloaded CSV</label></div>
<p class="hint">Scores are kept in this browser as you go. Download the CSV at the end, and now and then as a backup.
Keys: 0, 1, 2 score the next unscored criterion, n = not applicable (grounding only), arrow keys move between items.</p>
</main><script>
const ITEMS=__ITEMS__;const CRIT=__CRIT__;const KEY="rating:__BATCH__:__RATER__";
const HELP={grounding:"facts stated are true of the state (NA: states no checkable fact)",consistency:"reasoning implies the actions, building by building",soundness:"a good reason under the battery economics",coverage:"names the decisive factors present this hour",acceptability:"would a domain reviewer accept the decision"};
let S={};try{S=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){S={}}
let i=0;const $=id=>document.getElementById(id);
function save(){try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}}
function rated(it){const s=S[it.id];return s&&CRIT.every(c=>s[c]!==undefined&&s[c]!=="")}
function render(){const it=ITEMS[i];const s=S[it.id]||{};
$("pos").textContent=(i+1)+" of "+ITEMS.length;$("iid").textContent=it.id;
$("status").innerHTML=rated(it)?'<span class="done">· complete</span>':"";
$("state").textContent=it.state;$("rationale").textContent=it.rationale;$("actions").textContent=it.actions;
const box=$("scores");box.innerHTML="";
CRIT.forEach(c=>{const r=document.createElement("div");r.className="row";
r.innerHTML='<span class="name">'+c+'</span>';
const opts=c==="grounding"?["0","1","2","NA"]:["0","1","2"];
opts.forEach(v=>{const b=document.createElement("button");b.textContent=v;if(s[c]===v)b.className="on";
b.onclick=()=>{S[it.id]=Object.assign({},S[it.id]||{},{[c]:v});save();render()};r.appendChild(b)});
const h=document.createElement("span");h.className="hint";h.textContent=HELP[c];r.appendChild(h);box.appendChild(r)});
$("note").value=s.note||"";
$("progress").textContent=ITEMS.filter(rated).length+" of "+ITEMS.length+" rated"}
$("note").oninput=e=>{const it=ITEMS[i];S[it.id]=Object.assign({},S[it.id]||{},{note:e.target.value});save()};
$("prev").onclick=()=>{if(i>0){i--;render()}};$("next").onclick=()=>{if(i<ITEMS.length-1){i++;render()}};
$("first").onclick=()=>{const k=ITEMS.findIndex(it=>!rated(it));if(k>=0){i=k;render()}};
function csvq(v){v=(v==null?"":String(v));return /[",\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v}
$("export").onclick=()=>{const rows=[["id",...CRIT,"reason"].join(",")];
ITEMS.forEach(it=>{const s=S[it.id]||{};rows.push([it.id,...CRIT.map(c=>s[c]||""),s.note||""].map(csvq).join(","))});
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([rows.join("\n")+"\n"],{type:"text/csv"}));
a.download="human_scores___RATER__.csv";a.click()};
function parseCSV(t){const out=[];let row=[],f="",q=false;for(let k=0;k<t.length;k++){const ch=t[k];
if(q){if(ch=='"'){if(t[k+1]=='"'){f+='"';k++}else q=false}else f+=ch}
else if(ch=='"')q=true;else if(ch==","){row.push(f);f=""}else if(ch=="\n"){row.push(f);out.push(row);row=[];f=""}else if(ch!="\r")f+=ch}
if(f||row.length){row.push(f);out.push(row)}return out}
$("load").onchange=e=>{const r=new FileReader();r.onload=()=>{const rows=parseCSV(r.result);const h=rows[0];
rows.slice(1).forEach(x=>{if(!x[0])return;const s={};CRIT.forEach(c=>{const v=x[h.indexOf(c)];if(v)s[c]=v});
const n=x[h.indexOf("reason")];if(n)s.note=n;S[x[0]]=s});save();render()};r.readAsText(e.target.files[0])};
document.addEventListener("keydown",e=>{if(e.target.tagName==="TEXTAREA")return;
if(e.key==="ArrowRight")$("next").click();else if(e.key==="ArrowLeft")$("prev").click();
else if(["0","1","2","n"].includes(e.key)){const it=ITEMS[i];const s=S[it.id]||{};
const c=CRIT.find(c=>s[c]===undefined||s[c]==="");if(!c)return;const v=e.key==="n"?"NA":e.key;
if(v==="NA"&&c!=="grounding")return;S[it.id]=Object.assign({},s,{[c]:v});save();render()}});
render();
</script></body></html>
"""


def rubric_text() -> str:
    """The rubric's task context, criteria and rules, exactly as the model judges received them."""
    text = RUBRIC.read_text()
    return text[text.index("## Task context"):text.index("## Measured automatically")].strip()


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--batch", default="rationale_judge_v2", help="folder under notebooks/runs/")
    ap.add_argument("--rater", default="student", help="rater name, used in the output file names")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    folder = RUNS / args.batch
    items = pd.read_csv(folder / "human_items.csv")[["id", "state", "rationale", "actions"]]
    payload = json.dumps(items.to_dict("records"), ensure_ascii=False).replace("</", "<\\/")
    page = (PAGE.replace("__ITEMS__", payload)
                .replace("__CRIT__", json.dumps(list(CRITERIA)))
                .replace("__RUBRIC__", html.escape(rubric_text()))
                .replace("__BATCH__", html.escape(args.batch))
                .replace("__RATER__", html.escape(args.rater)))
    out = folder / f"human_rating_{args.rater}.html"
    out.write_text(page)
    log.info("wrote %s (%d items); open it in a browser", out, len(items))


if __name__ == "__main__":
    main()
