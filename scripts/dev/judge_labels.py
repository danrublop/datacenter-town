"""Sample 50 resident lines for validating the LLM judge, and write a local labelling page.

Writes data/judge/items.jsonl and reports/judge-labels.html (self-contained; labels live in
localStorage, Export downloads labels.json). Score with scripts/dev/judge_run.py --labels.

  python scripts/dev/judge_labels.py
"""
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STORAGE = ROOT / "environment/frontend_server/storage"
PERSONAS = ROOT / "reverie/backend_server/mind/personas"
# 3d first; the rest are recent runs whose llm_calls log the keep-talking-or-leave answer
RUNS = ["stg-tom-maya-3d", "stg-tom-maya-v7", "stg-tom-maya-v6b", "stg-tom-maya-short2", "stg-tom-maya-short1", "stg-tom-maya-v6"]
N, N_LEAVE, PER_CONV, SEED = 50, 8, 4, 20261222
MOVES = ["agree", "concede", "validate", "push back", "question", "new topic", "leave"]


def persona_summary(name):
    i = json.loads((PERSONAS / name / "identity.json").read_text())["identity"]
    stakes = " ".join(f"- {s['text']} (so: {' '.join(s['reasons'])})" for s in i["stakes"])
    return f"{name}, {i['age']}. {i['occupation']}. Traits: {', '.join(i['traits'])}. Stakes: {stakes}"


def leave_lines(run):
    """Lines whose turn call answered 'leave' to 'keep talking or leave?'."""
    out = set()
    for l in open(STORAGE / run / "experiment/llm_calls.jsonl"):
        if '"run_gpt_generate_iterative_chat_utt"' not in l:
            continue
        resp = (json.loads(l).get("result") or {}).get("response") or ""
        if not re.search(r'keep talking or leave\?"\s*:\s*"[^"]*leave', resp, re.I):
            continue
        try:
            d = json.loads(resp[resp.index("{"):resp.rindex("}") + 1])
        except ValueError:
            continue
        out.update(v.strip() for k, v in d.items() if isinstance(v, str) and k in ("Tom Whitaker", "Maya Okonkwo"))
    return out


def candidates():
    for run in RUNS:
        leaves = leave_lines(run)
        for conv in map(json.loads, open(STORAGE / run / "experiment/conversations.jsonl")):
            u = conv["utterances"]
            for k in range(1, len(u)):   # skip openers: the move label needs a line before it
                yield {"run": run, "conv": conv["step"], "time": conv["time"], "turn": k,
                       "speaker": u[k][0], "line": u[k][1], "context": u[max(0, k - 3):k],
                       "logged_leave": u[k][1].strip() in leaves}


def sample():
    rng = random.Random(SEED)
    pool = list(candidates())
    rng.shuffle(pool)
    pool.sort(key=lambda c: c["run"] != RUNS[0])   # stable: 3d lines first, shuffled within
    picked, per_conv = [], {}

    def take(c):
        key = (c["run"], c["conv"])
        if any(p["line"] == c["line"] for p in picked) or per_conv.get(key, 0) >= PER_CONV:
            return
        per_conv[key] = per_conv.get(key, 0) + 1
        picked.append(c)

    for c in [c for c in pool if c["logged_leave"]]:
        if sum(p["logged_leave"] for p in picked) < N_LEAVE:
            take(c)
    for c in pool:   # the rest: no more leaves, half per speaker
        if len(picked) < N and not c["logged_leave"] and sum(p["speaker"] == c["speaker"] for p in picked) < N // 2:
            take(c)
    rng.shuffle(picked)
    names = {c["speaker"] for c in picked}
    summaries = {n: persona_summary(n) for n in names}
    return [dict(id=f"j{i:02d}", persona=summaries[c["speaker"]], **c) for i, c in enumerate(picked)]


PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>Judge labels</title>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<style>
body{background:#16181c;color:#d8dadf;font:15px/1.5 system-ui,sans-serif;max-width:820px;margin:24px auto;padding:0 16px}
.ctx{color:#8a8f98;margin:4px 0}.line{background:#22252b;padding:12px;border-radius:6px;margin:10px 0;font-size:16px}
.who{font-weight:600}.persona{color:#9aa0a8;font-size:13px;margin:8px 0 16px}
button{background:#2a2e35;color:#d8dadf;border:1px solid #3a3f48;border-radius:5px;padding:6px 11px;margin:3px;cursor:pointer;font:inherit}
button.on{background:#3d6ea8;border-color:#5b8cc6;color:#fff}h3{margin:16px 0 4px;font-size:14px;color:#9aa0a8;font-weight:500}
.bar{display:flex;justify-content:space-between;align-items:center}.keys{color:#6c717a;font-size:12px;margin-top:20px}
</style></head><body>
<div class="bar"><span id="pos"></span><span><button id="prev">&larr; prev</button><button id="next">next &rarr;</button><button id="exp">Export</button></span></div>
<div id="item"></div>
<h3>Move (keys 1-7)</h3><div id="moves"></div>
<h3>Would this person, with these stakes and reasons, say this line? (y / n)</h3>
<div><button data-ic="yes">yes</button><button data-ic="no">no</button></div>
<div class="keys">1-7 move, y/n in character, &larr;/&rarr; or j/k to move, labels save in this browser.</div>
<script>
const ITEMS=__ITEMS__, MOVES=__MOVES__, KEY="judge-labels-v1";
const L=JSON.parse(localStorage.getItem(KEY)||"{}"); let i=0;
const $=id=>document.getElementById(id), esc=s=>s.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
$("moves").innerHTML=MOVES.map((m,k)=>`<button data-move="${m}">${k+1} ${m}</button>`).join("");
function set(k,v){const id=ITEMS[i].id;L[id]=Object.assign(L[id]||{},{[k]:v});localStorage.setItem(KEY,JSON.stringify(L));draw();}
function draw(){const it=ITEMS[i],l=L[it.id]||{},done=ITEMS.filter(x=>L[x.id]&&L[x.id].move&&L[x.id].in_character).length;
 $("pos").textContent=`${i+1} / ${ITEMS.length}  (${done} done)`;
 $("item").innerHTML=it.context.map(([s,t])=>`<div class="ctx"><span class="who">${esc(s)}:</span> ${esc(t)}</div>`).join("")+
  `<div class="line"><span class="who">${esc(it.speaker)}:</span> ${esc(it.line)}</div><div class="persona">${esc(it.persona)}</div>`;
 document.querySelectorAll("[data-move]").forEach(b=>b.classList.toggle("on",b.dataset.move===l.move));
 document.querySelectorAll("[data-ic]").forEach(b=>b.classList.toggle("on",b.dataset.ic===l.in_character));}
const go=d=>{i=Math.max(0,Math.min(ITEMS.length-1,i+d));draw();};
document.querySelectorAll("[data-move]").forEach(b=>b.onclick=()=>set("move",b.dataset.move));
document.querySelectorAll("[data-ic]").forEach(b=>b.onclick=()=>set("in_character",b.dataset.ic));
$("prev").onclick=()=>go(-1);$("next").onclick=()=>go(1);
$("exp").onclick=()=>{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(L,null,1)],{type:"application/json"}));a.download="labels.json";a.click();};
document.onkeydown=e=>{const k=e.key;if(k>="1"&&k<="7")set("move",MOVES[+k-1]);else if(k==="y"||k==="n")set("in_character",k==="y"?"yes":"no");
 else if(k==="ArrowRight"||k==="j")go(1);else if(k==="ArrowLeft"||k==="k")go(-1);};
draw();
</script></body></html>"""

if __name__ == "__main__":
    items = sample()
    out = ROOT / "data/judge/items.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(it) + "\n" for it in items))
    page = PAGE.replace("__ITEMS__", json.dumps(items).replace("</", "<\\/")).replace("__MOVES__", json.dumps(MOVES))
    (ROOT / "reports/judge-labels.html").write_text(page)
    from collections import Counter
    print(len(items), "items", dict(Counter(it["speaker"] for it in items)), dict(Counter(it["run"] for it in items)),
          "logged leaves:", sum(it["logged_leave"] for it in items))
