const assert = require("node:assert/strict");
const fs = require("node:fs");
const html = fs.readFileSync("environment/frontend_server/templates/dashboard/dashboard.html", "utf8");
const part = (re) => re.exec(html)[0];
const mindSizes = new Function(`${part(/const MIND_CORE = .*/)}\n${part(/function mindSizes\([\s\S]*?\n\}/)}\nreturn mindSizes;`)();
const dots = [{id: "stance", swing: 0}, ...Array.from({length: 80}, (_, i) => ({id: `reason.${i}`, swing: (i % 4) / 3}))];
for (const [gap, fits] of [[17, false], [40, true]]) {
  const spot = Object.fromEntries(dots.map((x, i) => [x.id, [(i % 9) * gap, Math.floor(i / 9) * gap]])), size = mindSizes(dots, spot, 14);
  dots.forEach((a, i) => dots.slice(0, i).forEach((b) => assert.ok(Math.hypot(spot[a.id][0] - spot[b.id][0], spot[a.id][1] - spot[b.id][1]) >= size(a) + size(b), `${a.id} and ${b.id} overlap`)));
  assert.equal(size(dots[4]) === 14, fits, "dots shrink only when they would touch");
  assert.ok(Math.abs(size(dots[4]) / size(dots[2]) - Math.sqrt(3)) < 1e-9, "dots shrink together, so their sizes still compare");
}
const group = new Function(`${part(/const MIND_PARTS = [\s\S]*?\};/)}\n${part(/const MIND_GROUPS = .*/)}\n${part(/const mindGroup = .*/)}\nreturn (x) => MIND_GROUPS[mindGroup(x)];`)();
assert.deepEqual([{id: "topic.water"}, {id: "reason.0"}, {id: "reason.3", who: "Maya"}, {id: "effect.noise"}, {id: "stakes.water"}, {id: "anchoring"}, {id: "trust"}, {id: "big_five.O"}].map(group),
  ["Topics", "Reasons", "Heard", "Effects", "Stakes", "Weights", "Weights", "Traits"], "every part is listed under its kind");
const mindShown = new Function("mind", `${part(/function mindShown\([\s\S]*?\n\}/)}\nreturn mindShown;`);
const parts = {dots: [["stance", 0], ["reason.0", 1], ["trust", 0], ["effect.noise", 0]].map(([id, swing]) => ({id, swing})), peaks: [{id: "trust", swing: 1}], feeds: [["reason.0", "stance"], ["effect.noise", "stance"]]};
for (const [open, ids] of [[null, ["stance", "reason.0", "trust"]], ["effect.noise", ["stance", "reason.0", "trust", "effect.noise"]]]) {
  const shown = mindShown({open})(parts);
  assert.deepEqual(shown.dots.map((x) => x.id), ids, "a part shows if it moves the score at any time in the run, or is open");
  assert.equal(shown.feeds.length, ids.length - 2, "no line goes to a hidden part");
}
const listHtml = new Function("mind", "data", `const esc = String, info = String, ctxCap = String, BIG_FIVE = [], agFold = (open, rows) => (open ? "<open>" : "<fold>") + rows.join("") + "</fold>", firstName = (n) => n.split(" ")[0], parseGameTime = String, dayTime = (t) => "at " + t;
${part(/const MIND_TOPICS = .*/)}\n${part(/const mindTopic = .*/)}\n${part(/const MIND_PARTS = [\s\S]*?\};/)}\n${part(/const MIND_GROUPS = .*/)}\n${part(/const mindOldCare = .*/)}\n${part(/function mindName\([\s\S]*?\n\}/)}\n${part(/function mindAbout\([\s\S]*?\n\}/)}
${part(/const mindReach = .*/)}\n${part(/const mindPush = .*/)}\n${part(/const mindTone = .*/)}\n${part(/const mindGroup = .*/)}\n${part(/const mindSwatch = .*/)}\n${part(/const mindTip = .*/)}
${part(/function mindRowHtml\([\s\S]*?\n\}/)}\n${part(/function mindListHtml\([\s\S]*?\n\}/)}\n${part(/function mindFacts\([\s\S]*?\n\}/)}\nreturn mindListHtml;`);
const tom = {name: "Tom W", feeds: [["reason.0", "topic.water"], ["reason.1", "topic.water"], ["trust", "reason.1"], ["topic.water", "stance"]], dots: [
  {id: "stance", value: -.46, push: -1, swing: 0}, {id: "topic.water", value: null, push: -1, swing: .4, topic: "water"}, {id: "trust", value: .3, push: .2, swing: .1},
  {id: "reason.0", value: .7, push: -1.2, swing: .5, topic: "water", text: "wells", who: null, t: null}, {id: "reason.1", value: .1, push: .2, swing: .1, topic: "water", text: "capped", who: "Maya O", t: "Mon"}]};
const listed = listHtml({d: {formula: "today"}})(tom);
assert.ok(!/<open>|aria-expanded="true"/.test(listed), "every dropdown is drawn closed, so opening one eases");
const facts = (id, html = listed) => [...html.split(`data-mind-row="${id}"`)[1].split("</button><fold>")[1].split("</fold>")[0].matchAll(/<span>(.*?)<\/span><span>(.*?)<\/span>/g)].map((m) => m.slice(1));
const rows = ["topic.water", "reason.0", "reason.1"].map((id) => ({dataset: {mindRow: id}, setAttribute(k, v) { this[k] = v; }, nextElementSibling: {classList: {toggle(k, v) { this[k] = v; }}}}));
const fold = new Function("mind", "$", `${part(/function mindFold\([\s\S]*?\n\}/)}\nmindFold();`);
for (const open of ["reason.0", "reason.1", null]) {
  fold({open}, () => ({querySelectorAll: () => rows}));
  for (const row of rows) assert.deepEqual([row["aria-expanded"], row.nextElementSibling.classList.closed], [String(row.dataset.mindRow === open), row.dataset.mindRow !== open], "one dropdown at a time, right under its own row, none when nothing is picked");
}
assert.deepEqual(facts("reason.0"), [["Value", "0.70"], ["Pushes now", "Against, 28 points"], ["Feeds", "Water"], ["Said by", "Tom"], ["When", "Before the run"]]);
assert.deepEqual(facts("reason.1"), [["Value", "0.10"], ["Pushes now", "For, 4 points"], ["Feeds", "Water"], ["Said by", "Maya"], ["Last heard", "at Mon"]]);
assert.deepEqual(facts("trust"), [["Value", "0.30"], ["They push now", "For, 4 points"], ["Feeds", "1 heard point"]]);
assert.deepEqual(facts("topic.water"), [["Pushes now", "Against, 23 points"], ["Feeds", "Stance"]]);
assert.ok(!/<input/.test(part(/<div class="pane" id="p-mind"[\s\S]*?<\/section>/)) && !/ctxSlide/.test(part(/\/\* -+ mind -+ \*\/[\s\S]*?\/\* -+ API usage/)), "the Mind map only shows values; change them on the Agents page");
const sam = {name: "Tom W", feeds: [], dots: [{id: "stance", push: 0, swing: 0}, {id: "stakes.bills", value: .8, push: -1, swing: .2}, {id: "stakes.water", value: .4, push: 0, swing: .1}]};
const stakes = (formula) => listHtml({d: {formula}}, {sim: {agent: {name: "Tom W", persona: {stakes: [{topic: "bills", text: "Three of us", side: "against"}, {topic: "bills", text: "The rates", side: null}]}}}})(sam);
assert.deepEqual(facts("stakes.bills", stakes("today")).slice(0, 5), [["In words", "Three of us"], ["Side", "against"], ["In words", "The rates"], ["Side", "mixed"], ["Weight", "0.80"]]);
assert.deepEqual(facts("stakes.water", stakes("today")).slice(0, 2), [["In words", "None given"], ["Weight", "0.40"]]);
assert.ok(/>Stakes<[\s\S]*>Stake: Bills</.test(stakes("today")) && !/Care/.test(stakes("today")), "care is the stake alone, so it is called one");
assert.ok(/>Care<[\s\S]*>Care: Bills</.test(stakes("run")) && !/Stake|In words/.test(stakes("run")), "older runs mixed values into care, so there it keeps its name");
const happenedHtml = new Function("mindHead", "esc", "sprite", "agentColor", "firstName", "dayTime", "agFold", "cardNow", `${part(/function parseGameTime\([\s\S]*?\n\}/)}\n${part(/const EVENT_ICONS = [\s\S]*?\};/)}\n${["underway", "hourMin", "eventMark", "pushSide", "pushTag", "chatMsg"].map((f) => part(new RegExp(`const ${f} = .*`))).join("\n")}\n${["spanLabel", "spanHtml", "eventLineHtml", "eventHtml", "happenedHtml"].map((f) => part(new RegExp(`function ${f}\\([\\s\\S]*?\\n\\}`))).join("\n")}\nreturn happenedHtml;`)((t, right = "") => t + right, String, String, String, (n) => n.split(" ")[0], String, (open, rows) => `<fold>${rows.join("")}</fold>`, () => new Date(2023, 1, 15, 7, 10));
const line = (text, more = {}) => ({text, tag: "", note: "", push: null, quote: "", ...more}), on = (at, kind, what, more = {}) => ({at: `February ${at}`, kind, what, who: [], push: null, steps: [], ...more});
const card = {happened: [on("14, 2023, 23:00:00", "go", "Day before"), on("15, 2023, 09:30:00", "day", "Planned", {steps: [{title: "Schedule", lines: [
    line("Sleeping", {span: ["February 15, 2023, 00:00:00", "February 15, 2023, 07:00:00"], steps: []}), line("Wash", {span: ["February 15, 2023, 07:00:00", "February 15, 2023, 08:00:00"], steps: []})]}]}), on("15, 2023, 00:00:00", "night", "Night", {push: -.2}),
  on("15, 2023, 08:00:00", "paper", "Paper", {steps: [{title: "What it changed", lines: [line("Later", {at: "February 16, 2023, 00:00:00"})]}]}),
  on("15, 2023, 08:30:00", "chat", "Chat", {who: ["Maya O"], push: 2.4, turns: [["Tom W", "Hi"], ["Maya O", "Hello"]], steps: [{title: "Beliefs", lines: [line("Rates", {tag: "more", push: -1})]}]}), on("15, 2023, 10:00:00", "chat", "Too late", {who: ["Maya O"]})]};
const nine = {step: 5, time: "February 15, 2023, 09:00:00", score: 85, before: 83}, shown = happenedHtml(card, nine);
assert.deepEqual([...shown.matchAll(/side-label">(.*?)</g)].map((m) => m[1]), ["Planned", "Night", "Paper", "Chat"], "that day's plan, then its events up to the reading");
assert.deepEqual([...shown.matchAll(/aria-current="time"><span>(.*?)<\/span><small>(.*?)</g)].map((m) => m.slice(1)), [["Wash", "07:00–08:00 · 1h 0m"]], "the block under way is marked");
assert.match(happenedHtml(card, null), /No reading yet[\s\S]*side-label">Planned</, "the plan shows before the first reading");
assert.match(shown, /Wed 15, up to 09:00/);
assert.match(shown, /83 → 85 <span class="pv-for">2 points toward for</);
assert.match(happenedHtml(card, {...nine, score: 82}), /<span class="pv-against">1 point toward against</);
assert.deepEqual([...shown.matchAll(/<b class="(pv-\w+)">(. \S+ toward \w+)</g)].map((m) => m.slice(1)), [["pv-against", "▼ &lt;1 toward against"], ["pv-for", "▲ 2 toward for"]], "only an activity that moved the stance is tagged");
assert.equal((shown.match(/class="msg (left|right)"/g) || []).length, 2, "every turn is a bubble");
assert.match(shown, /<b class="pv-against">▲ more<\/b>/, "colour is the side it pushes, the arrow is how much it counts");
assert.ok(!/Later|What it changed/.test(shown), "nothing from after the reading");
assert.equal(happenedHtml({happened: null}, nine), "", "a run without mind logs hides the section");
console.log("Mind map and what happened OK");
