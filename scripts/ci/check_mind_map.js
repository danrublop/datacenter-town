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
const changesHtml = new Function("mindHead", "esc", "sprite", "agentColor", "firstName", "agFold", `${part(/const CAUSE_ICONS = [\s\S]*?\};/)}\n${part(/const causeMark = .*/)}\n${part(/const causeSaid = .*/)}\n${["changeFold", "changeRow", "changeGroups", "changesHtml"].map((f) => part(new RegExp(`function ${f}\\([\\s\\S]*?\\n\\}`))).join("\n")}\nreturn changesHtml;`)(String, String, String, String, (n) => n.split(" ")[0], (open, rows) => `<fold>${rows.join("")}</fold>`);
const change = (belief, push, key, more = {}) => ({belief, source: "", change: "more", full: `${belief}: counts more`, trust: false, push, cause: {key, kind: "night", who: null, lead: "At night", quote: key}, ...more});
const card = {changes: {5: [change("Tiny", .2, "a"), change("Rates", -1, "a"), change("Jobs", 4, "b"), change("Noise", -2, "a"), change("Maya", 0, "c", {trust: true}), change("Old", null, "d")], 9: []}};
const shown = changesHtml(card, {step: 5, score: 85, before: 83}), places = ["“b”", ">Jobs<", "“a”", ">Noise<", ">Rates<", ">Old<", "1 small change<", ">Tiny<", ">Trust<", ">Maya<"].map((x) => shown.indexOf(x));
assert.ok(places.every((x, i) => x > (places[i - 1] ?? -1)), `biggest cause and change first, then the small ones, then trust: ${places}`);
assert.match(shown, /83 → 85 <span class="pv-for">2 points toward for</);
assert.match(changesHtml(card, {step: 5, score: 82, before: 83}), /<span class="pv-against">1 point toward against</);
assert.match(changesHtml(card, {step: 5, score: 83, before: 83}), /no change/);
assert.match(shown, /<b class="pv-against">▲ more<\/b>/, "colour is the side it pushes, the arrow is how much it counts");
assert.match(changesHtml(card, {step: 9}), /Nothing changed since the last reading\./);
assert.equal(changesHtml({changes: null}, {step: 5}), "", "a run without mind logs hides the section");
console.log("Mind map and stance changes OK");
