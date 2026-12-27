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
  ["Topics", "Reasons", "Heard", "Effects", "Care", "Weights", "Weights", "Traits"], "every part is listed under its kind");
const mindShown = new Function("mind", `${part(/function mindShown\([\s\S]*?\n\}/)}\nreturn mindShown;`);
const parts = {dots: [["stance", 0], ["reason.0", 1], ["trust", 0], ["effect.noise", 0]].map(([id, swing]) => ({id, swing})), peaks: [{id: "trust", swing: 1}], feeds: [["reason.0", "stance"], ["effect.noise", "stance"]]};
for (const [open, ids] of [[null, ["stance", "reason.0", "trust"]], ["effect.noise", ["stance", "reason.0", "trust", "effect.noise"]]]) {
  const shown = mindShown({open})(parts);
  assert.deepEqual(shown.dots.map((x) => x.id), ids, "a part shows if it moves the score at any time in the run, or is open");
  assert.equal(shown.feeds.length, ids.length - 2, "no line goes to a hidden part");
}
const pushes = (net) => Object.fromEntries(["water", "bills", "jobs_tax", "noise_property", "developer", "environment"].map((t, i) => [t, {reasons: net[i], heard: .1, causes: -.1}]));
const agents = [{name: "A", pushes: pushes([-.5, -1, .8, 0, .2, -.3])}, {name: "B", pushes: pushes([0, 0, 2, 0, 0, 0])}];
const bars = new Function("mindThen", "openAgent", `const view = "run", esc = String, info = String, INFO = {pushes: () => ""}, tipTable = () => "", mindHead = () => "", stanceTrackHtml = (mark) => mark;
${part(/const MIND_TOPICS = .*/)}\n${part(/const MIND_TOPIC_NAMES = .*/)}\n${part(/const MIND_PUSHES = .*/)}\n${part(/function pushesHtml\([\s\S]*?\n\}/)}\nreturn pushesHtml();`)(() => ({agents, top: 4}), "A");
const widths = [...bars.matchAll(/--c:var\(--(up|down)\);left:([\d.]+)%;width:([\d.]+)%/g)].map(([, side, left, width]) => {
  assert.ok(Math.abs(side === "down" ? +left + +width - 50 : left - 50) < .02, "every bar starts at zero");
  return (side === "down" ? -width : +width) / 50 * 4;
});
assert.equal(widths.length, 6);
assert.ok(Math.abs(widths.reduce((n, x) => n + x, 0) + .8) < .01, "the bars add up to the agent's total push, on the whole run's biggest push");
console.log("Mind map and stance bars OK");
