const assert = require("node:assert/strict");
const fs = require("node:fs");
const html = fs.readFileSync("environment/frontend_server/templates/dashboard/dashboard.html", "utf8");
const part = (re) => re.exec(html)[0];
const {mindPlaces, mindSpan, MIND_SHARE} = new Function(`${part(/const MIND_SHARE = .*/)}\n${part(/const mindSpan = .*/)}\n${part(/function mindPlaces\([\s\S]*?\n\}/)}\nreturn {mindPlaces, mindSpan, MIND_SHARE};`)();
const topics = [-1.55, -.88, .66, .06, -.27, -.06].map((push, i) => ({id: `topic.${i}`, row: 4, push, swing: Math.abs(push) / 3}));
const dots = [...topics, {id: "stance", row: 5, push: topics.reduce((n, x) => n + x.push, 0), swing: 0},
  ...Array.from({length: 30}, (_, i) => ({id: `values.${i}`, row: 0, push: i < 12 ? 0 : (i % 5 - 2) / 2, swing: i < 12 ? 0 : .02})),
  ...Array.from({length: 32}, (_, i) => ({id: `reason.${i}`, row: 3, push: (i % 9 - 4) / 6, swing: (i % 4) / 6}))];
const size = (x) => x.id === "stance" ? 15 : x.swing ? Math.max(2, 18 * Math.sqrt(x.swing)) : 3;
assert.equal(mindSpan([[1, -2, -2], [3]]), 4);
for (const [x1, H] of [[421, 420], [328, 312]]) {
  const place = () => mindPlaces(dots, size, 3, 74, x1, H), at = place(), mid = (74 + x1) / 2;
  assert.deepEqual(place(), at, "the same mind gives the same places");
  const off = (id) => at[id][0] - mid;
  assert.ok(Math.abs(off("stance") - topics.reduce((n, x) => n + off(x.id), 0)) < 1e-6, "the stance sits at the sum of its topics");
  dots.forEach((a, i) => {
    const [x, y] = at[a.id], foot = H * (1 - MIND_SHARE.slice(0, a.row).reduce((n, share) => n + share, 0)), top = foot - H * MIND_SHARE[a.row];
    assert.ok(y - size(a) >= top - 1 && y + size(a) <= foot + 1, `${a.id} stays in its row`);
    assert.ok((x - mid) * a.push >= 0, `${a.id} stays on its own side of zero`);
    for (const b of dots.slice(0, i)) assert.ok(Math.hypot(x - at[b.id][0], y - at[b.id][1]) >= size(a) + size(b), `${a.id} and ${b.id} overlap`);
  });
}
const pushes = (net) => Object.fromEntries(["water", "bills", "jobs_tax", "noise_property", "developer", "environment"].map((t, i) => [t, {reasons: net[i], heard: .1, causes: -.1}]));
const agents = [{name: "A", pushes: pushes([-.5, -1, .8, 0, .2, -.3])}, {name: "B", pushes: pushes([0, 0, 2, 0, 0, 0])}];
const bars = new Function("mind", "mindSaved", `const view = "run", esc = String, info = String, INFO = {pushes: () => ""}, tipTable = () => "", mindHead = () => "";
${part(/const MIND_TOPICS = .*/)}\n${part(/const MIND_TOPIC_NAMES = .*/)}\n${part(/const MIND_PUSHES = .*/)}\n${part(/function pushesHtml\([\s\S]*?\n\}/)}\nreturn pushesHtml();`)({d: {agents}}, () => agents[0]);
const widths = [...bars.matchAll(/--c:var\(--(up|down)\);left:([\d.]+)%;width:([\d.]+)%/g)].map(([, side, left, width]) => {
  assert.ok(Math.abs(side === "down" ? +left + +width - 50 : left - 50) < .02, "every bar starts at zero");
  return (side === "down" ? -width : +width) / 50 * 2;
});
assert.equal(widths.length, 6);
assert.ok(Math.abs(widths.reduce((n, x) => n + x, 0) + .8) < .01, "the bars add up to the agent's total push, on the biggest push of anyone");
console.log("Mind map and stance bars OK");
