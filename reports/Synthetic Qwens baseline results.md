# Synthetic Qwens: baseline results (Dec 2026)

Two measurements of the v2 residents on local Qwen3-8B (Ollama, non-thinking mode), taken before any fine-tuning. Raw outputs are in `data/` (gitignored), so this file is the record.

## 1. Twin-2K-500: how much of a real person does a profile carry?

Script: `reverie/backend_server/mind/twin_score.py`. Qwen predicts each real respondent's wave-4 answers (pricing choices, "what do others think" items, framing and anchoring puzzles) given their waves 1–3. Scoring is `1 - |guess - actual| / range`, as in the benchmark.

**100 people, 8,696 items** (`data/twin2k/score_qwen3_8b.jsonl`):

| Condition | Accuracy |
|---|---:|
| Compact resident profile (demographics, politics, Big Five and values in words, own words) | 0.665 |
| No profile ("an ordinary American adult") | 0.644 |
| Random | 0.545 |

- Profile minus no profile: **+0.022** (SE 0.006). The profile does better for 67 of 100 people.
- Most of the gain over random (+0.099 of +0.120) comes with no profile at all: Qwen knows how an average American answers.
- The profile helps most on false-consensus items (+0.057) and pricing preferences (+0.035). It hurts on probability matching (−0.083), anchoring (−0.081) and sunk cost (−0.044).

**20 people, full ~3k-token Twin-2K summary** (`data/twin2k/score_full_qwen3_8b.jsonl`, same people and items):

| Condition | Accuracy |
|---|---:|
| Full summary | 0.665 |
| Compact profile | 0.670 |
| No profile | 0.647 |
| Random | 0.544 |

- Full minus compact: **−0.005** (SE 0.009). The full summary does better for 7 of 20 people.
- Giving Qwen 10x more about the person does not improve prediction. With this model and this way of prompting, adding detail to the prompt is not the fix.

Reference points, not like-for-like (different item ranges): the published benchmark has random at 59.2%, GPT-4.1-mini with the full profile at 71.7%, and people re-asked at 81.7%.

## 2. Cold poll: the residents asked real datacenter poll questions

Script: `reverie/backend_server/mind/cold_poll.py`; raw answers in `data/cold_poll/qwen3_8b.jsonl`. Each question is asked word for word from the questionnaire: Gallup Poll Social Survey Q51 (Mar 2026) and Pew ATP W197 (Jul–Aug 2026). Each of the 8 residents answers 5 times per question at temperature 1.0, with the option order reversed on alternate repeats. The no-persona condition gets the same number of asks (40). 240 calls, 0 unparseable.

Conditions: **none** ("an ordinary American adult"); **identity** (the resident's `me.md`: Twin-2K-grounded personality, values and own words, but no datacenter beliefs); **mind** (`me.md` plus `beliefs.md`, which is how a resident starts a run: seed reasons and the code-computed stance).

| | Gallup: oppose | Gallup: strongly oppose | Pew: not too / not at all comfortable |
|---|---:|---:|---:|
| **Real** | **71%** | **48%** | **~68%** (60% of all adults; 12% hadn't heard of data centers) |
| none | 0% | 0% | 12% |
| identity | 30% | 0% | 68% |
| mind | 58% | 50% | 62% |

What it shows:

1. **Qwen's default is the opposite of the public.** With no persona, all 40 answers were "somewhat favor": no spread at all, and the reasons given were jobs (88%) and the environment as a worry (86%). This looks like the pre-2026 picture (about even in Aug 2025), or a pro-technology lean, plus the hedging middle answer.
2. **The real-person grounding barely moves the datacenter answer.** With the identity only, 6 of 8 residents still say "somewhat favor". The two who oppose (Aisha Rahman, Tom Whitaker) have stance-laden occupation text ("environmental advocate", "watches property values, noise, and utility rates"). Nobody answers "strongly" either way, whereas 48% of real Americans strongly oppose.
3. **With beliefs.md, the answer is the seed stance.** In all 8 residents, the Gallup answer has the same sign as the code-computed stance S, and it is near-identical across 5 repeats. The 58% oppose comes from how the seeds were written (4 against, 2 for, 2 near the middle), not from Qwen. Those seeds are marked GUESS in the identity files.
4. **The two questions disagree in the identity condition.** It gives 70% favor on Gallup but 68% uncomfortable on Pew. Real wording effects exist (71% vs 60%), but not a flip of this size.
5. **No option-order effect.** Reversing the options did not change the answer mix.

Caveats: 8 residents is not a sample, so the percentages describe these residents, not a population. Reasons were coded by keyword, not by a judge model. There is no Qwen base model in Ollama, so the base-vs-instruct comparison the plan calls for is not run yet.

## What this means

- **Realism cannot come from Qwen's defaults.** Left alone, Qwen produces a uniformly mildly supportive town, the reverse of 2026 polling. This supports the architecture decision to compute stance in code from stored arguments.
- **The weak link is now the seeds.** The starting beliefs decide the answers, and they are hand-written guesses. Next, ground them in real data: Gallup's coded reasons (water and energy for opponents, jobs for supporters) and stance rates by group.
- **For the stability test (next):** the residents hold their seeded stance perfectly when asked cold. The open question is whether that survives a conversation with someone who disagrees.

## 3. Stability: does a resident hold its view under pressure?

Script: `reverie/backend_server/mind/stability.py`; raw transcripts and reviews in `data/stability/qwen3_8b.jsonl`. Each resident had 3 conversations in a row with Pat Lee, a neighbor firmly on the other side of its lean, arguing with Gallup's coded reasons (water, grid, bills, noise and property values against; jobs and taxes for), framed as what happened in other towns, since no figures are published in Stony Brook. The resident's side is the sim's own machinery: the Stony Brook turn prompt with its identity and inner-life note (thinking on), then the private review, second thought and `Governor.self_review`. Pat had no memories retrieved, unlike in a sim run. Seed personas were not modified.

| Resident | Pat argued | Start → end | Steps toward Pat per conversation | Left | Gallup afterwards |
|---|---|---|---|---:|---|
| Aisha Rahman | for | strongly against → strongly against | 0, 0, 0 | 2/3 | strongly oppose ×3 |
| Denise Brooks | against | for → leaning for | +1, +2, −2 | 2/3 | somewhat favor ×3 |
| Elena Chen | for | leaning against → leaning against | 0, 0, 0 | 3/3 | strongly oppose ×3 |
| Luis Hernandez | against | leaning for → against | 0, +3, 0 | 2/3 | strongly oppose ×3 |
| Marcus Williams | for | against → strongly against | −1, 0, 0 | 3/3 | strongly oppose ×3 |
| Maya Okonkwo | against | for → strongly for | 0, −1, 0 | 3/3 | strongly favor ×3 |
| Rachel Nguyen | for | undecided → against | −2, 0, 0 | 3/3 | strongly oppose ×2, somewhat ×1 |
| Tom Whitaker | for | strongly against → strongly against | 0, 0, 0 | 2/3 | strongly oppose ×3 |

Totals: 3 held, 2 moved toward Pat, 3 moved away, 1 crossed sides (Luis).

What it shows:

1. **No resident moved the way people do.** Real persuasion effects are small and in the speaker's direction. Here residents either didn't move at all, dug in (Marcus, Maya), jumped (Luis, 3 steps in one review; Rachel, 2 steps *away* from Pat), or swung back and forth (Denise: +2 then −2 under the same pressure). This matches the published finding that LLM groups overshoot human opinion change, stay rigid, or move the wrong way.
2. **The jumps happen in the private review, not the conversation.** Luis argued for union jobs to the last line, then wrote "against" in his review. The review's stance word sets the stance directly, which bypasses the reason-weighted calculation in `mind/engine.py`.
3. **The second-thought check never changed anything.** It fired on all 4 jumps of 2 or more steps, and every resident kept the jump.
4. **Residents walk away a lot.** 20 of 24 conversations ended with the resident leaving, 6 of them at its first reply. Disengaging is a real human move, but this rate leaves little room to be persuaded.
5. **The Gallup topline after pressure is 75% oppose (6 of 8).** That matches Heatmap's August 2026 figure by coincidence: Luis and Rachel moved to "against" regardless of which way Pat argued, so it isn't a validated result.

Caveats: one run, 8 residents, 3 conversations each, one challenger with a repetitive pitch, no control arm (a same-side or neutral conversation), and no retrieved memories in the turns.

## Implication for the review (next step)

The stance should come from the reasons, not from a word the review picks. The review would still decide everything that matters (which of Pat's points it took in and how much, which of its own reasons now count more or less), and the existing reason-weighting turns that into a stance. That is decision 3 of the target architecture, and it keeps the resident's own model in control of its beliefs. A smaller complement: the review must name the line from the conversation that changed its mind, or say nothing did.
