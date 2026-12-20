# Memory graph, thinking in conversation, and emotion: plan

Goal: residents whose memories form a connected, growing knowledge map they choose how to use, and who have real stakes and feelings that change how well they think. The harness offers options and keeps records; the resident's own model decides (see the "model in control" principle in *Target architecture decisions.md* and this branch's mind code).

Decisions taken (Dec 19, 2026):
1. Conversation turns get the inner choice loop **only when a cue fires strongly**, not every turn.
2. The **resident's own model** names topic clusters and writes their summaries.
3. Memories are **add-only**: a reinterpretation is a new memory linked to the old one, so every change stays measurable.
4. Order: **fix the private review first** (stability results), then build this.
5. Add an **emotion layer**: personal stakes in the identity, conversation temperature scored by a separate NLP model, and arousal that reduces thinking capacity.

## What exists to build on

- `mind/desk.py`: the file-system way of thinking. A page per moment and one-line commands (`read`, `search`, `write`, `reflect`, `plan`, `talk`, `go`, `continue`), with inner steps capped at 4. Used only at desk moments.
- `mind/recall.py`: cue + recency + importance + tie-to-a-belief scoring, plus one association hop by similarity. Associations are computed at recall time, never stored.
- `mind/causal.py`: the datacenter causal graph (about a dozen nodes), linked to the memory ids it came from.
- The Generative Agents memory stream: memories with embeddings and importance; reflections store their evidence ids.
- `Weights.reactivity` (from the real respondent's neuroticism) already caps how important a memory can feel.

## Part 1: memory graph

**Nodes:** memories (events, conversation lines, thoughts, diary entries, notes), people, the resident's reasons (L3), causal-graph nodes (L4), topic clusters.

**Links, made when a memory is written,** each with a weight that changes with use:

| Link | From → to | Made by |
|---|---|---|
| similar | memory → its k nearest memories | embedding similarity at write time |
| about | memory → person | speaker / names in the text |
| bears on | memory → reason it supports or challenges | similarity to the reason, sign from the review when the resident says it |
| in | memory → topic cluster | nearest cluster centroid |
| from | reflection or summary → its sources | the resident's own writing |
| reinterprets | new memory → older memory | add-only re-remembering |

**Store:** one `graph.jsonl` (nodes and links) per resident in the mind folder, plus a vector file. Plain files, in the style of the rest of `mind/`. A real graph database only if this becomes too slow.

**Embeddings:** local `nomic-embed-text` in Ollama throughout, so runs stay offline and consistent. The sim's OpenAI embeddings stay for the old memory stream until that's migrated.

## Part 2: topic clusters

- **Online:** a new memory joins the nearest cluster if it's above a similarity threshold, otherwise it starts a new one.
- **Nightly:** clusters touched that day are merged or split by embedding. The resident writes each changed cluster's name and a two-line summary **in its own words** ("Will this mean real jobs for us?"). A summary is a new node linked to its sources.

## Part 3: cues and choices during conversation

1. Each incoming line is embedded.
2. **Spreading activation:** the best-matching nodes start active, and activation spreads one or two links outward, scaled by link weight. The score also includes recency, importance and the tie to a reason (as in `recall.py`).
3. If the top activation passes a threshold, the turn prompt gets **pointers, not contents**:
   `Comes to mind: [Will this mean real jobs for us? · 5 memories] [what Luis said Tuesday about union work]`
4. The turn becomes a short inner loop using the desk's commands plus speech: `open <pointer>`, `search <words>`, `reflect: ...`, `note: ...`, then `say: ...` or `leave`. Ignoring the cue and just answering is always allowed. Inner steps run with thinking off (as the desk's `ask_fast` does). The final line is said with thinking on.
5. Below the threshold, the turn is the normal one-shot turn.

## Part 4: memories that evolve

- Opening a memory strengthens it and the links used to reach it. Links and memories never opened fade slowly. Nothing is deleted.
- Nightly: clusters update (Part 2), reflections and notes become linked nodes, and highly activated memories get a recency refresh.
- The private review can cite memory nodes as its evidence, so a belief change points at the experiences behind it.

## Part 5: emotion

### 5a. Personal stakes in the identity

Today's stakes are topic weights ("bills 0.5"). Human stakes are concrete and personal: a house 400 m from the proposed site at Lake park; a mortgage that higher bills would strain; a child at the school the taxes might fund; a union card and two years without steady work; a well on the property. Each resident gets 2 to 4 written stakes, each linked to the reasons and causal nodes it touches. Where they come from:
- consistent with the real respondent's data (age, income band, employment, household) where Twin-2K has it;
- placed on the Stony Brook map (homes, distance to the site);
- marked GUESS where invented, as the identity files already do.

A cue that hits a stake is what can make a resident upset. A conversation about jobs is dry for Tom and personal for Luis.

### 5b. Conversation temperature (separate NLP model)

A small local classifier scores every line said in town. It is not the residents' model and is never trained with them. Per line it gives:
- **emotion labels** (anger, fear, sadness, disgust, joy, surprise, neutral) and
- **arousal** (calm to heated) and **valence** (negative to positive).

Candidates (to verify before choosing): a DistilRoBERTa model trained on Ekman emotions, a RoBERTa model trained on GoEmotions (28 labels), and the NRC Valence-Arousal-Dominance lexicon as a no-model fallback. The project venv does not have `transformers` yet. **Room temperature** = arousal of the recent lines, weighted toward the latest.

### 5c. The resident's own arousal

Computed each turn and decays back to baseline between conversations:

`arousal = baseline(reactivity) + room temperature × reactivity + stake hit × how much that stake matters + provocation aimed at them (insult, dismissal, threat to the stake)`

All the weights are uncalibrated first guesses, to be fitted (see 5f).

### 5d. What arousal does: it narrows thinking, it doesn't write lines

This is harness structure, like a body, and it decides nothing for the resident:

| Arousal | Inner steps | Thinking | Cues offered | Felt-state line in the prompt |
|---|---|---|---|---|
| calm | up to 3 | on | up to 3 pointers | none |
| stirred | up to 1 | on, shorter budget | 1–2, stake-linked first | "This is getting to you." |
| heated | 0 | off | only the stake-linked one | "You're angry; your heart is pounding." |

The resident's model still decides what to say. The felt-state line tells it how it feels in plain words, and it may still choose to stay calm. The research supports making this depend on the emotion, not just its intensity: anger tends to raise certainty and reliance on quick judgments, while anxiety tends to raise information-seeking. So "anxious" could keep `search` open while "angry" removes it. Check the sources before relying on this.

### 5e. Cooling off and regret

After a heated conversation, arousal decays. The nightly reflection sees that it was heated ("you got angry with Pat at the square") and can write about it: regret, resentment, a grudge (a trust change). That reflection is a new memory linked to the conversation. Emotion then shapes memory: heated memories get higher importance (capped by reactivity), so they come back more readily.

### 5f. Keeping it within reason

- **Triggered, not ambient:** arousal rises only from stake hits, provocation or an already-heated room, and decays.
- **Verbal only:** shouting, interrupting, walking out and holding grudges are allowed; violence is not. The town rules already frame what's acceptable.
- **Calibrated against people:** score the emotion of real council and town-hall transcripts (the *Point of Order* corpus) with the same classifier. The town's distribution of heat should look like real meetings. Most real talk is calm, with occasional spikes. Small models told they're angry tend to over-dramatize, so this check matters.
- **Logged:** each turn records its arousal, the parts that went into it, the inner-step budget, and the classifier's scores.

## Build order

| Step | Work | Check |
|---|---|---|
| 0 | Fix the private review (from the stability results) | Stability re-run: small, one-direction moves, no swings |
| 1 | Graph store + links at write time + local embeddings | Unit test; a replayed run produces a sensible graph |
| 2 | Spreading-activation recall replacing `recall.py` scoring | Recall test: given a cue, the expected memories come up |
| 3 | Cue pointers + inner loop in conversation turns | Valid-command rate on Qwen3-8B; turn time |
| 4 | Topic clusters + nightly naming by the resident | Clusters readable, stable across nights |
| 5 | Stakes in the identity files | Each stake ties to reasons and map places |
| 6 | Temperature classifier + arousal + thinking budget | Town heat vs real council transcripts |
| 7 | Multi-day run | Residents stay themselves; beliefs move little and for reasons; memories cited in reviews |

## Risks

- **Speed:** inner loops and the classifier add calls. Mitigations: cue threshold, thinking off for inner steps, and a classifier that's small and runs on CPU.
- **Small-model command following:** measured in step 3; the desk's plain-line format is the starting point.
- **More material, noisier reviews:** measured in step 7 against the step-0 stability baseline.
- **Over-dramatic residents:** step 6 calibration against real transcripts.
