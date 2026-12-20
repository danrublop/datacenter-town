# Memory architectures for simulated humans: outside research and a check of our design

Date: Dec 19, 2026. Scope: Parts 1–4 of *reports/Memory graph and emotion plan.md* (memory graph, topic clusters, cues in conversation, evolving memories), checked against the code in `reverie/backend_server/mind/graph.py`, `recall.py` and `turn.py`. Part 5 (emotion) appears only where it touches memory. No local LLM or embedding calls were run.

**Source marks.** **[F]** = fetched and read (abstract, HTML or PDF text). **[S]** = search-result snippet only, not read. Where I read only an abstract, I say so. Numbers come from the source as I read it. I didn't re-derive them.

---

## 0. Summary

1. **Our design is close to the 2025–26 front line.** The nearest published system is SYNAPSE (ACL Findings 2026): episodic and semantic nodes, spreading activation seeded by vector and lexical search, plus an ACT-R fan effect. A-MEM is next (links made at write time, notes that evolve), then HippoRAG 2 (graph propagation on top of dense retrieval). Nobody has published our particular combination for *persona and social-simulation* agents: a per-resident graph, pointers instead of contents, the resident choosing what to open, and add-only reinterpretation. The persona-memory work that does exist (ID-RAG, ScioMind, MicroVerse) concentrates on keeping identity separate and stable.
2. **Graphs help a little, and only on top of strong flat retrieval.** Across LoCoMo, LongMemEval, MemoryAgentBench and the HippoRAG 2 suite, graph memory gains a few points over good dense or BM25 retrieval, and often loses on some question types. Several well-known graph systems (GraphRAG, LightRAG, Mem0, Zep, Cognee) fall *below* BM25 on MemoryAgentBench. Our recall keeps direct cosine similarity as a floor (`max(direct, act)`), which is the right shape.
3. **Raw memories beat rewritten ones.** LoCoMo, LongMemEval and two 2026 papers on memory consolidation all find that summaries or LLM-rewritten memories lose information or grow faulty, while raw episodes stay competitive. Our add-only rule, and our use of summaries as *labels and pointers* rather than replacements, are both supported.
4. **Three parts of our spreading activation don't match the evidence and probably distort recall:** (a) no fan normalization, (b) cluster centroids (and reason and stake nodes) compete for the 3 seed slots, (c) activation takes the max over paths instead of summing. All three are cheap to fix.
5. **Two of our memory dynamics barely act at the sim's timescale.** Link learning starts at or near the ceiling (most links are born at weight 1.0). Link fade is 2% a night (0.98^10 ≈ 0.82 after 10 nights). Meanwhile node recency in `recall.py` halves every 24 game hours, about 6 times faster than Park et al. and much steeper than ACT-R's power law. One ACT-R base-level term per memory would replace all three.
6. **We use nomic-embed-text without the task prefixes the model card requires.** Every similarity threshold (0.55, 0.7, 0.72, 0.8, 0.85) was read off unprefixed vectors.
7. **For an 8B model choosing its own retrieval, the evidence says the harness should decide *when*, and the model only *what*.** That is what we do: the cue threshold triggers the loop, and the resident picks among pointers. Plain-line commands are the right format for small models. Expect early stopping and under-use, and log them.

The ranked recommendations are in §5.

---

## 1. Closest prior work

### 1.1 Generative Agents (Park et al., 2023), our parent architecture [F]
Source: [arxiv.org/html/2304.03442v2](https://arxiv.org/html/2304.03442v2) [F]
- **Retrieval:** score = recency + importance + relevance, each min-max normalized, all weights 1. Recency is exponential decay over *game hours since the memory was last retrieved*, with factor **0.995 per hour** (half-life ≈ 138 h ≈ 5.8 days). Importance is a 1–10 LLM rating. Relevance is cosine similarity.
- **Reflection:** fires when the summed importance of recent events passes **150** (about 2–3 times a day). It works from the 100 latest records, generates 3 questions, and cites evidence memories.
- **Ablation (TrueSkill μ):** full 29.89 > no reflection 26.88 > no reflection or planning 25.64 > human crowdworkers 22.95 > no memory 21.21. Reflection carried real weight in believability.
- **Memory failure modes:** retrieval failures (an agent remembered the election but not the party), embellishment ("he's going to make an announcement tomorrow"), world knowledge leaking in (Adam Smith), and an overly formal style.
- **Relevance to us:** our `recall.py` keeps this scoring, but with a 24 h half-life (§3.1). Reflection is supported, and our nightly naming of clusters is a form of it.

### 1.2 A-MEM: agentic, Zettelkasten-style memory (Xu et al., NeurIPS 2025) [F]
Source: [arxiv.org/html/2502.12110v9](https://arxiv.org/html/2502.12110v9) [F]
- **Mechanism:** each memory becomes a note (content, timestamp, LLM keywords, tags, context and an embedding). At write time, the top-k nearest notes go to an LLM, which decides which links to make (**link generation**) and may rewrite the neighbours' context and tags (**memory evolution**).
- **Ablation (GPT-4o-mini, multi-hop F1):** full 45.85, without evolution 31.24, without both 24.55. The authors call link generation "the critical foundation".
- **Small models:** it beats the baselines with Qwen2.5-1.5B/3B and Llama-3.2-1B/3B (average F1, e.g. 17.44 vs 6.88 for Llama-3.2-3B), so LLM-built links do not need a large model.
- **Caveat:** in the Mem0 team's re-run, A-Mem scored much lower (48.38 J overall; [Mem0 paper](https://arxiv.org/html/2504.19413v1) [F]). Cross-paper numbers on LoCoMo don't agree well (see §2.5).
- **Relevance to us:** our links are made at write time by similarity, a name match or sources. That resembles A-MEM's candidate step without the LLM's yes/no. A-MEM's "evolution" *rewrites* old notes, which our add-only rule forbids. The consolidation literature in §2.3 sides with us.

### 1.3 MemGPT / Letta (Packer et al., 2023) [F]
Source: [arxiv.org/pdf/2310.08560](https://arxiv.org/pdf/2310.08560) [F, PDF text extracted locally]
- **Mechanism:** an OS-style hierarchy (main context vs recall and archival storage). The model pages data in and out with function calls. A memory-pressure warning arrives at 70% of the context, and old messages are evicted with a recursive summary.
- **Results (DMR accuracy):** GPT-3.5 Turbo 38.7% → **66.9%** with MemGPT; GPT-4 32.1% → **92.5%**; GPT-4 Turbo 35.3% → 93.4%.
- **Key line for us:** "MemGPT has significantly degraded performance using GPT-3.5, due to its limited function calling capabilities." The authors also observe that MemGPT "will often stop paging through retriever results before exhausting the retriever database." Self-directed retrieval depends on the model's tool use, and models stop early.
- **Letta's later "filesystem" result:** a plain agent with file tools scored 74.0% on LoCoMo with GPT-4o-mini, against 68.5% for Mem0's graph variant ([Letta blog](https://www.letta.com/blog/benchmarking-ai-agent-memory) [S]: the page returned 403 to me). Agent-controlled retrieval can match specialized memory *with a capable model*.

### 1.4 HippoRAG 2 (Gutiérrez et al., ICML 2025): personalized PageRank [F]
Source: [arxiv.org/html/2502.14802](https://arxiv.org/html/2502.14802) [F]
- **Graph:** OpenIE triples give phrase nodes; synonym edges join phrases above **0.8** similarity; passage nodes link to their phrases.
- **Retrieval:** the query is matched to triples, and an LLM filters them ("recognition memory"). PPR is seeded by the phrase nodes *and* by all passage nodes, weighted by their dense similarity × 0.05. **Damping 0.5.**
- **Results (F1, Llama-3.3-70B reader):** average 59.8 vs 57.0 for NV-Embed-v2 dense retrieval. The gain is large on 2Wiki (+9.5) and small elsewhere. GraphRAG (49.6), RAPTOR (48.8), LightRAG (6.6) and the original HippoRAG (53.1) all fall **below** plain dense retrieval. The paper states that earlier structure-augmented methods "underperform against the strongest embedding-based RAG methods."
- **Ablation:** dropping passage nodes (the dense signal inside the graph) lowers Recall@5 from 87.1 to 81.0.
- **Relevance to us:** propagation is a mild gain over dense retrieval, not a replacement for it. HippoRAG 2 degree-normalizes (PageRank divides by out-degree) and *sums* over paths. Our `activate` does neither (§3.2).

### 1.5 Zep / Graphiti (Rasmussen et al., 2025): temporal knowledge graph [F]
Source: [arxiv.org/html/2501.13956](https://arxiv.org/html/2501.13956) [F]
- **Mechanism:** three tiers (episodes, entities and facts, communities). Every fact edge is bi-temporal: valid and invalid times, plus created and expired times. When a new fact contradicts an old one, the old edge is **invalidated, not deleted**. Communities come from label propagation, chosen because it extends incrementally, but the authors note that "periodic full refreshes are still needed" because incremental communities drift from a full run. Search combines cosine, BM25 and BFS, followed by RRF, MMR, episode-mention or node-distance reranking.
- **LongMemEval:** gpt-4o 60.2% (full context, 115k tokens) → 71.2% (Zep, 1.6k tokens). By question type, Zep was **worse** on single-session-assistant (94.6 → 80.4 with gpt-4o) and, with gpt-4o-mini, on knowledge-update (76.9 → 74.4). The authors blame weaker models' trouble with temporal data.
- **Relevance to us:** (a) invalidate-without-deleting is our add-only "reinterprets" link under another name. Zep also *ranks the newest valid fact first*, which we don't yet do (§5). (b) Its note that incremental clusters drift from a full re-cluster applies to our online-plus-nightly clustering. (c) Lexical search (BM25) sits alongside vectors.

### 1.6 Mem0 (Chhikara et al., 2025) [F]
Source: [arxiv.org/html/2504.19413v1](https://arxiv.org/html/2504.19413v1) [F]
- **Mechanism:** an LLM extracts salient facts, then decides ADD, UPDATE, DELETE or NOOP against similar ones. The graph variant Mem0g adds entity and relation triples.
- **LoCoMo (J score):** Mem0 66.88, Mem0g 68.44, Zep 65.99, OpenAI memory 52.90, best RAG 60.97, **full context 72.90** (26k tokens, 17 s at p95).
- **Graph vs flat in the same system:** Mem0g helps open-domain (+2.8) and temporal (+2.6) questions and **hurts multi-hop (−4.0) and single-hop (−1.4)**, at twice the tokens.
- Later "April 2026" Mem0 numbers (91.6 on LoCoMo) come from the vendor's PyPI page, not the paper ([pypi](https://pypi.org/project/mem0ai/2.0.0/) [S]).
- **Relevance to us:** Mem0's UPDATE and DELETE are what we reject. Memory-R1 shows that an *untrained* model doing those operations turns "adopted a second dog" into DELETE+ADD and loses the first dog ([arxiv 2508.19828](https://arxiv.org/html/2508.19828v4) [S]).

### 1.7 SYNAPSE (2026): spreading activation, our closest relative [F]
Source: [arxiv.org/html/2601.02744](https://arxiv.org/html/2601.02744) [F]
- **Mechanism:** episodic and semantic nodes; temporal edges with weight e^(−0.01·|Δτ|) and semantic edges with weight = cosine. Seeds come from the **union of BM25 and dense** top-k. Propagation follows u_i ← (1−δ)a_i + Σ_j S·w_ji·a_j / **fan(j)**, with S = 0.8, δ = 0.5 and T = 3 iterations, then lateral inhibition among the top 7 and a sigmoid. The final score is 0.5·cosine + 0.3·activation + 0.2·PageRank, and a "feeling of knowing" gate rejects queries whose top activation is under 0.12.
- **LoCoMo F1 (GPT-4o-mini):** SYNAPSE 40.5, Zep 39.7, MemoryOS 38.0, A-Mem 33.3, MemGPT 28.0.
- **Ablations (average F1):** full 40.5; **no fan effect 36.1**; no graph structure 32.9; no node decay 30.7; no activation dynamics 30.5; vectors only 25.2; no lateral inhibition 39.4; no gate 40.3.
- **Relevance to us:** this is the best single piece of evidence that (a) spreading activation on top of vectors helps, and (b) **fan normalization matters**. The ablation is the authors' own, the code was "promised on acceptance", and nobody has replicated it.

### 1.8 Other close systems
- **HeLa-Mem (ACL 2026):** Hebbian edge strengthening on co-activation, spreading-activation retrieval, and "Hebbian distillation" of hubs into facts. It reports gains on LoCoMo and LongMemEval-S ([arxiv 2604.16839](https://arxiv.org/pdf/2604.16839) [S]; I did not get its numbers). It resembles our use-strengthening.
- **Lyfe Agents (2023):** working, recent and long-term memory tiers; long-term memories are clustered by cosine similarity and each cluster is summarized by an LLM; near-duplicates above a threshold θ are *deleted* ("Summarize-and-Forget"). The ablation removes the tiers, forgetting and summarization together, so no single part is isolated ([arxiv.org/html/2310.02172v1](https://arxiv.org/html/2310.02172v1) [F]). It is the closest precedent for our "cluster, then the agent summarizes" step.
- **MemoryBank (2023):** Ebbinghaus-style exponential retention R = e^(−t/S); recalling a memory raises its strength S and resets t ([arxiv 2305.10250](https://arxiv.org/abs/2305.10250v3) [S]).
- **MemCog (2026):** argues that "memory-as-tool" fails through *passive invocation* and *reasoning–retrieval decoupling*, and proposes agents that proactively explore memory from the conversation context. It claims 92.98 on LoCoMo and 95.8 on LongMemEval ([arxiv 2605.28046](https://arxiv.org/abs/2605.28046) [F, abstract only]).
- **Threader (2026):** argues that heavy rewriting at construction time is lossy in long, dense conversations, and keeps raw turns grouped into topic segments with multi-view access ([arxiv 2609.33226](https://arxiv.org/abs/2609.33226) [F, abstract only, no numbers]).

### 1.9 Cognitive architectures
- **ACT-R.** Activation A_i = B_i + Σ_j W_j·S_ji. The base level is **B_i = ln Σ_k t_k^(−d)**, summed over every past use of the chunk, with **d usually 0.5**. Attention W_j = W/n is shared among the n cue sources. Associative strength is **S_ji = S − ln(fan_j)**, with S usually set to 2 ([Brasoveanu, ACT-R subsymbolic notes](https://abrsvn.github.io/files/ACT-R_subsymbolic_3.pdf) [F]). "High fan results in weak associative activation that slows memory retrieval" ([Schneider & Anderson 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3259266) [F]). Recall probability is logistic in A − τ, and latency is F·e^(−A) ([Understanding ACT-R, arXiv 1306.0125](https://ar5iv.labs.arxiv.org/html/1306.0125) [F]). ACT-R has "no explicit forgetting mechanisms for DM, although DM chunks with sufficiently low base-level activation will never be retrieved" ([Laird, ACT-R vs Soar, arXiv 2201.09305](https://arxiv.org/pdf/2201.09305) [F]). Our add-only, nothing-deleted rule matches that.
- **Why a power law:** Anderson & Schooler (1991) found that the odds an item is needed again fall as a power function of time since last use, in newspaper headlines, child-directed speech and email ([Psych. Science](https://www.psychologicalscience.org/journals/psychological-science/j.1467-9280.1991.tb00174.x/) [S]). Human forgetting curves are usually fit better by a power function than by an exponential ([Wixted & Ebbesen 1991/1997](https://link.springer.com/article/10.3758/BF03211316) [S]; [Rubin & Wenzel 1996](https://cenl.ucsd.edu/Jclub/Rubin_Wenzel_1996.pdf) [S]). The exact form is still debated ([PB&R 2024](https://link.springer.com/content/pdf/10.3758/s13423-024-02514-3.pdf) [S]).
- **Soar.** It keeps separate *semantic* memory (base-level activation, spreading) and *episodic* memory (automatic snapshots). Episodic retrieval returns the most recent best match, and the agent can step to the **next or previous episode** to rebuild an extended experience ([arXiv 2201.09305](https://arxiv.org/pdf/2201.09305) [F]). Our graph has no temporal next/previous links.

### 1.10 Persona and social-simulation memory, 2025–26
- **ID-RAG (2025).** Identity sits in its own small knowledge graph (the "Chronicle", about 17 nodes) and is retrieved into every decision. Setting: Concordia mayoral election with 5 agents, run on GPT-4o, GPT-4o-mini and Qwen2.5-7B. Baseline generative agents' identity recall *declined* over the run ("identity drift"). ID-RAG raised recall at step 7 (GPT-4o-mini: 0.51 → 0.58 and 0.52 → 0.60) and cut convergence time by 19–58%. Qwen2.5-7B was unstable (repetitive loops), so its results are weak ([arxiv.org/html/2509.25299v1](https://arxiv.org/html/2509.25299v1) [F]).
- **Chuang et al. (NAACL Findings 2024), opinion dynamics with LLM agents.** They compared cumulative memory (append) with reflective memory (a rolling summary). Both converge toward the scientifically accurate view unless confirmation bias is prompted in. Reflective memory gave somewhat higher opinion diversity (e.g. 0.75 vs 0.60), but the authors did not test that difference. Their key lesson for us: **LLM agents drift toward consensus by default**, and memory design alone did not stop it ([arxiv.org/html/2311.09618v4](https://arxiv.org/html/2311.09618v4) [F]).
- **AI YOU Town (2026):** periodically refreshing a persona "memory anchor" reduced trait drift in 3 of 4 models over 100 adversarial turns ([arxiv 2607.10539](https://arxiv.org/pdf/2607.10539) [S]). **MicroVerse (2026):** an instrument that measures self-authored identity drift ([arxiv 2608.15844](https://arxiv.org/pdf/2608.15844) [S]). **ScioMind (2026):** episodic, semantic (stance plus importance) and reflection stores, with belief anchors updated by EMA, retrieval or both ([arxiv 2605.13725](https://arxiv.org/pdf/2605.13725) [S]). **Value drift (AIES):** about half of the failures to hold assigned values happened within the first two conversations ([AAAI AIES](https://ojs.aaai.org/index.php/AIES/article/download/43141/50701/47247) [S]).
- **PersonaMem (COLM 2025):** frontier LLMs struggle to track how a user's profile changes over time ([arxiv 2504.14225](https://arxiv.org/abs/2504.14225) [S]).
- **Surveys:** *Memory in the Age of AI Agents* ([arxiv 2512.13564](https://arxiv.org/abs/2512.13564v2) [S]) and *Rethinking Memory in LLM-based Agents* ([arxiv 2505.00675](https://arxiv.org/pdf/2505.00675) [S]).
- **Gap:** I found no published evaluation of memory *graphs* in social simulations of opinion change, beyond ID-RAG's identity graph. Evidence that our graph makes residents more realistic will have to come from our own step-7 runs.

---

## 2. What evaluations show helps long-horizon memory

### 2.1 Graph vs flat retrieval: small, conditional gains
| Evidence | Graph vs flat |
|---|---|
| HippoRAG 2 [F] | +2.8 F1 average over NV-Embed-v2; most other graph RAG methods fall *below* dense |
| Mem0g vs Mem0 [F] | +1.6 J overall; −4.0 on multi-hop, +2.6 on temporal; 2× tokens |
| MemoryAgentBench [F] ([arxiv.org/html/2507.05257v3](https://arxiv.org/html/2507.05257v3)) | accurate retrieval: HippoRAG-v2 65.1 vs BM25 60.5; overall HippoRAG-v2 41.6 ≈ BM25 41.5; GraphRAG 23.4, Zep 24.0, Mem0 21.1, Cognee 20.6 |
| SYNAPSE ablation [F] | removing the graph: 40.5 → 32.9 F1 (authors' own ablation) |
| Zep on LongMemEval [F] | big gains over *full context*, but worse on 2 of 6 question types |

**Reading:** a graph helps when it *adds* associative paths to a strong flat retriever (dense plus lexical), and it hurts when it replaces one or adds LLM-made noise. **BM25 is a strong, often underrated baseline** (MemoryAgentBench).

### 2.2 Agent-controlled vs automatic retrieval
- **For:** MemGPT with GPT-4 (92.5% DMR) and Letta's filesystem agent (74% LoCoMo [S]) show that strong models can steer their own retrieval well.
- **Against, for weak models:** MemGPT with GPT-3.5 was "significantly degraded … due to its limited function calling" [F], and agents "often stop paging" early [F]. LLMs are poor judges of when they need retrieval and tend to be overconfident ([arxiv 2402.11457](https://arxiv.org/html/2402.11457v2) [S]; [SeaKR](https://arxiv.org/html/2406.19215v1) [S]). A benchmark of 35 adaptive-retrieval methods found that simple uncertainty signals match complex pipelines ([arxiv 2501.12835](https://arxiv.org/html/2501.12835v1) [S]). MemCog names "passive invocation" as the failure of memory-as-tool [F, abstract only].
- **Automatic retrieval matched agentic retrieval on DMR:** Zep 94.8% vs MemGPT 93.4% (gpt-4-turbo) [F].
- **Reading:** let the harness decide *when* memory is offered (a cue threshold, i.e. an uncertainty or salience signal), and let the model choose *which* item and whether to look. That is our design. Fully self-initiated `search` is the least reliable part at 8B.

### 2.3 Consolidation and summaries: useful as labels, harmful as replacements
- **LoCoMo RAG:** retrieval over *observations* (short extracted assertions) reached 41.4 F1, raw dialog 34.8, *session summaries* 32.5, even though summaries had the best recall@10 (90.7) ([arxiv.org/html/2402.17753](https://arxiv.org/html/2402.17753) [F]).
- **LongMemEval:** replacing sessions or rounds with summaries or facts **hurt** QA through information loss, except on multi-session reasoning. Using extracted facts as *extra index keys* gave +9.4% recall@k and +5.4% accuracy; summaries or keyphrases as keys did **not** help. Time-aware query expansion added +6.8–11.3% recall on temporal questions, but Llama-3.1-8B "often hallucinated or missed temporal cues" when extracting time ranges ([arxiv.org/html/2410.10813v2](https://arxiv.org/html/2410.10813v2) [F]).
- **"Useful Memories Become Faulty When Continuously Updated by LLMs" (2026):** memory utility rises, then falls, sometimes *below no memory*. An episodic-only control stays competitive, and agents that kept raw episodes by default doubled the accuracy of agents forced to consolidate. The authors recommend treating raw episodes as primary evidence and consolidating deliberately ([arxiv 2605.12978](https://arxiv.org/abs/2605.12978) [F, abstract]).
- **"Memory Is a Derivation" (2026):** drift grows over repeated rewrite rounds, and a *distorted* memory raises downstream failure far more than a *missing* one (+83–93 points) ([arxiv 2609.36130](https://arxiv.org/pdf/2609.36130) [S]).
- **"Manufactured Confidence" (2026):** fact-extraction consolidation turns hedged hearsay into confident records, and agents obey confident phrasing whatever the source. A passive "unverified" tag was ignored. The fix that worked was keeping tentative wording in the store, and adding one redundant source restored correct decisions ([arxiv 2606.29279](https://arxiv.org/abs/2606.29279) [F, abstract]).
- **Generative Agents:** reflection improved believability (29.89 vs 26.88) [F]. Abstraction helps *behaviour* even when it hurts factual QA.

### 2.4 Forgetting
- MemoryAgentBench: nearly every method fails selective forgetting and conflict resolution. On multi-hop FactConsolidation no method exceeds 7%, and only long-context models do well on single-hop (GPT-4o 60%) [F].
- Forgetting in agent systems is usually motivated by storage and noise (FadeMem reports a 45% storage reduction, [arxiv 2601.18642](https://arxiv.org/pdf/2601.18642v2) [S]; Lyfe's near-duplicate deletion [F]), not by accuracy. At our scale (hundreds of memories per resident over days), deletion buys nothing; **ranking-based forgetting**, as in ACT-R, is enough.

### 2.5 Caution about the benchmarks
LoCoMo numbers swing widely between papers for the same system. A-Mem scores 48 J in Mem0's paper, and "full context" is 72.9 J in Mem0's paper but 25.6 F1 in SYNAPSE's (different metrics and setups). Letta could not reproduce Mem0's setup [S]. LoCoMo conversations average about 9K tokens and 300 turns ([arxiv 2402.17753](https://arxiv.org/abs/2402.17753) [F]), and per one critic LoCoMo doesn't score knowledge updates [S]. **None of these benchmarks measures what we care about** (stable, realistic opinions in simulated people), so treat them as evidence about the *mechanisms*, not as targets.

---

## 3. Our parameter choices vs the literature

### 3.1 Decay, strengthening and recency
| Ours | Literature | Assessment |
|---|---|---|
| Node recency: half-life 24 game hours, clock reset by the last open (`recall.py`) | Park: 0.995/h, half-life ≈ 138 h [F]. ACT-R: power law t^(−0.5), summed over all uses [F] | **Too steep for a multi-day sim.** Relative to a 1-day-old memory, a 7-day-old one gets 1/64 the recency weight with ours, 1/2.3 with Park's, and 1/2.6 (√7) with ACT-R's power law. After about 3 days, recency drops out and only the cue and importance terms matter. Resetting the clock on each open also discards frequency (ACT-R *adds* a use rather than resetting). |
| Use bonus: +0.05 importance per open, capped | ACT-R: frequency enters through Σ t_k^(−d) | Ad hoc but harmless. The base-level term covers it. |
| Link learning: w += 0.2·(1 − w) on the links of the path to an opened memory | Hebbian strengthening (HeLa-Mem [S]); ACT-R associative learning | **Nearly inert.** `about`, `from` and `in` links are born at 1.0, and `similar` links at ≥ 0.8. |
| Link fade: 2%/night on unused links, floor 0.05 | ACT-R decays chunks (power law), not links; MemoryBank resets on recall | **Nearly inert at sim timescales:** 0.98^10 = 0.82 after 10 nights. Exponential where human data favour a power law. |
| Nothing deleted | ACT-R: no explicit deletion; low activation means never retrieved [F] | **Supported.** |

**Recommendation:** one ACT-R base-level term per memory node, B = ln Σ_k (t_now − t_k)^(−0.5), over its creation and each deliberate open (in game hours, with a floor so t ≥ 1 h). Use it, rescaled, as the `recent` term. It replaces the 24 h half-life, the reset on open and `USE_BONUS`. Keep link learning and fade only if step-7 data show they matter; otherwise lower the starting weights so learning has room to act, or drop them. ACT-R's d = 0.5 comes from lab-scale studies; *calibrate d against how long residents should remember things in sim time* (Anderson & Schooler's need-odds argument says to match the environment's statistics) [S].

### 3.2 Spreading activation
| Ours (`graph.activate`) | Literature | Assessment |
|---|---|---|
| 3 seeds = top-3 by cosine over **every node with a vector** | SYNAPSE seeds on BM25 ∪ dense over memory nodes [F]; HippoRAG 2 seeds on phrases plus passages [F] | **Probably a bug in effect.** Cluster centroids are closer to their members than the members are to each other (the code's own comment), so a centroid will often take a seed slot. It then spreads the *same* activation to every member, and this also inflates the top activation that `CUE_AT` tests. Reason and stake nodes can take seed slots too. |
| No fan normalization | ACT-R: S − ln(fan) [F]; SYNAPSE: ÷ fan(j), whose removal costs −4.4 F1 [F]; PageRank divides by out-degree [F] | **Change.** Person and cluster hubs (every memory "about Maya") flood the graph without it. |
| Activation is the **max** over paths | ACT-R sums Σ_j W_j·S_ji over sources [F]; PPR sums | **Change to a capped sum.** Convergence (a memory linked to *two* cued things) is the associative signal a graph adds over plain cosine. Max throws it away. |
| 0.5 per hop, 2 hops | HippoRAG 2 damping 0.5 [F]; SYNAPSE S = 0.8, δ = 0.5, T = 3 [F] | **Keep.** In range. |
| `CUE_AT` 0.72 on the top activation | SYNAPSE's "feeling of knowing" gate (0.12 on its scale) [F]; adaptive retrieval via uncertainty [S] | **Keep the idea.** Refit after the prefix fix and after centroids stop being seeds. |
| No temporal links | Soar next/previous episodes [F]; SYNAPSE temporal edges [F]; Zep bi-temporal [F]; LongMemEval time-aware expansion [F] | **Add** `next` links between consecutive memories of the same conversation or day: one link per memory, no LLM. |
| No lexical seeds | SYNAPSE BM25 ∪ dense [F]; Zep BM25 [F]; BM25 ≈ HippoRAG-v2 on MemoryAgentBench [F] | **Optional.** Names and places ("Lake park", "Luis") are lexical. The `about` link already covers people, so add lexical seeds only if the step-2 recall test misses places or proper nouns. |

### 3.3 Clustering thresholds with nomic-embed-text
- **The prefixes are missing.** The model card says input "must include a task instruction prefix": `search_document:`, `search_query:`, `clustering:` or `classification:` ([HF model card](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) [F]). Secondary sources report that retrieval quality drops materially without them [S]. Our `get_embedding_vector` sends raw text. Our observed distribution (memory pairs median 0.59, p90 0.76; mundane-vs-reason maximum 0.48 against on-topic lines around 0.6) is narrow, which fits unprefixed, poorly separated vectors, but that is my inference, not a measured fact. **Every threshold in graph.py and turn.py must be refit after adding prefixes.** A simple scheme: stored memories, reasons and stakes get `search_document:`; cues and `search` queries get `search_query:`. Memory-to-memory links and clusters then compare document vectors, which is acceptable. A second `clustering:` vector per memory is possible but probably not worth the extra embedding call (my judgment; I found no evidence either way).
- **No published thresholds exist for nomic in this use.** The literature uses percentile- or dev-set-tuned values (HippoRAG's 0.8 synonym threshold is for NV-Embed-v2 [F]; Lyfe leaves θ unreported [F]). Our approach of reading thresholds off the observed distribution is the standard practice. Keep it, but **set thresholds as percentiles of the resident's own pair distribution** so they survive model or prefix changes.
- **Online centroid clustering drifts.** Zep found incremental communities diverge from a full run and need periodic full refreshes [F]. At our scale (hundreds of memories), a nightly *full* re-cluster is cheap (agglomerative clustering on cosine). Match new clusters to old by overlap so names persist, and only re-name clusters whose membership changed substantially. The current "split if two halves wouldn't join" check is reasonable, but it seeds the split with the two farthest members, which is sensitive to outliers.

### 3.4 Does letting an 8B model choose its own retrieval work?
- **Tool-use reliability at 8B is mediocre and noisy.** Qwen3-8B is reported at about 42% on BFCL multi-turn ([BFCL leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) [S]). Re-running the same open model flips 22–147 of 800 verdicts, the most for Qwen3-8B ([CAREFUL-Bench, arxiv 2611.02978](https://arxiv.org/pdf/2611.02978) [S]). MemGPT degrades sharply with weaker function callers [F].
- **Format matters more at small scale.** Plain-language tool selection beat JSON tool calls by 18.4 points on average across 10 models, with open-weight models gaining most ([NLT, arxiv 2510.14453](https://arxiv.org/abs/2510.14453v1) [F, abstract]). An independent replication over 14 models found +24 to +43 points for smaller, reasoning and non-native-tool models ([arxiv 2607.03953](https://arxiv.org/pdf/2607.03953) [S]). Strict JSON enforcement hurt Qwen3-8B function calling ([FlowMind, arxiv 2602.11782](https://arxiv.org/pdf/2602.11782) [S]; "Format Tax", [arxiv 2604.03616](https://arxiv.org/pdf/2604.03616) [S]). **Our one-plain-line command format is the evidence-backed choice.**
- **Expected failure modes:** (1) under-use, i.e. answering at once even when a pointer is relevant (MemCog's "passive invocation" [F]; MemGPT stops early [F]); (2) malformed commands (we log the valid-command rate); (3) `search` queries that miss, since small models write poor queries (LongMemEval: Llama-3.1-8B was poor at extracting time ranges [F]).
- **A-MEM works at 1–3B** [F], but there the model *builds* links. It is not choosing retrieval in a loop.
- **Bottom line:** keep it, with the harness choosing *when*, pointers making *what* a choice among 1–3 items, and `open <number>` being the main action. Track open rate, valid rate and whether opened memories show up in what the resident says. If open rates are near zero, the fallback the evidence supports is to show the top pointer's *content* automatically (as Generative Agents does). That adds no LLM call.

---

## 4. Human memory findings and how agents have modelled them

| Finding | Evidence | Agent modelling so far | Implication for us |
|---|---|---|---|
| **Reconsolidation:** a retrieved memory becomes labile and can be updated, mainly when retrieval brings a *prediction error* (new, unexpected information). Without prediction error, memories are just retrieved; very large errors tend to create a *new* memory instead | Lee, Nader & Schiller 2017 ([PMC5605913](https://pmc.ncbi.nlm.nih.gov/articles/PMC5605913)) [S]; prediction-error reviews ([PMC7550798](https://pmc.ncbi.nlm.nih.gov/articles/PMC7550798), [Milton et al. 2023](https://discovery.ucl.ac.uk/10164630/1/1-s2.0-S0361923023000138-main.pdf)) [S] | LLM rewrite-on-update systems (A-MEM evolution, Mem0 UPDATE) degrade over rounds (§2.3) | Our add-only "reinterprets" link models the human outcome (a new linked trace) without the measurement loss. **Trigger reinterpretation only on a mismatch** (a cue memory contradicted by what was just heard), and when cued, show the newest reinterpretation first (Zep-style ranking of the latest valid version). |
| **Emotional enhancement:** arousal (via the amygdala and noradrenaline) strengthens consolidation of emotional events. Memory is better for *central* details and worse for *peripheral* ones (the trade-off) | McGaugh 2004 ([PubMed 15217324](https://pubmed.ncbi.nlm.nih.gov/15217324/)) [S]; Kensinger et al. ([Kensinger 2007](https://sites.harvard.edu/schacter-memory/files/2022/09/kensinger2007.pdf), [PMC2798819](https://pmc.ncbi.nlm.nih.gov/articles/PMC2798819)) [S] | Emotional RAG: mood-aware retrieval improved character consistency in role-play ([arxiv 2410.23041](https://arxiv.org/abs/2410.23041v1)) [S] | Plan 5e (heated memories get more importance, capped by reactivity) is supported. Better still, **store the encoding arousal on the memory node and lower its decay d** so it lasts longer, rather than only raising the 1–10 importance. Don't enhance the peripheral details of a heated scene. |
| **Mood-congruent recall:** people recall memories whose tone matches their current mood | Bower 1981 (review) [S, via [Wikipedia](https://en.wikipedia.org/wiki/Mood_congruence)]; effects "not consistently obtained" in controlled studies [S] | Emotional RAG [S] | Optional, weak-to-moderate evidence: a small valence-match term in `comes_to_mind` when the resident is stirred or heated. Low priority. |
| **Gist vs verbatim** (fuzzy-trace theory): two parallel traces; verbatim fades faster; people prefer to reason from gist | Reyna & Brainerd ([PMC4671075](https://pmc.ncbi.nlm.nih.gov/articles/PMC4671075); [Helm & Reyna 2023](https://hdpublications.human.cornell.edu/hdpublic/docs/Helm%20&%20Reyna_2023-Fuzzy-trace%20theory-Memory%20and%20decision-making%20in%20law,%20medicine,%20&%20public%20health.pdf)) [S] | Summaries and reflections act as gist (Generative Agents, Lyfe) | Our design already has both: raw memory (verbatim) and cluster name plus summary (gist), with pointers showing the gist. Over time, let older raw memories surface *through* their cluster summary rather than directly. Keep the verbatim stored for measurement. |
| **Source memory:** memories carry no built-in source tag; the source is inferred and often lost or misattributed | Johnson, Hashtroudi & Lindsay 1993 ([Psych. Bulletin](https://pmc.ncbi.nlm.nih.gov/articles/PMC2859897)) [S] | "Manufactured Confidence": consolidated memories lose hedges and agents ignore source tags [F] | Every memory should keep *who said it* and *how it was learned* (saw, was told, read, inferred). The nightly summary prompt must **keep attribution and hedges** ("Luis thinks…", not "The datacenter will…"). |
| **Sleeper effect:** a discounted message gains persuasion over time as its source cue dissociates | Kumkale & Albarracín 2004: discounting-cue d = 0.08, small ([PMC3100161](https://pmc.ncbi.nlm.nih.gov/articles/PMC3100161)) [S] | None found | A real but small effect. *Don't* engineer source fading. Just don't make the source unforgettable either. Leave it out. |
| **Illusory truth:** repetition raises perceived truth (d ≈ 0.4–0.5) | Dechêne et al. 2010 meta-analysis ([summary, PMC8194981](https://pmc.ncbi.nlm.nih.gov/articles/PMC8194981)) [S]; publication-bias caveats [S] | None found | Relevant to town talk. Under "model in control", **don't** boost belief automatically. Do let a pointer show "heard from 3 people", which the graph already knows via `about` links. |
| **Retrieval-induced forgetting:** practising some items suppresses related competitors | Murayama et al. 2014 meta-analysis ([Psych. Bulletin](https://centaur.reading.ac.uk/37052/)) [S] | None found | Our use-strengthening is a rich-get-richer loop. ACT-R's sublinear t^(−0.5) sum limits it. Don't add an explicit suppression mechanism. |

Agent-side modelling of these human effects is **thin**. I found no paper that implements reconsolidation, source monitoring or emotional enhancement in social-simulation agents and checks the result against human data. Emotional RAG is role-play consistency, not memory realism.

---

## 5. Recommendations, ranked by expected value for realistic, stable residents

**Must fix (cheap, and the current behaviour is probably wrong)**

1. **Add nomic task prefixes, then refit every threshold as a percentile.** `search_document:` on stored text (memories, reasons, stakes, cluster names) and `search_query:` on cues and searches. Re-read the pair distribution and set `SIMILAR_AT`, `REASON_AT`, `CLUSTER_AT`, `MERGE_AT` and `CUE_AT` from it. *Evidence:* the model card [F]. *Cost:* a string prefix in one function plus re-embedding the saved runs. *Risk:* the old OpenAI-embedded memory stream is separate and unaffected.
2. **Fix spreading activation: memory-only seeds, fan normalization, capped sum.** Seed only from memory nodes (keep reason and stake ties in the `belief` term, where they already live). Divide what node j passes on by its degree (or use S − ln(fan)). Sum the incoming activation instead of taking the max, capped at 1. *Evidence:* SYNAPSE's fan ablation (−4.4 F1) [F]; ACT-R [F]; PageRank in HippoRAG 2 [F]. *Effect:* hubs (people, big clusters) stop flooding recall; memories linked to several cued things rise; `CUE_AT` stops firing on centroid similarity.
3. **Replace the 24 h recency half-life, the reset on open and `USE_BONUS` with one ACT-R base-level term** over creation and each deliberate open, d = 0.5 to start, calibrated to sim time. *Evidence:* ACT-R [F], Anderson & Schooler [S], power-law forgetting [S]; Park's 0.995/h for comparison [F]. *Effect:* residents still recall day-1 events on day 5 when cued, and often-revisited memories become durable. That makes residents more stable, which is the step-7 goal.

**Should do (supported, small)**

4. **Keep add-only and summaries-as-pointers, and say so in the plan as evidence-backed.** *Evidence:* LoCoMo (summaries 32.5 vs observations 41.4) [F]; LongMemEval (summaries as values hurt) [F]; "Useful Memories Become Faulty" [F]; Memory-R1's DELETE+ADD failure [S]; Zep's invalidate-don't-delete [F].
5. **Rank the newest reinterpretation first, and trigger reinterpretation on a mismatch.** When a cued memory has `reinterprets` links pointing to it, show the newest reinterpretation as the pointer (the old one stays openable). Offer a reinterpretation only when what was just heard conflicts with the cued memory. *Evidence:* reconsolidation needs prediction error [S]; Zep favours the newest valid fact [F].
6. **Keep source and hedges in every summary.** Add to `NAME_PROMPT`: keep who said what, and keep "maybe" and "thinks". Store a source type on each memory. *Evidence:* Manufactured Confidence [F]; source monitoring [S]. *Effect:* residents don't turn hearsay into fact overnight, which matters for an opinion study.
7. **Add `next` links between consecutive memories of the same conversation or day.** *Evidence:* Soar episodic next/previous [F]; SYNAPSE temporal edges [F]; LongMemEval temporal gains [F]. *Cost:* one link per memory, no LLM. *Effect:* opening one line of a remembered argument brings back what came right after.
8. **Keep identity and stakes out of the retrieval competition.** They should always be in the prompt, not cued. *Evidence:* ID-RAG's identity drift under monolithic memory [F]; AI YOU Town anchors [S]. (I believe this already holds for identity; check that stake text reaches every turn and doesn't depend on a cue.)
9. **Nightly full re-cluster, matched to the old clusters**, instead of relying only on online joins plus merge or split. Re-name only clusters whose membership changed a lot, which saves LLM calls and keeps names stable. *Evidence:* Zep's drift of incremental communities [F].

**Measure before adding (evidence mixed or thin)**

10. **Agent-chosen retrieval at 8B:** keep the plain-line loop. Log open rate, valid rate, `search` hit rate, and whether opened content shows up in what is said. If open rate is near zero, add an automatic fallback (show the top pointer's content). *Evidence:* MemGPT with GPT-3.5 [F]; NLT [F]; BFCL variance [S]; MemCog [F, abstract].
11. **Emotional enhancement through decay, not just importance:** store arousal at encoding and use a smaller d for high-arousal memories. *Evidence:* McGaugh [S]; Kensinger [S]. It ties in with Part 5 at almost no cost once item 3 exists.
12. **Lexical (BM25) seeds:** only if the step-2 recall test misses names or places. *Evidence:* MemoryAgentBench BM25 [F]; SYNAPSE [F].
13. **Mood-congruent retrieval term:** low priority (inconsistent replication) [S].

**Probably wasteful as built**

- **Link learning and link fade** (`LEARN`, `FADE`, `FLOOR`): links are born at or near weight 1, and fade is about 2% a night, so in a sim of 3–10 days these do almost nothing. Item 3 moves "use" to the node, where ACT-R and Park put it. Keep the code only if step-7 logs show weights actually spreading out, or lower the starting weights so learning has room.
- **Merge and split by fixed thresholds on drifting online centroids:** superseded by item 9.
- **The 0.05 per-use importance bonus:** superseded by item 3.

**Where the evidence is thin:** (a) no benchmark measures memory's effect on *opinion realism or stability*, so our step-7 runs are the real test; (b) no tuned thresholds for nomic in this setting; (c) SYNAPSE's fan and graph ablations are unreplicated; (d) every human-memory effect above is modelled in agents either not at all or without validation against people; (e) LLM agents drift toward consensus by default (Chuang et al. [F]), and a better memory graph is unlikely to fix that alone. That fits the existing plan to counter agreeableness with harness structure and finetuning.
