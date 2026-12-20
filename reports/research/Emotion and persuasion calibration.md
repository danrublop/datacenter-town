# Emotion and persuasion: outside research and calibration targets (Dec 2026)

Desk research to check two parts of the synthetic-resident design: the emotion layer (plan Part 5, `mind/emotion.py`) and how far residents should move their stance (`mind/engine.py`, the stability results). No local model or embedding calls were run.

Source tags: **[fetched]** means I read the page or PDF itself (PDFs through `pdftotext`). **[snippet]** means I saw only search-result text or an abstract. Snippet-only claims are weaker, and some are marked to verify.

---

## 0. Summary

**Emotion**
1. **Splitting by emotion is supported; the strict arousal-to-steps rule is not.** Anger goes with certainty, more reliance on cues, less information seeking and less willingness to compromise. Anxiety goes with more information seeking and openness. This holds across several lines of work, with caveats (§1.1–1.3). But "more arousal, fewer inner steps" taken all the way down (3 → 1 → 0) is stronger than the evidence. Acute stress impairs working memory only a little (g ≈ −0.20). Personal relevance, which is what a stake hit is, *increases* careful processing. The inverted U of Yerkes-Dodson is a shaky "law" (§1.4–1.5).
2. **Change the table.** A stake hit at moderate arousal should narrow attention, not cut thinking: keep the inner steps and offer stake-linked cues first. Cut deliberation only when heated. Even then, make the cut emotion-specific: anger loses `search` and reads the provoker's points with less uptake; fear keeps one step of threat-focused search. Sadness is low-arousal and should never reach "heated" (§1.6).
3. **By default, LLM agents err toward too much harmony, not drama.** Multi-agent simulations show positivity bias and opinion convergence that runs well past what humans show. Over-expression appears when emotion is injected into small models: in Sentipolis, the smallest model lost believability once emotion text was added, while bigger models gained. LLMs also caricature personas (§2). So the "felt-state" line should be plain and short, and the town's heat should be checked against real-talk targets.
4. **Classifier:** for labels, use `SamLowe/roberta-base-go_emotions` (model MIT, data Apache-2.0), mapped to the 7 Ekman labels. Use `j-hartmann/emotion-english-distilroberta-base` as a cross-check: it has no licence declared and reports 66% accuracy on 7 classes. For arousal, use the NRC VAD v2 lexicon (free for non-commercial research, no redistribution) together with the label. Sentence-level arousal is hard even for good models (r ≈ 0.57 on EmoBank). Validate on hand-labelled lines before fixing thresholds (§3).

**Persuasion**
5. **One persuasive exposure moves people about 2.5–4 points on a 0–100 scale.** That is 0.05–0.08 on our −1..1 stance. A strong, information-dense AI conversation of about 9 minutes moves them about 9.4 points (≈ 0.19), and roughly 36–42% of that remains after a month. A neighbour arguing the other side should average **0.02–0.06** of stance per conversation, with about **0.2** as a rare ceiling. Luis's +3 steps (≈ 0.9) is several times beyond any human figure found (§4a).
6. **Backfire is rare.** Wood & Porter found none across 52 issues, and Guess & Coppock found none in 3 experiments. People update "in parallel", in the speaker's direction. Our 3 of 8 residents moving away is not human-like (§4b).
7. **In DEBATE, human groups barely converged.** After three 6-minute dyadic chats on controversial topics, the spread of private opinion was essentially unchanged. LLM groups converged far more (§4c).
8. **Our noise setting is in the human range.** Single survey attitude items have reliability of about 0.6–0.8, which implies per-answer error of about 0.8–1.0 points on a 7-point item. Our `NOISE = 0.3` gives an answer SD of 0.83–0.88 steps for mid stances and 0.19 steps near the extreme. Keep it at 0.25–0.35 (§4d).
9. **I found no published share of heated speech in real local meetings.** The available anchors are DailyDialog everyday chat (83% no emotion, 1% anger) and the Friends-based MELD (47% neutral, 12% anger, a dramatized ceiling). We will have to score meeting transcripts ourselves (LocalView, MeetingBank, Point of Order) (§4e).

---

## 1. Emotion and thinking in humans

### 1.1 Anger: certainty, cues, less search, less compromise

- **Lerner & Keltner (2001), "Fear, anger, and risk", JPSP 81:146–159.** Fearful people made pessimistic risk estimates and risk-averse choices; angry people made optimistic estimates. Their explanation is appraisal: anger goes with certainty and a sense of control, fear with uncertainty and low control. [snippet] ([PubMed](https://pubmed.ncbi.nlm.nih.gov/11474720/)). The author-hosted PDF is a scanned image, so I could not read its statistics ([PDF](https://greatergood.berkeley.edu/dacherkeltner/docs/lerner.fear.jpsp.2001.pdf), not readable).
- **Tiedens & Linton (2001), JPSP 81:973–988.** Emotions that carry certainty (anger, contentment, disgust) led to more heuristic processing than emotions that carry uncertainty (worry, surprise, fear). In Study 2, a persuasion task, anger and contentment produced more reliance on cues; in Study 3, disgust produced more stereotyping than fear. Emotions of the same valence can differ in how they affect processing. [snippet] ([RePEc](https://ideas.repec.org/p/ecl/stabus/1629.html))
- **Bodenhausen, Sheppard & Kramer (1994), EJSP 24:45–62.** Angry participants made more stereotyped judgments than sad ones, and sad participants did not differ from neutral ones. In the persuasion studies, angry participants relied more on the source's credibility. [snippet] ([Kellogg](https://www.kellogg.northwestern.edu/academics-research/research/detail/1994/negative-affect-and-social-perception-the-differential-impact-of/))
- **Valentino, Hutchings, Banks & Davis (2008), Political Psychology 29:247–273.** Angry participants *said* they were more interested in the campaign but actually sought less information. Anxiety had the largest effect on attention. [snippet] ([UMich news](https://news.umich.edu/?p=6573); [record](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_proquest_miscellaneous_839135017))
- **MacKuen, Wolak, Keele & Marcus (2010), AJPS 54:440–458, "Civic Engagements".** Anxiety pushes people to weigh opposing views and become open to compromise. Aversion (anger) pushes people toward defending what they already think. Secondary accounts report that angry people were less likely to seek challenging information and less willing to compromise. [snippet] ([IDEAS](https://ideas.repec.org/a/wly/amposc/v54y2010i2p440-458.html); [APS Observer](https://www.psychologicalscience.org/observer/the-emotional-citizen))
- **Weeks (2015), J. Communication 65:699–719.** Anger encouraged partisan, motivated reading of uncorrected misinformation. Anxiety sometimes led to beliefs based more on the information than on party. Corrections helped regardless of emotion. [snippet] ([DeepBlue PDF](https://deepblue.lib.umich.edu/bitstream/handle/2027.42/112200/jcom12164.pdf?sequence=1))
- **Huddy, Feldman & Cassese (2007)**, a chapter in *The Affect Effect*. Secondary sources cite it for anger producing confrontation and approach, while anxiety produces avoidance. [snippet] ([chapter PDF listing](https://www.degruyterbrill.com/document/doi/10.7208/9780226574431-009/pdf))

**Counter-evidence.** Moons & Mackie (2007, PSPB 33:706–720) found in three studies that induced anger *increased* analytic processing. Angry participants told strong arguments from weak ones apart better than neutral participants did, even those low in need for cognition. [snippet] ([ScienceDaily](https://sciencedaily.com/releases/2007/05/070531162359.htm)). So "anger = shallow" is not settled. The steadier finding is that anger lowers information *seeking* and willingness to *compromise*, not the ability to judge arguments.

### 1.2 Anxiety and fear: information seeking, but biased toward threat

- **Albertson & Gadarian (2015), *Anxious Politics*.** Anxious people learn more, but they are drawn to threatening information, remember it, and agree with it more. They trust experts and favour protective policies. [snippet] ([Cambridge chapter](https://www.cambridge.org/core/books/anxious-politics/anxiety-immigration-and-the-search-for-information/8AA1184B097F6743302849C1274B4F4C); [Niskanen interview](https://www.niskanencenter.org/how-anxiety-and-crises-change-our-political-behavior/))
- **Valentino et al. follow-up (2009, UMich report).** Anxious people viewed only their favourite candidate's information unless they had a reason to think balanced search was useful. [snippet] ([UMich news](https://news.umich.edu/?p=7280))
- **Critique of affective intelligence theory.** Ladd & Lenz (2008, Political Psychology 29) argue that the survey evidence is open to endogeneity, because the emotion and the candidate evaluation cause each other. Brader (2011) replies that the theory survives. [snippet] ([readkong copy](https://www.readkong.com/page/reassessing-the-role-of-anxiety-in-vote-choice-4855087))
- **Wake, Wormwood & Satpute (2020), meta-analysis of fear and risk taking.** Average r = 0.22 (136 effect sizes, 68 samples, N = 9,544), with high heterogeneity (effects range from −0.52 to 0.84). No dose-response with fear intensity was found (r = 0.11, p = .44). Effects were larger with tangible rewards (r = .31 vs .14). The studies are of *incidental* fear, not fear about the decision itself. [fetched] ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7423744))
- **Angie et al. (2011), meta-analysis in Cognition & Emotion 25:1393–1422.** Discrete emotions have moderate to large effects on judgment, and anger and fear differ from each other. I did not get the anger-specific numbers. [snippet] ([ERIC](https://eric.ed.gov/?id=EJ944995))

### 1.3 Sadness and disgust

- Sadness goes with *more* systematic, detail-oriented processing than anger; sad participants matched neutral ones on stereotyping (Bodenhausen et al. 1994, above) [snippet]. Sadness is a low-arousal emotion and the longest-lasting one (§1.7).
- Disgust behaves like anger. It is certainty-linked and increases stereotyping (Tiedens & Linton 2001, Study 3) [snippet].

### 1.4 Arousal and attention: Easterbrook, arousal-biased competition, acute stress

- **Easterbrook (1959) cue-utilization hypothesis.** Arousal narrows attention to central cues. Meta-analyses of weapon focus (Fawcett et al. 2013; Kocab & Sporer 2016) find that unusual non-threatening objects impair memory about as much as weapons do, so arousal alone does not explain the narrowing. Easterbrook himself framed the mechanism as a drive, not arousal. [snippet] ([Cogn. Research 2024](https://cognitiveresearchjournal.springeropen.com/articles/10.1186/s41235-024-00579-1); [PMC4160970](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4160970/))
- **Mather & Sutherland (2011), arousal-biased competition.** Arousal is "winner-take-more": it boosts what is already salient or goal-relevant and suppresses the rest. A 2019 test found results that challenge the theory. [snippet] ([PMC3110019](https://pmc.ncbi.nlm.nih.gov/articles/PMC3110019); [Ásgeirsson & Nieuwenhuis 2019](https://link.springer.com/content/pdf/10.3758/s13414-019-01756-x.pdf)). For us this means arousal should *prioritise stake-linked cues*, which the table already does, rather than remove thinking.
- **Shields, Sazma & Yonelinas (2016), meta-analysis of acute stress and executive function.** Working memory g = −0.197 [−0.330, −0.064], k = 164. Cognitive flexibility g = −0.300 [−0.577, −0.023], k = 11. Inhibition overall g = −0.076, not significant. Working-memory impairment grows with delay after stress onset. [fetched] ([PMC5003767](https://pmc.ncbi.nlm.nih.gov/articles/PMC5003767)). This is the best number for "arousal reduces deliberation", and it is **small**: about a fifth of an SD, not a switch from 3 steps to 0.

### 1.5 Yerkes-Dodson and its critiques

- Teigen (1994, *Theory & Psychology* 4:525–547) traces how the 1908 mouse findings on stimulus strength and discrimination difficulty were rebuilt by later writers, notably Hebb and Eysenck, into a general inverted U. Bäumler's reanalysis found weak support even in the original data. Teigen's 2017 follow-up notes that citations keep rising while correct citations fall. [snippet] ([SAGE](https://journals.sagepub.com/doi/10.1177/0959354394044004); [Teigen 2017, Norwegian](https://psykologtidsskriftet.no/asset/article/2017/05/En-artikkel-for-alle-arstider/En-artikkel-for-alle-arstider.pdf))
- **Do not build on an inverted U.** The defensible pieces are a small average cost of acute stress on working memory and flexibility (§1.4) and narrowing toward salient material.

### 1.6 Personal relevance increases elaboration

- **Petty, Cacioppo & Goldman (1981), JPSP 41:847–855.** Under high personal relevance, argument quality drove attitudes; under low relevance, source expertise did. This is the founding result of the Elaboration Likelihood Model. [snippet] ([PDF host](https://www.uni-muenster.de/imperia/md/content/psyifp/aeechterhoff/wintersemester2011-12/attitudesandsocialjudgment/petty_cacioppo_goldman_1981_jpsp.pdf))
- **Mutz & Reeves (2005), APSR 99:1–15.** Uncivil exchanges, unlike civil disagreement, lowered political trust and produced a physiological arousal reaction. Mutz's later work found that in-your-face incivility raised arousal *and* recall of issue positions. [snippet] ([UPenn PDF](https://www.asc.upenn.edu/sites/default/files/2021-03/The%20New%20Videomalaise-%20Effects%20of%20Televised%20Incivility%20on%20Political%20Trust.pdf); [PSQ review](https://academic.oup.com/psq/article/131/3/641/6846374))
- **Implication:** a stake hit should make a resident *engage harder*, at least until arousal is high. The current table cuts the inner steps from 3 to 1 exactly when a stake is hit (stirred). That runs against ELM.

### 1.7 How long emotions last

- **Verduyn & Lavrijsen (2015), Motivation & Emotion 39:119–127.** 27 emotions, recalled episodes. Median duration was **2 h to a first return to baseline and 5 h to a permanent return**. Sadness lasted longest (about 120 h on average). Shame, surprise, fear, disgust, boredom, irritation and relief were short. Fear was significantly shorter than anxiety. In the figure, anger, anxiety, hatred and stress sit toward the long end. Rumination is the main reason some emotions last longer. [fetched] ([PDF](https://ppw.kuleuven.be/okp/_pdf/Verduyn2015WELLA.pdf))
- Emotional inertia (autocorrelation over hours) is higher in people with neuroticism and depressive symptoms (Suls et al. 1998; Kuppens and colleagues). [snippet] ([PMC4705270](https://pmc.ncbi.nlm.nih.gov/articles/PMC4705270))
- Emotional contagion through text is tiny at the individual level: Kramer et al. (2014), N = 689,003 Facebook users, reported effects around d ≈ 0.001 (from secondary coverage). Face-to-face contagion is plausibly stronger, but I found no clean effect size for it. [snippet] ([PMC4066473](https://pmc.ncbi.nlm.nih.gov/articles/PMC4066473))

### 1.8 Emotion in local land-use and NIMBY conflicts

- **Who comments at meetings.** Einstein, Palmer & Glick (2018), *Perspectives on Politics*: meeting minutes show commenters skew toward homeowners and opposition ("neighborhood defenders"). I did not get their exact percentages. [snippet] ([BU repository](https://open.bu.edu/handle/2144/34276))
- **Emotion in wind siting.** A Norwegian appraisal-theory study (2025) found fear and frustration prevalent and tied anger and fear to sudden disruption [snippet] ([Frontiers](https://www.frontiersin.org/articles/10.3389/fpsyg.2025.1386921/full)). Finnish frame analysis: the NIMBY frame combines love of place, security, fear of disruption and anger [snippet] ([IDEAS](https://ideas.repec.org/a/sae/socres/v29y2024i3p712-728.html)). Russell & Firestone (2021) surveyed 1,705 US residents within 8 km of turbines on pride, anger and annoyance [snippet] ([PDF](https://tethys.pnnl.gov/sites/default/files/publications/Russell-Firestone-2021.pdf)). Krange et al. (2025) argue the NIMBY label oversimplifies and report that direct experience of turbines goes with more acceptance [snippet] ([PMC12033107](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12033107/)).
- **Data-centre hearings in 2025–26.** News reports describe packed, hours-long hearings that are overwhelmingly opposed. In Lee County, NC, about 150 attended and none spoke in favour; anger there was about process and transparency (Martin County, FL cancelled a meeting; Juab County, UT held a 4-minute hearing). These are qualitative only. [snippet] ([Route Fifty](https://www.route-fifty.com/artificial-intelligence/2026/07/lee-county-residents-demand-pause-north-carolina-data-center-claiming-deception/414809/); [WSB-TV Rockdale](https://www.wsbtv.com/news/local/rockdale-county/neighbors-spend-hours-telling-leaders-why-rockdale-county-doesnt-need-another-data-center/VB6BX5Z7G5DUVKEHPFLSAAAEYA/?outputType=amp); [CBS Baltimore](https://www.cbsnews.com/baltimore/news/baltimore-county-community-data-centers-towson/))
- **The design point:** in real siting fights, anger is often about *process* (no notice, short hearings, perceived deception), not only about the stake itself. That suggests a provocation source we lack: perceived unfairness from officials or the developer.

### 1.9 Does our table match the evidence?

| Design choice | Verdict | Why |
|---|---|---|
| Emotion-specific effects (anger vs anxiety) | **Supported**, with caveats | §1.1–1.2; critiques: Moons & Mackie 2007, Ladd & Lenz 2008 |
| Anger removes `search` | **Supported** for seeking | Valentino 2008, MacKuen 2010 |
| Anger makes residents shallower judges of arguments | **Contested** | Moons & Mackie 2007 found the opposite |
| Fear or anxiety keeps `search` | **Supported**, but search is biased toward threat and trusted experts | Albertson & Gadarian 2015; Valentino 2009 |
| Sadness grouped with fear as "anxious" | **Half right**: sadness keeps careful processing, but it is low-arousal and shouldn't drive "heated" | Bodenhausen 1994; Verduyn 2015 |
| Stirred (stake hit) → max 1 inner step | **Not supported** | ELM: personal relevance raises elaboration; arousal-biased competition: focus, not removal |
| Heated → 0 steps, thinking off, as a deterministic switch | **Too strong as an average** | Stress effect on working memory is g ≈ −0.2; not everyone stops thinking |
| Prioritise stake-linked cues when aroused | **Supported** | Easterbrook; Mather & Sutherland 2011 |
| Felt-state line "your heart is pounding" | **Risky** with small models | §2: over-expression when emotion is injected |

**Recommended changes** (all still uncalibrated; the evidence gives directions, not weights):
1. **Stirred:** keep up to 2–3 inner steps, thinking on, cues stake-linked first. Narrow what is offered, not how much the resident thinks.
2. **Heated:** make the cut probabilistic, e.g. P(skip inner loop) rising from about 0.3 at the heated threshold to about 0.8 at maximum arousal, instead of always 0 steps.
   - **Anger or disgust:** remove `search`, keep at most 1 step (reflect or note).
   - **Fear:** keep 1 step, with search limited to stake or threat material.
   - **Sadness:** should rarely reach heated; give it a lower arousal weight.
3. **Uptake by emotion** (the stance side, where the evidence is clearest):
   - **Anger at the speaker:** lower uptake for that speaker's points, e.g. × 0.5. This is MacKuen's "less compromise" and Weeks's motivated reading.
   - **Anxiety:** slightly higher uptake for credible or expert sources, e.g. × 1.2.
   - Away-moves should *not* follow from anger alone (see §4b).
4. **Felt-state wording:** plain and short ("You feel angry." / "You feel worried."), no bodily dramatics. Run an A/B test with and without the line against the classifier heat target (§5).
5. **New provocation source:** process unfairness (§1.8).

---

## 2. Emotion in LLM agents: what has been tried and how it fails

| Work | What it does | Finding / failure mode |
|---|---|---|
| EmotionBench (Huang et al., NeurIPS 2024) | 428 situations, 36 appraisal factors; LLM emotion change compared with >1,200 humans | Responses generally appropriate, with misalignments; some models (text-davinci-003) fluctuate more in response to negative situations. [snippet] ([arXiv 2308.03656](https://arxiv.org/abs/2308.03656v6)) |
| Humanoid Agents (Wang et al., EMNLP 2023 demo) | Adds basic needs (0–10, decaying), Ekman emotion and closeness to Generative Agents; ChatGPT-3.5 | A platform, no human calibration. [snippet] ([ACL](https://aclanthology.org/2023.emnlp-demo.15)) |
| Chain-of-Emotion (Croissant et al. 2023, PLOS ONE) | Appraisal step before the reply, for game NPCs | Beats standard LLM agents on user-experience and content metrics; "early evidence". [fetched abstract] ([arXiv 2309.05076](https://arxiv.org/abs/2309.05076)) |
| Regan et al. 2024, "Can Generative Agents Predict Emotion?" | New events compared with memories; PANAS output | Authors call for comparison with human raters. [snippet] ([arXiv 2402.04232](https://arxiv.org/pdf/2402.04232)) |
| Sentipolis (2026) | Continuous PAD state in [−1, 1]; turn-level and reflection updates; **decay half-life 120 min**; emotion-tagged memory | Believability rose for GPT-5.2 (+85%) and Grok (+60.5%) but **fell for GPT-4o-mini (−6.7% to −25.9%)**. The authors suggest explicit emotion descriptors push small models to over-express. Emotion awareness slightly lowered social-norm adherence (mostly Kimi-K2, Qwen3-235B). Removing decay lowered believability. [fetched] ([arXiv 2601.18027](https://arxiv.org/html/2601.18027)) |
| Fazzi et al. 2025, "Don't Get Too Excited" | Asked open-weight LLMs for target valence and arousal in multi-turn dialogue | Hard to produce *and maintain* extreme states; models varied in stability; poor adaptation to context. [fetched abstract] ([arXiv 2503.02457](https://arxiv.org/abs/2503.02457)) |
| Bian et al. 2025, "Utopian Illusion" | 8 LLMs in chatrooms vs PersonaChat and TopicalChat | Positivity bias, social-role bias, primacy; LLM chat significantly more positive than human chat (VADER, p < 0.0001); reasoning models closer to humans. [fetched abstract; numbers snippet] ([arXiv 2510.21180](https://arxiv.org/abs/2510.21180)) |
| CoMPosT (Cheng et al. 2023) | Measures caricature: individuation plus exaggeration | GPT-4 caricatures politicized and marginalized personas, and general or uncontroversial topics, the most; specific topics reduce it. [fetched] ([ar5iv 2310.11501](https://ar5iv.labs.arxiv.org/html/2310.11501)) |
| Taubenfeld et al. 2024 (EMNLP) | Partisan debate agents | Agents drift toward the model's own default view regardless of persona. [snippet] ([ACL](https://aclanthology.org/2024.emnlp-main.16/)) |
| DEBATE (Chuang et al. 2026) | 7 LLMs as digital twins vs 2,832 humans | LLM groups converge far more than humans; SFT/DPO narrow the gap. [fetched] (§4c) |
| Wang, Morgenstern & Dickerson 2025 (Nature MI 7:400–411) | 3,200 humans, 16 identity groups, 4 LLMs | LLMs misportray and flatten identity groups. [snippet] ([arXiv listing](https://arxiv.org/abs/2409.00128v3)) |

**Lessons for us**
- **The default error is too nice and too convergent.** Our stability test shows a different pattern for Qwen3-8B with a stored-reason stance: rigid, jumpy, often walking away. The fix is in the review, not in emotion.
- **Over-dramatization is a risk once emotion is injected,** especially for small models (Sentipolis GPT-4o-mini; CoMPosT exaggeration). Evidence for Qwen3-8B specifically: none found. We have to measure it with the classifier on resident lines.
- **Caricature is likeliest for politicized personas on general topics.** Stake-specific framing ("your well", "the bill"), which our stakes do, should reduce it.
- **Decay matters.** It was the largest ablation effect in Sentipolis. Their 120-minute half-life is close to Verduyn's 2 h median to first return to baseline.

---

## 3. Classifier candidates

### 3.1 `j-hartmann/emotion-english-distilroberta-base` [fetched]
- **Labels:** anger, disgust, fear, joy, neutral, sadness, surprise. These match `emotion.LABELS` exactly.
- **Training data:** 6 datasets (Crowdflower 2016, Elvis et al. 2018, GoEmotions, ISEAR, MELD, SemEval-2018 EI-reg). Balanced to 2,811 per class (~20k), split 80/20.
- **Accuracy:** **66%** on the balanced held-out set (chance 14%). No per-class figures. A roberta-large sibling exists but reports no accuracy on its card.
- **Licence:** **none declared**, neither in the README front-matter nor in the Hub tags (Hub API checked). Legally that means all rights reserved by default; the card asks for citation (Hartmann 2022). Some of its training sets carry their own terms, which I did not verify (e.g. MELD, ISEAR).
- **Popularity:** about 318k downloads, last modified Jan 2023.
- **Caveat:** fine for internal academic use with citation; don't redistribute the weights; mention the missing licence in the methods.
- Sources: [model card](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base), [raw README](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base/raw/main/README.md), [Hub API](https://huggingface.co/api/models/j-hartmann/emotion-english-distilroberta-base)

### 3.2 `SamLowe/roberta-base-go_emotions` [fetched]
- **Labels:** 28 GoEmotions labels (27 plus neutral), multi-label.
- **Training data:** GoEmotions (Reddit), roberta-base, 3 epochs.
- **Licence:** **MIT** for the model. The dataset is tagged **Apache-2.0** on the Hub ([dataset API](https://huggingface.co/api/datasets/google-research-datasets/go_emotions)).
- **Metrics at threshold 0.5:** accuracy 0.474, precision 0.575, recall 0.396, F1 0.450. With per-label thresholds: macro F1 0.541, weighted F1 0.611.
- **Labels that matter for heat:**
  - anger F1 0.48–0.52
  - annoyance 0.24–0.35
  - disapproval 0.38–0.44
  - fear 0.67–0.69
  - nervousness 0.21–0.43
  - neutral 0.65–0.69
- **Speed:** an ONNX INT8 version exists (75% smaller, near-same accuracy), good for CPU.
- **Why prefer it:** a clean licence, plus graded mild-heat labels (annoyance, disapproval). These are the common register of real public comment, which a 7-way Ekman classifier lumps into anger or neutral.
- Sources: [model card](https://huggingface.co/SamLowe/roberta-base-go_emotions), [Hub API](https://huggingface.co/api/models/SamLowe/roberta-base-go_emotions)

### 3.3 NRC VAD lexicon [fetched page; v2 paper snippet]
- **v1 (2018):** more than 20k English words, scores 0..1.
- **v2.1 (Mar 2025, current):** more than **55k terms**, with ~25k new words and >10k multiword expressions (companion paper "Breaking Bad", IJCNLP-AACL 2025). The v2 paper reports scores on −1..1. Split-half reliability r = 0.99 (valence), 0.98 (arousal), 0.96 (dominance) [snippet, arXiv 2503.23547].
- **Terms:** free for **non-commercial research and education**; **no redistribution** (point people to the home page); attribution required; commercial use needs a licence from NRC.
- **Caveat:** word-level norms. They ignore negation, sarcasm and context, so sentence scores need validating.
- Sources: [NRC VAD page](https://saifmohammad.com/WebPages/nrc-vad.html), [v2 paper](https://ar5iv.labs.arxiv.org/html/2503.23547), [MWE paper](https://arxiv.org/html/2511.19816)

### 3.4 Sentence-level arousal models [snippet]
- EmoBank (10k sentences, VAD, CC-BY-SA 4.0) ([GitHub](https://github.com/JULIELab/EmoBank)).
- Supervised RoBERTa-large on EmoBank reaches about r = 0.83 for valence but only **0.57 for arousal** and 0.51 for dominance ([arXiv 1911.02499](https://arxiv.org/pdf/1911.02499)).
- Hub models such as `RuiSumida/LUFY` (EmoBank, valence and arousal) and `edsi-umd/PERT-EmoPair` (custom code) exist. I didn't verify their cards. Arousal from text is the weak link whichever tool we use.

### 3.5 Recommended setup
1. **Label:** `SamLowe/roberta-base-go_emotions` (ONNX INT8 on CPU). Map its 28 labels to the 7 Ekman labels with the mapping published with GoEmotions. Keep `annoyance` and `disapproval` as a separate "mild anger" signal.
2. **Arousal per line** = max of:
   - a label prior (anger ≈ 0.8, fear 0.75, disgust 0.65, annoyance or disapproval 0.45, surprise 0.5, sadness 0.3, joy 0.5, neutral 0.1) × classifier probability;
   - NRC VAD v2 mean arousal of content words, rescaled.

   Add a capped boost for second-person insults or dismissals (the existing `DISMISSIVE` regex). All weights are first guesses.
3. **Valence:** NRC VAD v2 mean valence, sign-checked against the label.
4. **Cross-check:** run `j-hartmann` on the same calibration set and report agreement. Don't ship it as primary because of the missing licence.
5. **Validate before fixing thresholds:** hand-label about 200 sim lines and 200 real meeting lines (§4e) for calm, stirred and heated. Report each classifier's agreement, then set the thresholds by distribution (§5).
6. **Licence note for the paper:** GoEmotions model and data are MIT and Apache-2.0; NRC VAD is research-only and not redistributed in the repo (download script only); j-hartmann has no declared licence. Before installing `transformers`, check the venv (CLAUDE.md: don't install while the benchmark runs).

---

## 4. Calibration targets from real people

### 4a. How much one conversation or message moves an individual

| Source | Treatment | Scale | Effect | On our −1..1 stance |
|---|---|---|---|---|
| Argyle et al. 2025, PNAS 122(18) [fetched] ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12067286)) | GPT-4 message: generic, microtargeted, or interactive chat | Mean of 3 seven-point items | **≈ 2.5–4 pp** (0.05–0.08 unit); generic ≈ microtargeted ≈ interactive | ≈ 0.05–0.08 |
| Hackenburg et al. 2025, Science 390 (N = 76,977) [fetched] ([arXiv](https://arxiv.org/html/2507.13919v1)) | AI conversation, about 7 turns and 9 min | 0–100 agreement | **average 9.4 pp** (8.3–11.8 by model); conversation beats a 200-word static message by 2.9–3.6 pp; **36–42% remains at 1 month**; modelled maximum 15.9 pp (26.5 among initial disagreers) | ≈ 0.19 (ceiling ≈ 0.3) |
| Costello, Pennycook & Rand 2024, Science (N = 2,190) [snippet] ([MediaWell](https://mediawell.ssrc.org/?p=514252); [Cornell](https://news.cornell.edu/node/329310)) | Tailored GPT-4 dialogue with conspiracy believers | Belief 0–100 | about 20% drop; **about 1 in 4 abandoned the belief**; durable at 2 months | an upper bound on "share who move" |
| Broockman & Kalla 2016, Science 352:220 [snippet] ([Stanford GSB](https://www.gsb.stanford.edu/insights/fighting-transphobia-10-minutes)) | 10-min deep canvass | 0–100 thermometer | about 10 points, lasting 3 months; "about 1 in 10 voters" changed | ≈ 0.2 |
| Kalla & Broockman 2020, APSR 114:410 (N = 6,869) [snippet] ([IDEAS](https://ideas.repec.org/a/cup/apsrev/v114y2020i2p410-425_8.html)) | Narrative-exchange canvass | standardized | **d = 0.08, 0.08, 0.04**, lasting ≥ 4 months; no effect without narratives | about 0.04–0.08 SD |
| Coppock, Hill & Vavreck 2020, Sci. Adv. (59 RCTs, N ≈ 34k) [snippet] ([PMC7467695](https://pmc.ncbi.nlm.nih.gov/articles/PMC7467695)) | One presidential ad | 5-point favourability | **0.05 scale points** (SD across ads 0.07) | ≈ 0.025 |
| Kalla & Broockman 2018, APSR (49 field experiments) [snippet] ([eScholarship](https://escholarship.org/uc/item/103775sx)) | Campaign contact, general elections | vote choice | **≈ 0** on average | ≈ 0 |
| Guess & Coppock 2020, BJPS [fetched] ([preprint](https://alexandercoppock.com/guess_coppock_2020_preprint.pdf)) | Evidence on capital punishment (Study 3) | attitude scale | proponents moved 0.68 and opponents 0.22 scale points from the most-con to the most-pro condition, always in the correct direction | small |

**Reading for our sim**
- An ordinary neighbour arguing the other side is weaker than an optimized GPT-4o and closer to a single message.
- **Target mean movement per engaged conversation: 0.02–0.06 of stance** toward the speaker (1–3 pp on 0–100, or about 0.07–0.2 of a 7-point step).
- **Plausible single-conversation maximum: about 0.2** (≈ 10 pp, the deep-canvass and AI-conversation level), and rare.
- **Persistence:** about 40% of the immediate effect remains after a month (Hackenburg); another multi-wave study found effects halve in about 10 days [snippet] ([Cambridge](https://www.cambridge.org/core/product/51C59694004133240B7B91032831A48A/core-reader)).
- **Share who move:** I found no clean "share who moved at all" for ordinary conversations. The best anchors are "about 1 in 10" for deep canvassing and "about 1 in 4" for tailored AI dialogue on a factual belief, both strong treatments. For a neighbour chat I'd target **≤ 10–20% of conversations producing a latent move of ≥ 0.1**, with most moves smaller. Observed step changes in pre/post answers are mostly measurement noise (Esterling, Fung & Lee 2021, below), so "moved" should be defined on the latent stance.

**Mapping to `engine.py`.** dS/dL = 0.5·(1 − S²).
- Near S = 0, ΔS ≈ 0.5·ln(1 + s·γ). For ΔS = 0.04 you need ln(1 + s·γ) ≈ 0.08, so s·γ ≈ 0.083. With uptake γ between 0.5 and 2.5, that means review-assigned strengths of about **0.03–0.17** for a typical point taken in.
- At |S| = 0.75 the same L moves S by only 0.44× as much. That is a realistic property: strong attitudes move less.
- So the review's "how much" should usually yield strengths ≤ 0.2, with ≥ 0.5 reserved for a point that hits a stake head-on.

### 4b. Backfire and entrenchment

- **Wood & Porter (2019), Political Behavior 41:135–163:** 5 experiments, more than 10,100 subjects, 52 issues. **No backfire on any issue in any ideological group.** [snippet] ([SSRN](https://papers.ssrn.com/abstract=2819073); [DOI](https://www.doi.org/10.1007/s11109-018-9443-y))
- **Guess & Coppock (2020), BJPS 50:1497–1515:** three experiments, no backlash even under favourable conditions; treatments did not increase opinion spread. Backlash "is much rarer than commonly supposed". [fetched]
- **Nyhan (2021), PNAS 118(15):** corrections are typically at least somewhat effective. Backfire's role was exaggerated; misperceptions endure because effects decay and elite cues overwhelm them. [snippet] ([PDF](https://sites.dartmouth.edu/nyhan/files/2021/04/pnas-not-backfire.pdf))
- **Esterling, Fung & Lee (2021), BJPS:** 2,793 people at 339 moderated tables in 19 town halls on fiscal policy. **No ideological polarization in small groups.** Raw pre/post differences are too noisy to measure persuasion; they modelled latent change. [fetched] ([Cambridge](https://cambridge.org/core/journals/british-journal-of-political-science/article/when-deliberation-produces-persuasion-rather-than-polarization-measuring-and-modeling-small-group-dynamics-in-a-field-experiment/4AB62303C040666E34FBAA40631C616F))
- **Deliberative Polls:** participants change views at individual and aggregate level, and the most informed change most (Luskin, Fishkin & Jowell 2002). [snippet] ([IDEAS](https://ideas.repec.org/a/cup/bjposi/v32y2002i03p455-487_00.html))
- **Thin or conflicting:**
  - Backfire evidence is mostly about factual corrections and survey messages, not face-to-face hostile exchanges.
  - Incivility lowers trust (Mutz & Reeves 2005), but I found no clean estimate of incivility causing attitude backlash.
  - Anger reduces compromise (MacKuen 2010), which argues for *less* uptake under anger, not negative uptake.
- **Target:** moves away from the speaker should be **rare (well under 10% of conversations)** and should need an explicit cause (anger at the speaker plus a stake threat). Our stability run had 3 of 8 residents move away.

### 4c. DEBATE (arXiv 2510.25110 v3, Feb 2026) [fetched] ([PDF](https://arxiv.org/pdf/2510.25110v3))

- **Data:** 2,832 US Prolific participants in 708 groups of 4, on 107 topics. "Depth" topics: 7, with about 20 groups each. "Breadth" topics: 100, from WVS and Pew. 30,707 messages.
- **Procedure:** a private initial opinion on a **6-point Likert scale** (−2.5 … +2.5) with a written justification. Then **3 rounds**, each with a tweet-like post (2 min) and a **6-minute dyadic chat** with a new partner. Then a private final opinion.
- **Measures:** stance of public messages; group-level convergence as the change in within-group SD, for posts and for private opinions.
- **Human result:** **both changes in SD are close to zero on average** on controversial topics, "reflecting the well-known tendency for individuals to maintain entrenched positions even after extended discussion". The figure has bars only; no table of numbers in the main text.
- **LLM result:** RPLA groups from 7 zero-shot LLMs (including Qwen2.5-32B and Llama-3.1-8B) show substantially more negative ΔSD, i.e. over-convergence. SFT and DPO on Llama-3.1-8B bring it much closer to human levels.
- **Not reported:** individual-level change (mean |Δ|, share who changed). The authors say individual-level analyses are future work, and the dataset is to be released on acceptance.
- **Use for us:** a group-level target. After a few short conversations, the spread of residents' private stances should barely change. Once released, it is a candidate for fine-tuning data (the SFT/DPO result).

### 4d. Test-retest consistency and our noise scale

- **Alwin & Krosnick (1991), Sociological Methods & Research 20:139–181:** reliability of 96 attitude items in five 3-wave panels (NES 1950s, 1970s, 1980s; GSS 1973/74). Reliability is higher with shorter intervals, and candidate ratings, party ID and ideology are the most reliable. In the PDF text the overall and per-topic averages appear to sit around **0.5–0.7**, with policy items near the low end (1950s NES policy ≈ 0.49). The tables came through `pdftotext` garbled, so treat those numbers as approximate. [fetched] ([GSS MR061](https://gss.norc.org/Documents/reports/methodological-reports/MR061%20The%20Reliability%20of%20Survey%20Attitude%20Measurement.pdf))
- **Hout & Hastings (2016), Sociological Science 3:971–1002**, GSS 2006–2014 panels: 21% of core items have reliability > 0.85, 24% have 0.70–0.85, and 15 items are < 0.40. Attitudes are less reliable than facts. [snippet] ([eScholarship](https://escholarship.org/uc/item/6nf795gs))
- **Ansolabehere, Rodden & Snyder (2008), APSR 102:215–232:** single issue items look unstable mainly because of measurement error. Averaged scales are nearly as stable as party ID. [snippet] ([IDEAS](https://ideas.repec.org/a/cup/apsrev/v102y2008i02p215-232_08.html))
- **Twin-2K-500 retest:** people re-asked score 81.7% on the benchmark's normalized measure (our baseline report).
- **Implied noise.** With reliability ρ ≈ 0.7–0.8 and a population SD of about 1.8 points on a 7-point item, error SD per answer is √(1−ρ)·1.8 ≈ **0.8–1.0 points**.
- **Our `NOISE = 0.3`** (ordered logit over L), computed with `engine.ordered`:

  | Stance S | 0.0 | 0.3 | 0.6 | 0.9 |
  |---|---|---|---|---|
  | Answer SD (steps) | 0.88 | 0.83 | 0.65 | 0.19 |
  | P(same answer twice) | 0.32 | 0.35 | 0.49 | 0.93 |

  At NOISE = 0.2 the SDs are 0.64, 0.59, 0.42, 0.08; at 0.45 they are 1.20, 1.14, 0.94, 0.38.
- **Verdict:** 0.3 sits in the human range for mid stances, and stability rising at the extremes matches attitude-strength findings. **Keep 0.25–0.35.** The code comment ("far less consistent than people re-asked" at 1) is right that 1 is too noisy.
- **Thin:** I found no published *exact-agreement* rate for 7-point attitude items over a short retest. The 0.32–0.49 figures therefore can't be checked directly; check them against Twin-2K retest by re-asking residents.

### 4e. How heated real local meetings are

- **No study found that measures the share of hostile or emotional speech in local meeting transcripts.** This is the biggest gap.
- **KPBS (2024)**, San Diego County Board of Supervisors public comment: 54 meetings coded from video with a rubric (profanity, intimidation, threats, accusations, outbursts), with >90% agreement on a blind check. **2 incidents in fall 2009 vs 167 in the same 3 months of 2023.** These are counts, not shares of comments. [fetched] ([KPBS](https://kpbs.org/news/politics/2024/07/01/threats-profanity-accusations-skyrocketing-at-public-meetings-kpbs-analysis-shows))
- **Point of Order** (Merrill & Srivastava, arXiv 2511.17813, v3 Jul 2026): public Zoom-recording datasets of appellate court hearings, school boards and municipal councils, **CC BY 4.0**. It measures persona fidelity, not emotion. Earlier versions focused on Waipā District Council (NZ) committees, which are probably calm. [fetched abstract] ([arXiv](https://arxiv.org/abs/2511.17813))
- **LocalView** (Barari & Simko, Sci. Data 2023): about 139,616 US local-meeting videos with transcripts from 1,012 places, 2006–2022. The best source for US public comment, including land-use hearings. [snippet] ([Nature](https://www.nature.com/articles/s41597-023-02044-y))
- **MeetingBank:** council transcripts with summaries. [snippet] ([arXiv 2305.17529](https://arxiv.org/abs/2305.17529v1))
- **Speech-level corpora without emotion measures:** Martin & Venugopal 2026 (115 California cities) and Ge et al. 2025 (15 Michigan cities). [fetched abstracts] ([2604.21202](https://arxiv.org/abs/2604.21202), [2507.18431](https://arxiv.org/abs/2507.18431))
- **Conversation anchors** (labels by annotators, not our classifier):
  - **DailyDialog** (everyday chat, 102,979 utterances): **83.1% no emotion, 0.99% anger** [snippet] ([arXiv 2207.07238](https://arxiv.org/pdf/2207.07238))
  - **MELD** (*Friends*, 13,708 utterances): **neutral 47.0%, anger 11.7%**, surprise 11.9%, joy 16.8%, sadness 7.3%, disgust 2.6%, fear 2.6% [fetched] ([arXiv 1810.02508](https://arxiv.org/html/1810.02508)). Sitcom dialogue is dramatized, so treat it as a ceiling.
- **Plan:** score a sample of LocalView land-use and data-centre hearings (public-comment segments), some routine council sessions, and Point of Order with the §3.5 setup. Use the resulting distribution as the target for town heat.

---

## 5. Numbers to plug in

All of these are starting values with the source behind each. None is a fitted parameter.

| Parameter | Value to use | Source / reasoning | Strength |
|---|---|---|---|
| Mean stance move per engaged conversation (toward speaker) | **0.02–0.06** on −1..1 | Argyle 2025: 2.5–4 pp per message; Kalla & Broockman 2020: d 0.04–0.08; Coppock 2020: ads 0.05 / 5 pt | Moderate |
| Single-conversation ceiling | **≈ 0.2** (rare); hard cap 0.3 | Hackenburg 2025: 9.4 pp average, 15.9 modelled max; Broockman & Kalla 2016: 10 pt | Moderate |
| Typical review strength for a point taken in | **0.03–0.17** (≥ 0.5 only for a head-on stake hit) | Derived from the stance formula and the row above | Derived |
| Share of conversations with latent move ≥ 0.1 | **≤ 10–20%** | Deep canvass "about 1 in 10"; AI conspiracy dialogue "about 1 in 4" (strong treatments) | Weak |
| Moves away from speaker | **< 10%** of conversations, only with an explicit cause | Wood & Porter 2019; Guess & Coppock 2020; Nyhan 2021 | Strong (for messages) |
| Group spread after several chats | **ΔSD ≈ 0** | DEBATE human groups | Moderate |
| Persuasion decay | **~40% left after 1 month** (half-life of a few weeks); some studies halve in ~10 days | Hackenburg 2025; multi-wave media study [snippet] | Moderate |
| Reading noise `NOISE` | **0.3** (range 0.25–0.35) | Reliability 0.6–0.8 → error SD ≈ 0.8–1.0 points on 7; our 0.3 gives 0.83–0.88 at mid stances | Moderate |
| Arousal thresholds (`STIRRED_AT`, `HEATED_AT`) | **Set by distribution, not by absolute value:** a normal town day ≥ 80–85% calm, 10–15% stirred, **≤ 3–5% heated**; a contentious hearing day may reach about 10% heated | DailyDialog 1% anger (floor); MELD 12% anger (dramatized ceiling); no meeting data yet | Weak; replace with LocalView scoring |
| Stirred inner-step budget | **2–3 steps** (not 1), stake-linked cues first | ELM (Petty et al. 1981); arousal-biased competition | Moderate (direction) |
| Heated inner-step budget | **probabilistic skip**, P from ~0.3 to ~0.8; anger: no `search`, ≤ 1 step; fear: 1 threat-focused step | Shields 2016 (g ≈ −0.2); Valentino 2008; Albertson & Gadarian 2015 | Weak on magnitude, moderate on direction |
| Uptake multiplier when angry at speaker | **× 0.5** (first guess) | MacKuen 2010; Weeks 2015 | Direction only |
| Uptake multiplier when anxious, credible source | **× 1.2** (first guess) | Albertson & Gadarian 2015; MacKuen 2010 | Direction only |
| Arousal half-life (`HALF_LIFE_MIN`) | **60 min** for irritation or mild stir; **120–180 min** for anger or anxiety with a stake; sadness much longer (hours to days); re-cueing (rumination) re-raises it | Verduyn & Lavrijsen 2015 (median 2 h to first baseline, 5 h permanent; fear short, anxiety, anger and sadness long); Sentipolis uses 120 min | Moderate |
| Room-temperature weight | keep **small** relative to stake and provocation | Text contagion is tiny (Kramer 2014); arousal should be triggered, not ambient | Weak |

---

## 6. Where the evidence is thin or conflicting

1. **Heat in real local meetings:** no measured share. KPBS counts only incidents, and news on data-centre hearings is qualitative. We have to measure it.
2. **Anger and depth of processing:** heuristic in Tiedens & Linton and Bodenhausen, analytic in Moons & Mackie. Only "anger reduces seeking and compromise" is fairly consistent.
3. **Affective intelligence theory:** contested on endogeneity (Ladd & Lenz 2008).
4. **Incidental vs integral emotion:** most lab effects (e.g. Wake 2020, r ≈ 0.22) use emotions unrelated to the decision. Our residents' emotions are about the issue itself, and integral effects on persuasion are less studied.
5. **Arousal → deliberation magnitude:** the only solid number (g ≈ −0.2 for working memory under acute stress) is small. A deterministic 3 → 0 step cut has no empirical basis.
6. **Individual-level persuasion distributions:** published work reports averages. The share of people who move, and the shape of the distribution, are rarely reported; DEBATE also omits individual change so far.
7. **Over-dramatization by small models:** suggested (Sentipolis authors' interpretation; CoMPosT for persona exaggeration) but not measured for Qwen3-8B. The default LLM bias in the literature is the opposite (positivity, convergence).
8. **Retest exact-agreement rates** for 7-point attitude items: not found. The noise recommendation rests on reliability coefficients.
9. **Licences:** j-hartmann declares none. The terms of its training datasets were not checked.

---

## Sources

**Fetched (read)**
- Wake, Wormwood & Satpute 2020, fear and risk meta-analysis: https://pmc.ncbi.nlm.nih.gov/articles/PMC7423744
- Shields, Sazma & Yonelinas 2016, acute stress and executive function: https://pmc.ncbi.nlm.nih.gov/articles/PMC5003767
- Verduyn & Lavrijsen 2015, emotion duration: https://ppw.kuleuven.be/okp/_pdf/Verduyn2015WELLA.pdf
- Alwin & Krosnick 1991 (GSS MR061): https://gss.norc.org/Documents/reports/methodological-reports/MR061%20The%20Reliability%20of%20Survey%20Attitude%20Measurement.pdf
- DEBATE, Chuang et al. 2026: https://arxiv.org/pdf/2510.25110v3
- Hackenburg et al. 2025: https://arxiv.org/html/2507.13919v1
- Argyle et al. 2025: https://pmc.ncbi.nlm.nih.gov/articles/PMC12067286
- Guess & Coppock 2020 preprint: https://alexandercoppock.com/guess_coppock_2020_preprint.pdf
- Esterling, Fung & Lee 2021: https://cambridge.org/core/journals/british-journal-of-political-science/article/when-deliberation-produces-persuasion-rather-than-polarization-measuring-and-modeling-small-group-dynamics-in-a-field-experiment/4AB62303C040666E34FBAA40631C616F
- j-hartmann model card, raw README and Hub API: https://huggingface.co/j-hartmann/emotion-english-distilroberta-base ; https://huggingface.co/api/models/j-hartmann/emotion-english-distilroberta-base
- SamLowe GoEmotions model card and Hub API: https://huggingface.co/SamLowe/roberta-base-go_emotions ; https://huggingface.co/api/datasets/google-research-datasets/go_emotions
- NRC VAD lexicon page: https://saifmohammad.com/WebPages/nrc-vad.html
- MELD statistics: https://arxiv.org/html/1810.02508
- KPBS incivility analysis: https://kpbs.org/news/politics/2024/07/01/threats-profanity-accusations-skyrocketing-at-public-meetings-kpbs-analysis-shows
- Point of Order: https://arxiv.org/abs/2511.17813
- Sentipolis: https://arxiv.org/html/2601.18027
- CoMPosT: https://ar5iv.labs.arxiv.org/html/2310.11501
- Abstracts only (fetched): Fazzi et al. https://arxiv.org/abs/2503.02457 ; Croissant et al. https://arxiv.org/abs/2309.05076 ; Bian et al. https://arxiv.org/abs/2510.21180 ; Martin & Venugopal https://arxiv.org/abs/2604.21202 ; Ge et al. https://arxiv.org/abs/2507.18431

**Snippet only (search results or abstracts seen through search)**
- Lerner & Keltner 2001: https://pubmed.ncbi.nlm.nih.gov/11474720/
- Tiedens & Linton 2001: https://ideas.repec.org/p/ecl/stabus/1629.html
- Bodenhausen et al. 1994: https://www.kellogg.northwestern.edu/academics-research/research/detail/1994/negative-affect-and-social-perception-the-differential-impact-of/
- Valentino et al. 2008: https://news.umich.edu/?p=6573 ; 2009 follow-up: https://news.umich.edu/?p=7280
- MacKuen et al. 2010: https://ideas.repec.org/a/wly/amposc/v54y2010i2p440-458.html ; https://www.psychologicalscience.org/observer/the-emotional-citizen
- Weeks 2015: https://deepblue.lib.umich.edu/bitstream/handle/2027.42/112200/jcom12164.pdf?sequence=1
- Huddy, Feldman & Cassese 2007: https://www.degruyterbrill.com/document/doi/10.7208/9780226574431-009/pdf
- Moons & Mackie 2007: https://sciencedaily.com/releases/2007/05/070531162359.htm
- Albertson & Gadarian 2015: https://www.cambridge.org/core/books/anxious-politics/anxiety-immigration-and-the-search-for-information/8AA1184B097F6743302849C1274B4F4C
- Ladd & Lenz 2008: https://www.readkong.com/page/reassessing-the-role-of-anxiety-in-vote-choice-4855087
- Angie et al. 2011: https://eric.ed.gov/?id=EJ944995
- Lerner et al. 2015, Annual Review: https://pubmed.ncbi.nlm.nih.gov/25251484/
- Teigen 1994: https://journals.sagepub.com/doi/10.1177/0959354394044004 ; Teigen 2017: https://psykologtidsskriftet.no/asset/article/2017/05/En-artikkel-for-alle-arstider/En-artikkel-for-alle-arstider.pdf
- Easterbrook and weapon focus: https://cognitiveresearchjournal.springeropen.com/articles/10.1186/s41235-024-00579-1 ; https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4160970/
- Mather & Sutherland 2011: https://pmc.ncbi.nlm.nih.gov/articles/PMC3110019
- Petty, Cacioppo & Goldman 1981: https://www.uni-muenster.de/imperia/md/content/psyifp/aeechterhoff/wintersemester2011-12/attitudesandsocialjudgment/petty_cacioppo_goldman_1981_jpsp.pdf
- Mutz & Reeves 2005: https://www.asc.upenn.edu/sites/default/files/2021-03/The%20New%20Videomalaise-%20Effects%20of%20Televised%20Incivility%20on%20Political%20Trust.pdf
- Kramer et al. 2014: https://pmc.ncbi.nlm.nih.gov/articles/PMC4066473
- Emotional inertia: https://pmc.ncbi.nlm.nih.gov/articles/PMC4705270
- Einstein, Palmer & Glick 2018: https://open.bu.edu/handle/2144/34276
- Wind and NIMBY emotion studies: https://www.frontiersin.org/articles/10.3389/fpsyg.2025.1386921/full ; https://ideas.repec.org/a/sae/socres/v29y2024i3p712-728.html ; https://tethys.pnnl.gov/sites/default/files/publications/Russell-Firestone-2021.pdf ; https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12033107/
- Data-centre hearings: https://www.route-fifty.com/artificial-intelligence/2026/07/lee-county-residents-demand-pause-north-carolina-data-center-claiming-deception/414809/ ; https://www.cbsnews.com/baltimore/news/baltimore-county-community-data-centers-towson/
- EmotionBench: https://arxiv.org/abs/2308.03656v6
- Humanoid Agents: https://aclanthology.org/2023.emnlp-demo.15
- Regan et al. 2024: https://arxiv.org/pdf/2402.04232
- Taubenfeld et al. 2024: https://aclanthology.org/2024.emnlp-main.16/
- Wang, Morgenstern & Dickerson 2025: https://arxiv.org/abs/2409.00128v3
- NRC VAD v2 paper: https://ar5iv.labs.arxiv.org/html/2503.23547 ; MWE paper: https://arxiv.org/html/2511.19816
- EmoBank: https://github.com/JULIELab/EmoBank ; EmoBank regression results: https://arxiv.org/pdf/1911.02499
- DailyDialog distribution: https://arxiv.org/pdf/2207.07238
- LocalView: https://www.nature.com/articles/s41597-023-02044-y
- MeetingBank: https://arxiv.org/abs/2305.17529v1
- Costello et al. 2024: https://mediawell.ssrc.org/?p=514252 ; https://news.cornell.edu/node/329310
- Broockman & Kalla 2016: https://www.gsb.stanford.edu/insights/fighting-transphobia-10-minutes
- Kalla & Broockman 2020: https://ideas.repec.org/a/cup/apsrev/v114y2020i2p410-425_8.html
- Kalla & Broockman 2018: https://escholarship.org/uc/item/103775sx
- Coppock, Hill & Vavreck 2020: https://pmc.ncbi.nlm.nih.gov/articles/PMC7467695
- Wood & Porter 2019: https://papers.ssrn.com/abstract=2819073
- Nyhan 2021: https://sites.dartmouth.edu/nyhan/files/2021/04/pnas-not-backfire.pdf
- Luskin, Fishkin & Jowell 2002: https://ideas.repec.org/a/cup/bjposi/v32y2002i03p455-487_00.html
- Hout & Hastings 2016: https://escholarship.org/uc/item/6nf795gs
- Ansolabehere, Rodden & Snyder 2008: https://ideas.repec.org/a/cup/apsrev/v102y2008i02p215-232_08.html
- Persuasion decay, multi-wave study: https://www.cambridge.org/core/product/51C59694004133240B7B91032831A48A/core-reader
