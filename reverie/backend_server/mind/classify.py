"""The real line scorer for emotion.py: score(line) -> {"arousal", "valence", "label", "raw", "lex"}, a drop-in
for emotion.stand_in_score (DeskHook(score=classify.score)). It is not the residents' model and never trained
with them (plan Part 5b).

  label    SamLowe/roberta-base-go_emotions (model MIT, GoEmotions data Apache-2.0), its INT8 ONNX export
           SamLowe/roberta-base-go_emotions-onnx, on CPU. 28 multi-label scores (sigmoid), kept raw in "raw";
           mapped onto emotion.LABELS by GoEmotions' own Ekman mapping (annoyance and disapproval stay in the
           anger family: they carry the tone of public comment; research report section 3.2).
  arousal  the larger of (research report section 3.5, revised by mind/heat_check.py)
             - label prior x probability summed over the NEGATIVE families' labels (anger 0.8, annoyance or
               disapproval 0.45, disgust 0.65, fear and nervousness 0.75, the sadness family 0.3), capped at 1.
               The report also gave joy 0.5, surprise 0.5 and neutral 0.1; on the hand-labelled check set those
               made agreeable debate lines ("I agree that...", approval) read hotter than sharp ones (rank
               correlation with the labels -0.08 with them, 0.39 without), so heat here means negative arousal.
             - NRC VAD v2.1 mean arousal of the line's polar terms (|score| >= 0.333, the lexicon README's
               polar subset; multi-word terms matched first), times LEX_WEIGHT, floored at 0. On the check set
               lexicon arousal alone barely tracks the labels (rank correlation 0.01), so it is weighted down.
  valence  NRC VAD mean valence of the polar terms, with its sign checked against the label (a negative-family
           label with a positive lexicon mean is flipped; no polar terms -> the label's sign x 0.5).

Install (December 2026; exact versions used):
  uv pip install --python .venv/bin/python onnxruntime==1.32.0 tokenizers==1.0.0 huggingface-hub==2.8.0
  .venv/bin/python -c "from huggingface_hub import hf_hub_download as d; [d('SamLowe/roberta-base-go_emotions-onnx',
      f, revision='90ee0c1c4796d370e68968687b8ba51fc11224f4') for f in ('onnx/model_quantized.onnx', 'onnx/tokenizer.json')]"
  (numpy, already in the venv, is the only other dependency.) Model files live in the Hugging Face cache.
Lexicon: NRC VAD Lexicon v2.1 (March 2025), free for non-commercial research, NOT to be redistributed: download
  https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon-v2.1.zip (linked from
  https://saifmohammad.com/WebPages/nrc-vad.html) and unzip into <repo>/data/lexicons/ (gitignored).
Both load on first use; if either is missing, score() raises with these steps. It never falls back to the stand-in.
"""
import functools, os, re

REPO = "SamLowe/roberta-base-go_emotions-onnx"
REVISION = "90ee0c1c4796d370e68968687b8ba51fc11224f4"
LEXICON = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "lexicons", "NRC-VAD-Lexicon-v2.1",
                       "NRC-VAD-Lexicon-v2.1.txt")
INSTALL = "see the install steps at the top of reverie/backend_server/mind/classify.py"

GO = ("admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity", "desire",
      "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief", "joy",
      "love", "nervousness", "optimism", "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral")
# GoEmotions' ekman_mapping.json (google-research/goemotions)
FAMILY = {"anger": ("anger", "annoyance", "disapproval"), "disgust": ("disgust",), "fear": ("fear", "nervousness"),
          "joy": ("joy", "amusement", "approval", "excitement", "gratitude", "love", "optimism", "relief", "pride",
                  "admiration", "desire", "caring"),
          "sadness": ("sadness", "disappointment", "embarrassment", "grief", "remorse"),
          "surprise": ("surprise", "realization", "confusion", "curiosity"), "neutral": ("neutral",)}
EKMAN = {g: fam for fam, gs in FAMILY.items() for g in gs}
# research report 3.5 (first guesses, not fitted)
PRIOR = {"anger": 0.8, "fear": 0.75, "disgust": 0.65, "surprise": 0.5, "sadness": 0.3, "joy": 0.5, "neutral": 0.1}
PRIOR_GO = {g: {"annoyance": 0.45, "disapproval": 0.45}.get(g, PRIOR[EKMAN[g]]) for g in GO}
NEGATIVE = ("anger", "disgust", "fear", "sadness")
POLAR = 0.333       # the NRC README's polar cut: terms nearer 0 are "neutralish" and dilute every mean toward 0
LEX_WEIGHT = 0.5    # heat_check.py: lexicon arousal adds nothing measurable on the check set; kept, weighted down
HOT = [g for g in GO if EKMAN[g] in NEGATIVE]


@functools.lru_cache(None)
def _model():
    try:
        import numpy as np, onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        get = lambda f: hf_hub_download(REPO, f, revision=REVISION, local_files_only=True)
        tok = Tokenizer.from_file(get("onnx/tokenizer.json")).compile()   # truncates at 128 tokens
        sess = ort.InferenceSession(get("onnx/model_quantized.onnx"), providers=["CPUExecutionProvider"])
    except Exception as e:
        raise RuntimeError(f"GoEmotions classifier not installed ({type(e).__name__}: {e}); {INSTALL}") from e
    return np, tok, sess


@functools.lru_cache(None)
def _lexicon():
    if not os.path.exists(LEXICON):
        raise RuntimeError(f"NRC VAD Lexicon v2.1 not found at {os.path.normpath(LEXICON)}; {INSTALL}")
    lex = {}
    with open(LEXICON, encoding="utf-8") as f:
        next(f)
        for row in f:
            term, v, a, _ = row.rstrip("\n").split("\t")
            lex[term] = (float(v), float(a))
    return lex


def labels(line):
    """The 28 GoEmotions scores for a line (sigmoid, multi-label)."""
    np, tok, sess = _model()
    e = tok.encode(line or "")
    logits = sess.run(None, {"input_ids": np.array([e.ids], dtype=np.int64),
                             "attention_mask": np.array([e.attention_mask], dtype=np.int64)})[0][0]
    return {g: round(float(p), 4) for g, p in zip(GO, 1 / (1 + np.exp(-logits)))}


def lexicon_terms(line):
    """(term, valence, arousal) for the line's lexicon terms, longest match first (the lexicon's terms run to 3 words)."""
    lex = _lexicon()
    words = re.findall(r"[a-z]+(?:['-][a-z]+)*", (line or "").lower().replace("\u2019", "'"))
    out, i = [], 0
    while i < len(words):
        for n in (3, 2, 1):
            term = " ".join(words[i:i + n])
            if len(words) - i >= n and term in lex:
                out.append((term, *lex[term]))
                i += n
                break
        else:
            i += 1
    return out


def score(line):
    raw = labels(line)
    fam = {k: max(raw[g] for g in gs) for k, gs in FAMILY.items()}
    label = max(fam, key=fam.get)
    terms = lexicon_terms(line)
    va = [v for _, v, _ in terms if abs(v) >= POLAR]
    ar = [a for _, _, a in terms if abs(a) >= POLAR]
    lex_v, lex_a = (sum(va) / len(va) if va else None), (sum(ar) / len(ar) if ar else 0.0)
    arousal = max(min(1.0, sum(PRIOR_GO[g] * raw[g] for g in HOT)), LEX_WEIGHT * max(0.0, lex_a))
    sign = -1 if label in NEGATIVE else 1 if label == "joy" else 0
    if lex_v is None:
        valence = 0.5 * sign
    else:
        valence = -abs(lex_v) if sign < 0 else abs(lex_v) if sign > 0 else lex_v
    return {"arousal": round(min(1.0, arousal), 3), "valence": round(valence, 3), "label": label, "raw": raw,
            "lex": {"arousal": round(lex_a, 3), "valence": None if lex_v is None else round(lex_v, 3),
                    "terms": len(terms), "polar_a": len(ar)}}
