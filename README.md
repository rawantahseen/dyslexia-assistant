# DECODE — Dyslexia Reading Assistant

An end-to-end NLP system that finds the words and sentences in English text that are hardest for readers with dyslexia, rewrites them in simpler language without changing their meaning, and shows the result in a dyslexia-friendly web interface.

Graduation project, Faculty of Engineering, Mansoura University (Computer and Communication Engineering), 2026.

---

## Contents

- [Overview](#overview)
- [Pipeline](#pipeline)
- [Components](#components)
  - [1. Word difficulty model](#1-word-difficulty-model)
  - [2. Difficulty scorer](#2-difficulty-scorer)
  - [3. Text simplifier](#3-text-simplifier)
  - [4. API](#4-api)
  - [5. Web interface](#5-web-interface)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [API reference](#api-reference)
- [Retraining the difficulty model](#retraining-the-difficulty-model)
- [Design decisions](#design-decisions)
- [Limitations and future work](#limitations-and-future-work)

---

## Overview

The system solves two linked problems:

1. **Difficulty estimation.** Each content word is scored from 0 to 10 for how hard it is for a dyslexic reader, using a BERT + linguistic-feature hybrid regressor.
2. **Targeted simplification.** Only sentences that contain hard words are sent to an LLM. Several candidate rewrites are generated, filtered by two safety gates (contradiction and semantic similarity), and the best one is chosen with a multi-objective, MBR-style cost function.

Readability and meaning preservation are treated as co-equal constraints: a rewrite that is simpler but changes the meaning is rejected.

The difficulty label is built from the psycholinguistic literature on dyslexia (Ziegler & Goswami 2005, Snowling 2000, Dehaene 2009, Perfetti & Hart 2002, among others). It is a **formula**, not human ratings. See [Design decisions](#design-decisions) and [Limitations](#limitations-and-future-work).

---

## Pipeline

```
Input text
   │
   ▼
Sentence segmentation ──► word-level difficulty scoring (BERT + 15 features)
   │
   ▼
Tail-aware sentence score = 0.6 × mean + 0.4 × 90th percentile
   │
   ├─ sentence < 5 words, or score < 4.5 ──► passed through unchanged
   │
   ▼  (hard sentences only)
Semantic clustering of near-duplicate hard sentences (cosine ≥ 0.82)
   │   only the hardest sentence of each cluster goes to the LLM
   ▼
Paragraph batching of moderately hard neighbours
   │   (combined < 70 words, max difficulty < 5.8)
   ▼
Candidate generation — LLaMA-3.3-70B via Groq
   │   6 system prompts × 5 temperatures, round-robin
   │   Phase 1: 3-candidate probe → early exit if one is good (tail score < 3.2)
   │   Phase 2: remaining candidates only if the probe found nothing good
   ▼
Safety gates (batched)
   │   1. NLI contradiction gate   (DeBERTa-v3 cross-encoder, reject if P(contradiction) > 0.6)
   │   2. Semantic similarity gate (MiniLM, adaptive threshold 0.45–0.65)
   │   3. Must be simpler than the original (tail difficulty strictly lower)
   ▼
MBR-style re-ranking (lowest composite cost wins)
   │   3-tier fallback: valid and simpler → valid → most similar candidate
   ▼
Reassembly in original order ──► /process response ──► web interface
```

---

## Components

### 1. Word difficulty model

**Files:** `ai/models/build_dataset.ipynb` (dataset, label formula, training)

A hybrid regressor that predicts a difficulty score (0–10) for a single English word.

**Architecture**

```
bert-base-uncased  ──► [CLS] embedding (768)
                                   │
15 standardised linguistic features (15) ──► concat (783)
                                   │
              Linear(783→256) → ReLU → Dropout(0.4)
              Linear(256→64)  → ReLU → Dropout(0.2)
              Linear(64→1)    → difficulty score, clipped to [0, 10]
```

The word is tokenised together with a short WordNet context sentence (usage example, else definition, else the word itself), max length 64.

**Data.** About 43,000 English words, built from three sources and stratified by Zipf frequency so that easy, moderate and rare words are all represented:

| Source | Used for |
|---|---|
| SUBTLEX-US | Frequency, dominant part of speech |
| Kuperman et al. (2012) AoA norms | Age of acquisition |
| Brysbaert et al. (2014) concreteness norms | Concreteness |
| WordNet | Context sentences for BERT |
| `wordfreq` | Zipf frequency (also the runtime fallback) |

Missing AoA and concreteness values are filled by linear regression (not by the mean).

**The 15 linguistic features:** word length, syllable count, confusable letters (b/d/p/q), vowel ratio, silent-letter count, irregular-grapheme count, consonant clusters, phoneme count, orthographic neighbourhood size, average bigram frequency, morpheme count, Zipf frequency, age of acquisition, concreteness, part-of-speech code. Neighbourhood size and bigram frequency are precomputed and stored as lookup pickles for O(1) inference.

**Difficulty label.** A weighted sum of the rescaled features, multiplied by 10. The orthographic penalty is multiplied by a *familiarity factor* so that common irregular words ("knight", "though") are not over-penalised:

```
familiarity_factor     = 1 − min(zipf / 6, 1) × 0.4
orthographic_component = (irregular×0.12 + silent×0.08 + clusters×0.10 + confusable×0.06) × familiarity_factor

score = orthographic_component
      + syllables×0.09 + nphon×0.04 + length×0.07 + vowel_diff×0.07
      + bigram_diff×0.04 + ortho_diff×0.03 + morphemes×0.04
      + freq_diff×0.15 + aoa_diff×0.07 + conc_diff×0.06
```

Frequency carries the largest single weight (0.15). All terms are rescaled to [0, 1] first (see the notebook, cell 6).

**Training configuration**

| Parameter | Value |
|---|---|
| Base model | `bert-base-uncased`, lowest 4 layers frozen |
| Optimiser | AdamW; encoder lr 2e-5 (weight decay 0.05), head lr 1e-3 (weight decay 1e-4) |
| Schedule | Linear warm-up over the first 20% of steps, then linear decay |
| Batch size / max epochs | 64 / 20, early stopping with patience 4 on validation R² |
| Gradient clipping | 0.5 |
| Split | 80/20, fixed seed (42) |

**Result (as reported in the project thesis):** best validation R² = 0.9870 and MSE = 0.0141 (epoch 10 of 14, early-stopped). These numbers measure how well the network reproduces the **formula-derived labels**. They do not measure agreement with human ratings of difficulty. The same split was used for early stopping and checkpoint selection, so the figures are slightly optimistic.

### 2. Difficulty scorer

**File:** `ai/models/difficulty_scorer.py`

Runtime inference. Loads the trained model, scaler and lookup tables once and exposes a cached scoring API.

```python
score_word_bert(word: str) -> dict
# difficulty_score (0–10), difficulty_level, syllables, reasons, features

find_difficult_words_in_text(text: str, threshold: float = 5.0) -> dict
# all_scored (every content word), difficult_words (at or above threshold, sorted)
```

- Difficulty levels: Easy < 2.5, Medium 2.5–5, Hard 5–7, Very Hard ≥ 7.
- Stop words, punctuation and very short tokens are skipped.
- An LRU cache (4,096 entries, keyed on the lower-cased word) avoids repeated BERT passes.
- Out-of-vocabulary words get neutral fallback feature values.
- The API calls this function with `threshold=4.5`; the default in the function signature is 5.0.

### 3. Text simplifier

**File:** `ai/services/simplifier_groq.py`

**Generation.** LLaMA-3.3-70B (`llama-3.3-70b-versatile`) through the Groq API, called asynchronously.

| # | Prompt strategy |
|---|---|
| 1 | Word-level substitution, sentence structure preserved |
| 2 | Break long sentences into short subject-verb-object sentences |
| 3 | Full rewrite in everyday English (about a grade-6 level) |
| 4 | Convert passive to active voice |
| 5 | Length-preserving substitution, no added explanations |
| 6 | Domain-preserving: keep technical terms and add a short parenthetical explanation |

Temperatures: 0.1, 0.3, 0.7, 1.0, 1.2, combined with the prompts round-robin so every prompt is represented even with few candidates. When the difficulty scorer has flagged specific hard words, every prompt gets a suffix telling the model to replace those words and not to introduce new long or uncommon ones.

**Tail-aware difficulty.** `0.6 × mean(word scores) + 0.4 × 90th percentile`. A sentence with one very hard word is not treated as easy just because its average is low, and the percentile avoids the instability of the maximum.

**Safety gates**

1. *NLI contradiction gate.* `cross-encoder/nli-deberta-v3-small`; the original is the premise and the candidate is the hypothesis. A candidate is rejected if P(contradiction) > 0.6. Only contradiction blocks, because a valid simplification is usually *neutral*, not strictly entailed.
2. *Semantic similarity gate.* `paraphrase-MiniLM-L3-v2`, cosine similarity to the original. The threshold starts at 0.65 and relaxes for longer sentences (up to −0.10) and harder sentences (up to −0.08), with a floor of 0.45.
3. *Must improve.* The candidate's tail difficulty must be strictly lower than the original's.

Both gates are evaluated in batched calls. Difficulty scoring is deferred until a candidate has passed both gates.

**MBR-style re-ranking.** The candidate with the lowest composite cost is chosen:

```
cost = 0.50 × (tail_difficulty / 10)
     + 0.30 × (1 − similarity)²
     + 0.08 × length_penalty          # growth beyond the original length
     + 0.08 × introduction_penalty    # 0.04 per new hard word the original did not contain
     + 0.04 × roundtrip_penalty       # original hard words silently dropped, not replaced
```

If no candidate passes, a three-tier fallback guarantees an output: (1) valid and simpler, (2) valid but not simpler, (3) the candidate most similar to the original.

**Document-level optimisations** (all aimed at fewer LLM calls):

| Mechanism | Setting |
|---|---|
| Two-phase generation | Probe of 3; early exit if tail difficulty < 3.2 |
| Semantic clustering | Agglomerative, average linkage, cosine ≥ 0.82; one LLM call per cluster |
| Paragraph batching | Combined < 70 words and max difficulty < 5.8 |
| Document call budget | `min(15 + 3 × n_hard_sentences, 80)`, 3–8 candidates per sentence |
| Concurrency | At most 2 simultaneous Groq calls |
| Cache | In-process, keyed on (text, similarity threshold) |

**Routing.** `simplify_targeted()` passes a sentence through unchanged if it has fewer than 5 words or its tail difficulty is below the threshold (default 4.5).

### 4. API

**File:** `backend/api.py` (FastAPI)

| Method | Path | Description |
|---|---|---|
| GET | `/` | Health check |
| POST | `/analyze` | Word-level difficulty analysis of the input |
| POST | `/simplify` | Simplification only, with re-ranking metadata |
| POST | `/process` | Full pipeline: analyse, simplify, analyse again, diff |
| POST | `/define` | Shortest WordNet definition of a word (fetched on hover by the UI) |

All endpoints take `{"text": "..."}`. CORS is open for development.

Reading level (from hard-word density): Easy < 5%, Moderate 5–15%, Challenging 15–30%, Very Difficult ≥ 30%.

`/process` returns the original and simplified text, the hard words with syllables, definition, level and reasons, a `survived_words` list, `original_analysis` and `simplified_analysis` summaries, and an `improvement_summary` (reading level before and after, words eliminated, survived and introduced, density reduction and difficulty reduction).

### 5. Web interface

**Folder:** `docs/` (HTML5, CSS3, vanilla JavaScript, Bootstrap 5)

- OpenDyslexic typeface for body text, generous line, letter and word spacing.
- Three runtime-switchable colour themes: Classic Bone (warm cream), Dark Reading Mode (deep plum) and Soft Pastel. The choice is saved in `localStorage`.
- Adjustable font size (16–22 px).
- Original text with hard words highlighted; hovering a word shows syllables, a definition and why it was flagged.
- Text-to-speech via the Web Speech API at a reduced rate (0.85).
- Download of the result as a text file; responsive layout for mobile.

The frontend calls the API at `http://127.0.0.1:8000` (set in `docs/js/main.js`), so the backend must be running locally.

---

## Repository layout

```
ai/
  data/            source word lists (SUBTLEX-US, AoA norms, concreteness)
  models/
    build_dataset.ipynb        dataset construction, label formula, model training
    difficulty_scorer.py       runtime scorer
    difficulty_config_v2.json  model configuration and scaler parameters
    *_lookup.pkl, scaler.pkl   precomputed lookup tables and feature scaler
  services/
    simplifier_groq.py         candidate generation, filtering, re-ranking, routing
backend/
  api.py                       FastAPI application
docs/                          web interface
```

The trained weights (`difficulty_model_v2.pt`) are **not** stored in the repository because of their size.

---

## Setup

**Requirements:** Python 3.10 or newer, a Groq API key. A GPU is optional (CPU works for inference).

```bash
git clone https://github.com/rawantahseen/dyslexia-assistant
cd dyslexia-assistant
python -m venv venv && source venv/bin/activate
pip install -r ai/requirements.txt
```

**Model weights (about 440 MB).** Download `difficulty_model_v2.pt` from the [v2.0 release](https://github.com/rawantahseen/dyslexia-assistant/releases/tag/v2.0) and place it in `ai/models/`:

```bash
curl -L -o ai/models/difficulty_model_v2.pt \
  https://github.com/rawantahseen/dyslexia-assistant/releases/download/v2.0/difficulty_model_v2.pt
```

Or train it yourself (see [Retraining](#retraining-the-difficulty-model)).

**API key.** Create a `.env` file in the repository root:

```bash
GROQ_API_KEY=your_groq_api_key_here
```

**Run the backend** (first start takes several seconds while the models load):

```bash
uvicorn backend.api:app --host 127.0.0.1 --port 8000 --reload
```

**Open the interface** by opening `docs/index.html` in a browser (or serving the `docs/` folder with any static server).

---

## API reference

```bash
# Word-level difficulty analysis
curl -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "Myocardial infarction occurs when blood flow decreases."}'

# Full pipeline
curl -X POST http://127.0.0.1:8000/process \
  -H "Content-Type: application/json" \
  -d '{"text": "Despite his trepidation, he acknowledged the inevitability of confronting his adversary."}'

# Word definition
curl -X POST http://127.0.0.1:8000/define \
  -H "Content-Type: application/json" \
  -d '{"text": "trepidation"}'
```

---

## Retraining the difficulty model

1. Place the three data files in `ai/data/` (SUBTLEX-US list, `AoA_51715_words.xlsx`, `concreteness.txt`).
2. Open `ai/models/build_dataset.ipynb` in Google Colab with a GPU runtime (the thesis run used a T4, about 6 minutes per epoch).
3. Run all cells. Training saves the best checkpoint by validation R² to `difficulty_model_v2.pt`, along with the scaler parameters.
4. Copy the weights, `difficulty_config_v2.json`, the scaler and the lookup pickles into `ai/models/`.

---

## Design decisions

**Why a composite label instead of human ratings?** No dataset of word difficulty for dyslexic readers exists at the size needed. The formula is deterministic, covers the whole vocabulary and is traceable to published findings. The cost is that the model learns the formula, not human difficulty, which is why the validation R² should not be read as accuracy against real readers.

**Why a frequency × orthography interaction?** An additive formula gives "knight" almost the same orthographic penalty as a rare word with the same spelling pattern. Dyslexic readers, like all readers, build whole-word recognition for frequent words, so the familiarity factor reduces the penalty for them. In the thesis ablation, removing it moved common irregular words such as "knight" and "though" into the upper Medium and Hard bands.

**Why tail-aware difficulty?** One buried hard word can stall a reader even when the sentence average is low. The 90th percentile captures that without the instability of the maximum.

**Why NLI as a gate and not a score?** Valid simplifications are paraphrases, which are neutral rather than entailed. Requiring entailment would reject most good candidates. Blocking only contradiction catches reversals ("patient recovered" to "patient died") that cosine similarity can miss.

**Why a squared similarity penalty?** Small drift in meaning costs little; large drift costs much more.

**Why an adaptive similarity threshold?** Long or very hard sentences need heavier restructuring, which moves their embeddings further from the original. A fixed threshold would reject valid rewrites of exactly the sentences that need them.

**Why two phases?** Many sentences can be fixed by a conservative word substitution. A small probe batch finds those cheaply, and the full grid is used only when it is needed.

---

## Limitations and future work

- **English only.** The features, norms, prompts and models are English-specific. An Arabic extension would need new norms, features and NLI/similarity models.
- **No human evaluation.** All results use automated metrics (difficulty reduction, hard-word density, similarity, NLI). The labels themselves come from a formula, so difficulty reduction is measured against the same formula family that trained the model. No study with dyslexic readers has been run.
- **Small evaluation set.** Simplification quality was assessed on eight hand-picked sentences; the ablations were also small.
- **Generative model dependency.** Candidate generation needs the Groq API (internet access, round-trip latency of roughly 1–2 s per candidate) and is bounded by the quality of LLaMA-3.3-70B.
- **Domain terms.** For some medical, legal or scientific terms no simpler synonym preserves the meaning exactly. The system flags them but cannot always remove them.
- **Fixed threshold.** The hard-word threshold (4.5) is global, not personalised to the reader.
- **Sentence-level scope.** Sentences are simplified largely independently. Paragraph batching only partly addresses cross-sentence context.
- **Plain text only.** No PDF, DOCX or EPUB input yet.

Planned directions: a user study with dyslexic readers, a personalised difficulty profile, Arabic support, a locally hosted fine-tuned simplifier to remove the API dependency, and structured document input.
