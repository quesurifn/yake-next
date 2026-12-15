# Architecture Plan, Library Selection, and Corpus Catalog

## 1. Design Goals

Address every major pitfall of YAKE without sacrificing language agnosticism or plain-text usability:

1. **Identical base algorithm for structured & unstructured text**: Plain text never suffers missing-feature degradation from zeroed HTML tags.
2. **HTML strictly adds accuracy & specificity**: Boilerplate removal + explicit block boundaries + **Structure × Body Corroboration** (`heading_body_corroborated`, `section_heading_aligned`, `heading_ridf_interaction`, `heading_body_sim`) reject clickbait titles and generic structural headers (`Overview`, `Conclusion`, `FAQ`).
3. **Per-`(language, SourceType)` rolling corpus statistics**: Eliminates domain boilerplate and stopwords automatically via Residual IDF (Church & Gale 1995), corpus PMI, and neighbor diversity—with Dirichlet smoothing to `(language, Global)` and zero hardcoded stopword lists.
4. **Language-agnostic architecture from day 1, English-first tuning**: Unicode UAX #29 + script-aware CJK/unsegmented tokenization, branching entropy & accessor variety boundaries, Frantzi C-value nested termhood, script-gated casing, and multilingual embeddings.
5. **Non-heuristic learned ranking + cross-document calibrated `[0, 1]` probabilities**: Pointwise log-loss training (`LogisticModel` for small/medium datasets & cross-lingual transfer; `GbdtModel` for large datasets) with residual `init_margins` (`z_final = z_base + I[has_html] * Δ_html`) + stratified Platt/PAV-Isotonic calibration per `(SourceType, has_html)`.

---

## 2. Two-Stage Residual Architecture (Base vs. HTML Separately & Together)

```text
                       ┌─────────────────────────────┐
  HTML or Plain Text ─▶│  html.rs (DOM + Readability) │
                       │  + boilerplate stripping     │
                       │  + section_id outline tree   │
                       └──────────────┬──────────────┘
                                      ▼
                       ┌─────────────────────────────┐
                       │  lang.rs (whatlang + script) │
                       │  has_case / is_spaced / DE   │
                       └──────────────┬──────────────┘
                                      ▼
                       ┌─────────────────────────────┐
                       │  tokenize.rs (UAX #29 + CJK) │
                       │  technical tokens, acronyms, │
                       │  C-value, BE/AV, PMI, Graph  │
                       └──────────────┬──────────────┘
                                      ▼
                       ┌─────────────────────────────┐
                       │  corpus.rs (lang × source)   │
                       │  IDF, RIDF, PMI, stopword,   │
                       │  semantic centroid distance  │
                       └──────────────┬──────────────┘
                                      ▼
                       ┌─────────────────────────────┐
                       │  embed.rs (CharNgram /       │
                       │  Model2Vec + Cache + Pooling │
                       │  + MDERank masked-doc shift) │
                       └──────────────┬──────────────┘
                                      ▼
          ┌───────────────────────────┴───────────────────────────┐
          │ Stage 1: Universal Base Scorer                        │
          │ z_base = f_base(30 text-universal features)           │
          │ (identical on HTML and unstructured plain text)       │
          └───────────────────────────┬───────────────────────────┘
                                      │
                has_explicit_structure == true?
                   ├── No  ──▶ z_final = z_base
                   └── Yes ──▶ Stage 2: Residual HTML Refiner
                               Δ_html = f_html(z_base, 14 HTML+corroboration features)
                               z_final = z_base + Δ_html
                                      │
                                      ▼
                       ┌─────────────────────────────┐
                       │ StratifiedCalibrator         │
                       │ [SourceType × has_html]      │
                       │ Platt / PAV Isotonic → [0,1] │
                       └──────────────┬──────────────┘
                                      ▼
                       ┌─────────────────────────────┐
                       │ Abstention (p < min_score)   │
                       │ + MMR Diversity Selection    │
                       │ (preserves intrinsic p∈[0,1])│
                       └─────────────────────────────┘
```

### What We Kept vs. Replaced from YAKE
- **Kept (as model features)**:
  - Context relatedness ($T_{\text{Rel}}$) → local context focus + corpus-scale neighbor diversity & branching entropy.
  - Cross-sentence dispersion ($T_{\text{DifSentence}}$) → `section_spread` across blocks.
  - Within-doc normalized TF ($T_{\text{Freq}}$) → `rel_zscore_tf`.
  - Casing/acronyms → strictly **script-gated** (`0` on CJK/Arabic/caseless scripts, acronym-only on German).
- **Replaced**:
  - Hand-tuned inverted multiplicative formula → learned pointwise log-loss ranker + stratified `[0, 1]` calibration.
  - Flat-text early-position decay → HTML section-body corroboration + lead-body corroboration + max section embedding similarity + co-occurrence PageRank.
  - String-distance deduplication → embedding variant pooling + MMR diversity.
  - Single-document isolation → `(language, SourceType)` hierarchical corpus IDF/RIDF.

---

## 3. Rust Crates Selected

| Role | Selected Crate | Rationale |
| :--- | :--- | :--- |
| **HTML Boilerplate Removal** | `dom_smoothie = "0.14"` | Native Rust Mozilla Readability port (via `dom_query` + `html5ever`), zero JS runtime overhead; paired with DOM attribute filtering (`scraper`). |
| **HTML DOM Traversal** | `scraper = "0.23"` | Servo `html5ever` + CSS selectors for extracting `<title>`, `<meta>`, `<h1>`–`<h3>`, `<strong>`, `<code>`, `<a>`, and tracking `section_id`. |
| **Language & Script Detection** | `whatlang = "0.18"` | Lightweight (~70 languages + Unicode scripts), zero startup lag, augmented by direct Unicode script scanning for mixed-script/CJK snippets. |
| **Unicode Tokenization** | `unicode-segmentation = "1.12"` | Standard UAX #29 word boundaries paired with technical-token preservation (`HTTP/3`, `C++`, `CVE-...`) and unsegmented CJK/Katakana/Kanji handling. |
| **Embeddings (Default Offline)** | `CharNgramEmbedder` (built-in) | Zero-download signed random-projection char 2–5-gram + word vectors; handles morphological overlap across all scripts + O(1) MDERank shift. |
| **Embeddings (Optional SOTA)** | `model2vec-rs = "0.4"` (`--features model2vec`) | Official Rust inference for `minishlab/potion-multilingual-128M` (distilled from `bge-m3`), pure Rust + Rayon, orders of magnitude faster than ONNX transformers. |
| **Ranker & Calibration** | Pure-Rust `LogisticModel`, `GbdtModel`, `PlattCalibrator`, `IsotonicCalibrator` (PAV) | Zero C++ FFI dependencies, deterministic, supports `init_margins` residual boosting, JSON-serializable via `serde`. |
| **Baseline Comparison** | `yake-rust = "1.0.3"` (`dev-dependencies`) | Real crates.io YAKE implementation benchmarked directly head-to-head. |

---

## 4. Public Corpora for Weight Tuning & Production Calibration

`yake-next` includes `load_jsonl(...)` so any of the following corpora can be converted to JSONL (`{content, is_html, source_type, language_hint, keyphrases}`) and fed directly into `CorpusStats` + `Trainer::fit`:

| Corpus | Size & Domain | Format / Structure | Best Use in `yake-next` |
| :--- | :--- | :--- | :--- |
| **OpenKP** (Microsoft) | ~150k real-world Bing web pages | Web documents with DOM / visual layout signals (used in BLING-KPE & SMART-KPE) | **Best public corpus for training `Δ_html` + Web `SourceType` calibration** |
| **KPTimes** (`midas/kptimes`) | ~279k news articles (NYT / JPTimes) | News prose + editor keyphrases | Training `SourceType::News` base ranker + news background IDF/RIDF |
| **KP20k** (`midas/kp20k`) | ~530k CS scientific abstracts | Unstructured academic title + abstract | Large-scale `GbdtModel` training on `SourceType::Academic` |
| **Inspec** (`boudinfl/ake-datasets`) | 2,000 physics/CS abstracts | Classic unsupervised/supervised eval benchmark | Standard zero-shot / cross-domain plain-text benchmark |
| **SemEval-2010 / 2017** (`midas/semeval2010`, `midas/semeval2017`) | Full scientific papers & paragraphs | Long-document & paragraph KPE | Stress-testing long-document positional decay vs section spread |
| **KPCrowd** (`midas/kpcrowd`) | ~500 news articles, crowdsourced labels | News with multi-annotator keyphrases | Evaluating recall/precision calibration on open news |
| **LLM Silver-Labeled Production HTML** | 2k–5k docs stratified across your own sources | Native HTML + your exact `SourceType` distribution | **Recommended for production**: aligns rubric granularity & per-source calibration |
