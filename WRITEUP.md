# Beyond YAKE: Building a Calibrated, HTML-Aware, Stopword-Free Keyphrase Extractor in Rust

YAKE (*Yet Another Keyword Extractor*) has been the default lightweight keyword extractor for years for a good reason: it is unsupervised, single-document, fast, and requires no GPU.

Put it in front of real web pages, news articles, or technical docs, however, and its failure modes show up immediately:

1. **Unbounded, inverted, uncalibrated scores.** A score of `0.04` means completely different things in a 200-word abstract vs. a 3,000-word article—and YAKE will happily emit 10 "top keywords" on a cookie banner or 404 page.
2. **Sliding n-grams + stopword lists leak verb garbage.** On YAKE's own official demo articles, `yake-rust` emits `acquiring data science`, `Anthony Goldbloom declined`, `acquires software chat`, `GitLab acquires software`, `Genius quietly laid`, and `Tom Lehman told`.
3. **HTML boilerplate and early-position bias.** Stripping tags naively lets navigation menus and cookie dialogs outrank article content, while YAKE's position decay buries topics introduced after the opening paragraph.
4. **No semantics or concept deduplication.** YAKE routinely spends 4–5 of its top-10 slots on overlapping slices of the same entity (`Minister Shinzo Abe`, `Prime Minister Shinzo`, `Shinzo Abe`, `Prime Minister`, `Minister Shinzo`).
5. **Single-document blind spots.** Without corpus-level document frequency, YAKE cannot tell whether `company`, `platform`, or `patient` is domain boilerplate or the subject of the page.

`yake-next` is our principled Rust re-architecture of the problem—keeping what YAKE got right, replacing every fragile heuristic with clean linguistic and statistical primitives, and verifying every claim head-to-head against `yake-rust v1.0.3` across **6 real public benchmarks (1,759 held-out documents)**.

---

## 1. What We Kept from YAKE (and What We Replaced)

YAKE actually nailed three core signals that we kept as clean numerical features:
- **Cross-sentence dispersion** (`sentence_spread` / YAKE's $T_{\text{DifSentence}}$) — still a top-5 learned GBRT feature (`6.8%` of total split gain).
- **Local context focus** (`local_context_focus` / YAKE's $T_{\text{Rel}}$) — measures whether a term appears in tight, coherent contexts rather than drifting indiscriminately.
- **Within-document relative term frequency z-score** (`rel_zscore_tf`) — normalizes frequency against the document's own mean and variance (`4.2%` of split gain).

Everything else changed:

### A. POS-Guided Noun-Phrase Chunking (Zero Stopword Lists, No `max_ngram` Knob)
Instead of generating every sliding `(1..N)` window and filtering with a hand-curated stopword list, `yake-next` tags sentences with a pure-Rust Universal Dependencies `PosTagger` (`english-pos-tagger` behind a language-pluggable trait) and extracts syntactic noun phrases (`<ADJ>* <NOUN|PROPN>+` and `<NP> of <NP>`) plus head-noun decompositions.

- **No `max_ngram` exposed to the user:** 1-, 2-, 3-, and 4-word phrases (`Google`, `data science`, `machine learning competitions`, `Google Cloud Platform`) compete naturally on the same scale, tracked via `independent_tf_ratio` (standalone occurrences vs. clipped sub-NP occurrences—our **#1 learned GBRT feature at 19.0% split gain**).
- **Technical token protection:** Tokens containing `/`, `+`, `#`, `-`, or digits (`HTTP/3`, `C++`, `CVE-2026-1234`, `AVX-512`, `zero-copy`, `command-line`) are shielded with alphabetic placeholders before POS tagging so they are never shredded on punctuation boundaries.
- **Left-context `VBG + NOUN` syntactic guard:** English `-ing` words before nouns are ambiguous between *gerund noun modifiers* (`a funding round`, `the operating system`) and *transitive verbs taking direct objects* (`about capturing knowledge`, `and distributing knowledge`, `chasing video views`, `doing Q&As`). Rather than maintaining an endless verb blacklist, `yake-next` only promotes `VBG + NOUN` in nominal left-contexts (`DET`, `ADJ`, `NUM`, possessive `PRP$`/`'s`). That single syntactic rule eliminated `capturing knowledge`, `distributing knowledge`, `chasing video views` (→ `video views`), and `distinguishing tissues according` (→ `tissues`) while keeping `funding round`, `operating system`, and `machine learning competitions` intact.
- **Statistical proper-noun coreference:** Bare surnames (`Lehman` → `Tom Lehman`) merge into their full 2-word maximal NP *only* when the short token never appears lowercase as a common noun in the document—keeping `Tom Lehman` clean while never letting lowercase `platform` or `court` hijack `Google Cloud Platform` or `Supreme Court`.

### B. One Base Algorithm for Plain Text & HTML (Additive Residual `Δ_html`)
A classic pitfall of HTML-aware extractors is building a separate pipeline for HTML that degrades plain text. `yake-next` enforces a strict additive decomposition in log-odds space:

```text
z_final(k, d) = z_base(x_text) + I[has_html] * Δ_html(z_base, x_html, x_corroboration)
p_calibrated  = Calibrator[source_type, has_html](z_final)  ∈ [0.0, 1.0]
```

- Unstructured plain text uses `z_base` cleanly with zero missing-feature distortion.
- Structured HTML strips navbars, footers, and cookie banners via `dom_smoothie` (Readability) + DOM boilerplate filtering, extracts a section outline (`Title`, `H1`–`H3`, `<code>`/`<strong>`, body), and feeds **structure-to-body corroboration** features (`heading_body_corroborated`, `section_heading_aligned`, `heading_ridf_interaction`) into `Δ_html`. Clickbait titles and generic structural headings (`Overview`, `Conclusion`) get rejected; real topics get sharper precision (`F1@5: 0.317 → 0.342`, `MRR: 0.483 → 0.594`).

### C. Empirical Multi-Domain `CorpusStats` (No Stopwords, Domain-Adaptive)
`yake-next` maintains rolling per-`(language, SourceType)` document frequency, **Residual IDF** (Church & Gale, 1995), corpus PMI, and source specificity with Dirichlet smoothing back to `(language, Global)`. `source_idf` is our **#2 learned GBRT feature (14.4% split gain)**—suppressing ubiquitous filler nouns (`company`, `platform`, `patient`, `court`) continuously from real empirical frequencies rather than binary stopword deletion.

### D. Static Semantic Embeddings (`Model2Vec`) + Co-Hyponym-Safe Concept Clustering
Out of the box, `yake-next` uses a zero-network `CharNgramEmbedder` for morphological similarity. Enabling `--features model2vec` plugs in `minishlab/potion-base-8M` (~29 MB static distilled embeddings running in ~1–4 ms/doc on CPU) for:
- **O(d) MDERank masked-document shift** (`mde_masked_shift`) and candidate-to-document semantic alignment (`sim_doc`, `max_section_sim`).
- **TopicRank-style 1-per-concept MMR:** Collapses nested variants (`data science` ⊂ `data science community`) into one slot so top-10 outputs cover 10 distinct concepts—while explicitly guarding **contrasting siblings** (`Type 1 diabetes` vs `Type 2 diabetes`, `read latency` vs `write latency`, `public key` vs `private key`) so embeddings never merge domain antonyms that share a head noun.

### E. Pure-Rust Histogram GBRT + Cross-Document `[0, 1]` Calibration
Rather than hand-tuning heuristic multiplication formulas, `yake-next` includes a zero-dependency pre-binned `u8` **Histogram GBRT** engine (L1 + L2 regularization, row/column subsampling, validation early stopping, split-gain importances) paired with **stratified Platt / PAV Isotonic calibration** per `(SourceType, has_html)`. Scores live in `[0.0, 1.0]` and represent calibrated probabilities across documents—so low-information boilerplate pages naturally fall below `min_score` and abstain.

---

## 2. The Biggest Surprise We Discovered: Why Sparse Taxonomy Corpora Poison Keyphrase Models

Our first GBRT training run mixed `Inspec` (scientific abstracts), `KPTimes` (NYTimes news), and `OpenKP` (Bing web scrapes). Aggregate held-out F1 more than doubled `yake-rust`—yet when we inspected real tech-news outputs side by side, the model looked **weirdly stingy and generic** (missing `Anthony Goldbloom`, `Spotify`, and `funding round`, while promoting generic `startup` to #3).

Inspecting the raw training JSONLs immediately exposed the root cause:
- **`KPTimes` is a 1–2 tag NYTimes section-index taxonomy, not dense keyphrases.** A 1,100-word article on Timofey Mozgov, the Knicks, and David Blatt had **one** gold label: `["Basketball"]`. A 1,100-word Congressional race article had **one** gold label: `["New Jersey"]`. Profiles of a Polish deli and a Brooklyn seafood market had `["Meat"]` and `["Seafood"]`.
- Training with binary cross-entropy told the trees that 99% of genuine named entities and multi-word concepts were hard negatives (`y = 0`), while broad category nouns were positives (`y = 1`).

**The fix:** Keep `KPTimes` and `OpenKP` strictly as **unlabeled empirical background IDF documents** (`3,669` multi-domain docs total) plus out-of-domain evaluation sets, and train the GBRT strictly on **four densely annotated human keyphrase corpora** (`Inspec`, `DUC-2001` news, `SemEval-2017`, `SemEval-2010`, averaging `6.4–14.0` keyphrases per document).

**The result:** Not only did the live tech-news examples become dramatically cleaner and richer, **zero-shot held-out `KPTimes` F1@5 actually *rose* from `0.219` (trained on KPTimes) to `0.243` (never trained on KPTimes)**—and NDCG@10 jumped from `0.289` to `0.372`!

---

## 3. Benchmark Results Across 6 Real Public Corpora (1,759 Held-Out Docs)

All training, validation/calibration, and held-out test splits are strictly disjoint. Reproducible via `python3 scripts/fetch_corpora.py && cargo run --release --features model2vec --example train_gbrt`.

| Benchmark (Held-Out Test) | Docs | `yake-rust` F1@5 | **`yake-next` F1@5** | `yake-rust` MRR | **`yake-next` MRR** | `yake-next` ECE | ms/doc |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Inspec** (Scientific Abstracts) | 496 | 0.174 | **0.405** *(2.33×)* | 0.436 | **0.743** | 0.0097 | 1.36 |
| **DUC-2001** (Dense News) | 63 | 0.118 | **0.304** *(2.58×)* | 0.348 | **0.715** | 0.0055 | 6.04 |
| **SemEval-2017** (Sci/Eng) | 100 | 0.097 | **0.318** *(3.28×)* | 0.378 | **0.839** | 0.0216 | 2.22 |
| **SemEval-2010** (CS Papers) | 100 | 0.029 | **0.282** *(9.72×)* | 0.066 | **0.642** | 0.0038 | 8.98 |
| **KPTimes** *(OOD Zero-Shot)* | 500 | 0.126 | **0.243** *(1.93×)* | 0.246 | **0.494** | 0.0283 | 7.97 |
| **OpenKP** *(OOD Zero-Shot)* | 500 | 0.043 | **0.140** *(3.26×)* | 0.113 | **0.306** | 0.0730 | 7.24 |

Across all **47,854 candidates** in the combined dense held-out test set, **Expected Calibration Error is `0.0063` (0.63%)**: predicted probabilities track empirical gold precision monotonically from `[0.0, 0.1)` (`0.0229` pred vs `0.0229` empirical) to `[0.7, 0.8)` (`0.7461` pred vs `0.7636` empirical).

### Side-by-Side Spot Check: YAKE's Official News Demos

- **Google acquiring Kaggle (`test_google.txt`):**
  - `yake-rust`: `Google`, `Kaggle`, `CEO Anthony Goldbloom`, `data science`, `acquiring data science` *(verb)*, `Google Cloud Platform`, `data`, `San Francisco`, `Anthony Goldbloom declined` *(verb)*, `science`
  - `yake-next` (Pretrained GBRT+M2V): `data science (0.53)`, `Google (0.48)`, `machine learning competitions (0.47)`, `Kaggle (0.42)`, `Khosla Ventures (0.13)`, `Cloud Next conference (0.09)`, `official announcement (0.05)`, `TopCoder (0.05)`, `Anthony Goldbloom (0.04)`
- **GitLab acquires Gitter (`test_gitter.txt`):**
  - `yake-rust`: `Gitter`, `GitLab`, `acquires software chat` *(verb)*, `chat startup Gitter`, `software chat startup`, `Gitter chat`, `GitLab acquires software` *(verb)*
  - `yake-next` (Pretrained GBRT+M2V): `Gitter (0.43)`, `GitLab (0.40)`, `Sid Sijbrandij (0.31)`, `startup (0.31)`, `open source (0.21)`, `repository software (0.20)`, `Slack (0.13)`, `blog post (0.05)`, `Andrew Newdigate (0.05)`, `funding round (0.05)`
- **Genius pivots to video (`test_genius.txt`):**
  - `yake-rust`: `Genius`, `company`, `Genius quietly laid` *(verb)*, `company quietly laid` *(verb)*, `media company`, `Lehman`, `quietly laid`, `Tom Lehman told` *(verb)*
  - `yake-next` (Pretrained GBRT+M2V): `Genius (0.37)`, `editorial content (0.31)`, `media company (0.25)`, `Tom Lehman (0.23)`, `popular songs (0.16)`, `video views (0.07)`, `Spotify (0.05)`

---

## 4. Choosing Your Mode (Users Can Pick Both)

`yake-next` intentionally exposes **both** extraction modes as first-class APIs so callers can match their deployment constraints:

| Mode | Constructor | Footprint & Network | Latency | Best For |
| :--- | :--- | :--- | :---: | :--- |
| **Zero-Shot (Offline)** | `Extractor::new(cfg)` | 0 model weights, 100% offline | ~1.5–4 ms/doc | High-recall entity/concept extraction, minimal binary size, cold-start domains |
| **Pretrained GBRT (Offline)** | `Extractor::pretrained_en(cfg)` | Embedded 696 KB GBRT + 937 KB empirical corpus, 100% offline | ~1.3–3 ms/doc | Calibrated `[0, 1]` scores, boilerplate/junk abstention, 2× YAKE with zero network |
| **Pretrained GBRT + Model2Vec** | `Extractor::pretrained_en(cfg)?.with_embedder(Model2Vec)` | +29 MB `potion-base-8M` (cached locally after 1st load) | ~1.4–6 ms/doc | Peak semantic accuracy (**2.3×–9.7× YAKE F1@5**, `ECE = 0.0063`) |
| **Custom Domain GBRT** | `Trainer::fit_with_report(...)` | Your own labeled JSONL (HTML or plain text) | ~1.4–6 ms/doc | Specialized HTML templates, vertical search, or custom tagging taxonomies |

---

## 5. Honest Tradeoffs

- **Latency:** `yake-next` runs at `1.4–6 ms/doc` single-threaded (~170–700 docs/sec) vs. `yake-rust`'s `0.6–2.8 ms/doc`, because POS tagging and embedding lookups cost more CPU than raw token counting.
- **English-first POS quality:** English uses `english-pos-tagger` mapped to Universal Dependencies (`PosTagger` trait). Non-English scripts work via Unicode UAX #29 / CJK segmentation and branching entropy, and can be upgraded to full parity by plugging in any UD POS tagger.

Full tables, ablations, and reliability bins live in [REPORT.md](./REPORT.md).
